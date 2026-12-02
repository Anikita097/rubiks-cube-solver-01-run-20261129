// Rubik's Cube solver: Herbert Kociemba's two-phase algorithm, implemented from
// scratch in this file. The 6 basic face turns and the facelet layout follow the
// competition's cube spec (Kociemba order, faces U,R,F,D,L,B); everything else —
// the cubie model, the phase coordinates, the pruning tables (built at startup),
// the IDA* search, the multi-view search and the budget allocation — is my own.
//
// Strategy: phase 1 reaches the subgroup G1 (edges and corners oriented, UD-slice
// edges in the slice) with an IDA* search guided by combined (flip,slice) and
// (twist,slice) pruning tables; phase 2 solves inside G1 guided by combined
// (corner-perm,slice) and (edge-perm,slice) tables. The search runs on six views
// (three phase-1 axes, each on the cube and on its inverse) and keeps tightening
// its length bound while a fixed, deterministic node budget lasts, so the two
// graded executions always write the same bytes. No clock is read anywhere.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

// ---------------------------------------------------------------------------
// Spec data: faces, facelet layout, the 6 basic face turns (verified against
// the kit's cube spec by an independent 3D-geometry derivation).
// ---------------------------------------------------------------------------
const FACES = 'URFDLB';
// Corners URF UFL ULB UBR DFR DLF DBL DRB; edges UR UF UL UB DR DF DL DB FR FL BL BR.
const CORNER_FACELET = [
  [8, 9, 20], [6, 18, 38], [0, 36, 47], [2, 45, 11],
  [29, 26, 15], [27, 44, 24], [33, 53, 42], [35, 17, 51],
];
const EDGE_FACELET = [
  [5, 10], [7, 19], [3, 37], [1, 46], [32, 16], [28, 25],
  [30, 43], [34, 52], [23, 12], [21, 41], [50, 39], [48, 14],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];
// Basic face turns, faces U R F D L B. cp/to: new cubie at position `to` is the
// one that was at cp[to]; co/eo: orientation added at `to`.
const BCP = [
  3, 0, 1, 2, 4, 5, 6, 7,
  4, 1, 2, 0, 7, 5, 6, 3,
  1, 5, 2, 3, 0, 4, 6, 7,
  0, 1, 2, 3, 5, 6, 7, 4,
  0, 2, 6, 3, 4, 1, 5, 7,
  0, 1, 3, 7, 4, 5, 2, 6,
];
const BCO = [
  0, 0, 0, 0, 0, 0, 0, 0,
  2, 0, 0, 1, 1, 0, 0, 2,
  1, 2, 0, 0, 2, 1, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0,
  0, 1, 2, 0, 0, 2, 1, 0,
  0, 0, 1, 2, 0, 0, 2, 1,
];
const BEP = [
  3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11,
  8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0,
  0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11,
  0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11,
  0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11,
  0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7,
];
const BEO = [
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
  0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1,
];

// ---------------------------------------------------------------------------
// Cubie cube: cp/co (8 corners), ep/eo (12 edges). A move is face*3+power,
// power 0 = quarter clockwise, 1 = half, 2 = quarter counter-clockwise.
// ---------------------------------------------------------------------------
type Cubie = { cp: number[]; co: number[]; ep: number[]; eo: number[] };
function solvedCubie(): Cubie {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0],
    ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}
function cloneCubie(c: Cubie): Cubie {
  return { cp: c.cp.slice(), co: c.co.slice(), ep: c.ep.slice(), eo: c.eo.slice() };
}
function isSolved(c: Cubie): boolean {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}
// Apply one basic face turn (face 0..5) to the cubie state, in place.
function turnFace(c: Cubie, face: number): void {
  const o = face * 8, p = face * 12;
  const cp = c.cp, co = c.co, ep = c.ep, eo = c.eo;
  const ncp = new Array<number>(8), nco = new Array<number>(8);
  const nep = new Array<number>(12), neo = new Array<number>(12);
  for (let to = 0; to < 8; to++) {
    const from = BCP[o + to];
    ncp[to] = cp[from];
    nco[to] = (co[from] + BCO[o + to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = BEP[p + to];
    nep[to] = ep[from];
    neo[to] = (eo[from] + BEO[p + to]) % 2;
  }
  c.cp = ncp; c.co = nco; c.ep = nep; c.eo = neo;
}
// Apply move m (face*3+power) in place.
function applyMove(c: Cubie, m: number): void {
  const face = (m / 3) | 0;
  const times = (m % 3) + 1;
  for (let k = 0; k < times; k++) turnFace(c, face);
}
function applyMoves(c: Cubie, moves: number[]): void {
  for (const m of moves) applyMove(c, m);
}
function invertCubie(c: Cubie): Cubie {
  const r = solvedCubie();
  for (let i = 0; i < 8; i++) {
    r.cp[c.cp[i]] = i;
    r.co[c.cp[i]] = (3 - c.co[i]) % 3;
  }
  for (let i = 0; i < 12; i++) {
    r.ep[c.ep[i]] = i;
    r.eo[c.ep[i]] = c.eo[i];
  }
  return r;
}
function invertMoves(moves: number[]): number[] {
  const out = new Array<number>(moves.length);
  for (let i = 0; i < moves.length; i++) {
    const m = moves[moves.length - 1 - i];
    out[i] = (m / 3 | 0) * 3 + (m % 3 === 0 ? 2 : m % 3 === 2 ? 0 : 1);
  }
  return out;
}
function cubeFromFacelets(s: string): Cubie | null {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = solvedCubie();
  const seenC = new Set<number>();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const col1 = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const col2 = s[CORNER_FACELET[i][(ori + 2) % 3]];
    const j = CORNER_COLOR.findIndex((cc) => cc[0] === s[CORNER_FACELET[i][ori]] && cc[1] === col1 && cc[2] === col2);
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set<number>();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = EDGE_COLOR.findIndex((ec) => ec[0] === a && ec[1] === b);
    let o = 0;
    if (j < 0) {
      j = EDGE_COLOR.findIndex((ec) => ec[0] === b && ec[1] === a);
      o = 1;
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  if (cubeToFacelets(c) !== s) return null;
  return c;
}
function cubeToFacelets(c: Cubie): string {
  const out = new Array<string>(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) for (let n = 0; n < 3; n++)
    out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  for (let i = 0; i < 12; i++) for (let n = 0; n < 2; n++)
    out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  return out.join('');
}
const moveName = (m: number): string => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];

// ---------------------------------------------------------------------------
// Coordinates. twist = corner orientation (3^7), flip = edge orientation
// (2^11), slice = positions of the 4 UD-slice edges (C(12,4)=495),
// cp = corner permutation (8!), ep = permutation of the 8 UD edges (8!),
// slice2 = permutation of the 4 slice edges (4!).
// ---------------------------------------------------------------------------
const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320];
const CNK: number[][] = [];
for (let n = 0; n <= 12; n++) {
  CNK[n] = [];
  for (let k = 0; k <= 4; k++) {
    if (k === 0) CNK[n][k] = 1;
    else if (k > n) CNK[n][k] = 0;
    else CNK[n][k] = CNK[n - 1][k - 1] + CNK[n - 1][k];
  }
}
function twistOf(co: number[]): number {
  let t = 0;
  for (let i = 6; i >= 0; i--) t = t * 3 + co[i];
  return t;
}
function flipOf(eo: number[]): number {
  let f = 0;
  for (let i = 10; i >= 0; i--) f = f * 2 + eo[i];
  return f;
}
function sliceOf(ep: number[]): number {
  const pos: number[] = [];
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) pos.push(i);
  return CNK[pos[0]][1] + CNK[pos[1]][2] + CNK[pos[2]][3] + CNK[pos[3]][4];
}
// Decode a slice index back to the 4 sorted positions.
function slicePositions(s: number): number[] {
  const pos = [0, 0, 0, 0];
  let rem = s;
  for (let k = 4; k >= 1; k--) {
    let p = k - 1;
    while (CNK[p + 1][k] <= rem) p++;
    pos[k - 1] = p;
    rem -= CNK[p][k];
  }
  return pos;
}
function permCoord(p: number[], n: number): number {
  let idx = 0;
  for (let i = 0; i < n; i++) {
    let cnt = 0;
    for (let j = i + 1; j < n; j++) if (p[j] < p[i]) cnt++;
    idx += cnt * FACT[n - 1 - i];
  }
  return idx;
}
function permFromCoord(idx: number, n: number): number[] {
  const avail: number[] = [];
  for (let i = 0; i < n; i++) avail.push(i);
  const p = new Array<number>(n);
  let rem = idx;
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const q = (rem / f) | 0;
    rem -= q * f;
    p[i] = avail[q];
    avail.splice(q, 1);
  }
  return p;
}
const cpOf = (cp: number[]): number => permCoord(cp, 8);
// Permutation of the 8 UD edges (positions 0..7 hold UD edges inside G1).
const epOf = (ep: number[]): number => permCoord(ep.slice(0, 8), 8);
// Permutation of the 4 slice edges (positions 8..11 hold slice edges inside G1).
const slice2Of = (ep: number[]): number => permCoord([ep[8] - 8, ep[9] - 8, ep[10] - 8, ep[11] - 8], 4);

// ---------------------------------------------------------------------------
// Move tables for the coordinates, built from representative cubie states.
// TW18/FL18/SL18: 18 moves; CP2/EP2/SL22: the 10 G1 moves
// (U U2 U' D D2 D' R2 L2 F2 B2).
// ---------------------------------------------------------------------------
const P2MOVES = [0, 1, 2, 9, 10, 11, 4, 13, 7, 16];
let TW18: Uint16Array, FL18: Uint16Array, SL18: Uint16Array;
let CP2: Uint16Array, EP2: Uint16Array, SL22: Uint8Array;

function buildCoordTables(): void {
  TW18 = new Uint16Array(2187 * 18);
  FL18 = new Uint16Array(2048 * 18);
  SL18 = new Uint16Array(495 * 18);
  CP2 = new Uint16Array(40320 * 10);
  EP2 = new Uint16Array(40320 * 10);
  SL22 = new Uint8Array(24 * 10);
  const c = solvedCubie();
  // twist
  for (let t = 0; t < 2187; t++) {
    let rem = t, sum = 0;
    for (let i = 0; i < 7; i++) { c.co[i] = rem % 3; sum += c.co[i]; rem = (rem / 3) | 0; }
    c.co[7] = (3 - (sum % 3)) % 3;
    for (let m = 0; m < 18; m++) {
      const d = cloneCubie(c);
      applyMove(d, m);
      TW18[t * 18 + m] = twistOf(d.co);
    }
  }
  // flip
  for (let f = 0; f < 2048; f++) {
    let rem = f, sum = 0;
    for (let i = 0; i < 11; i++) { c.eo[i] = rem % 2; sum += c.eo[i]; rem = (rem / 2) | 0; }
    c.eo[11] = sum % 2;
    for (let m = 0; m < 18; m++) {
      const d = cloneCubie(c);
      applyMove(d, m);
      FL18[f * 18 + m] = flipOf(d.eo);
    }
  }
  // slice
  for (let s = 0; s < 495; s++) {
    const pos = slicePositions(s);
    const inSlice = new Set(pos);
    const rest: number[] = [];
    for (let i = 0; i < 12; i++) if (!inSlice.has(i)) rest.push(i);
    let a = 0, b = 0;
    for (let i = 0; i < 12; i++) c.ep[i] = inSlice.has(i) ? 8 + (a++) : (b++);
    void rest;
    for (let m = 0; m < 18; m++) {
      const d = cloneCubie(c);
      applyMove(d, m);
      SL18[s * 18 + m] = sliceOf(d.ep);
    }
  }
  // phase 2: corner permutation, UD-edge permutation, slice-edge permutation
  for (let p = 0; p < 40320; p++) {
    c.cp = permFromCoord(p, 8);
    c.co = [0, 0, 0, 0, 0, 0, 0, 0];
    for (let k = 0; k < 10; k++) {
      const d = cloneCubie(c);
      applyMove(d, P2MOVES[k]);
      CP2[p * 10 + k] = cpOf(d.cp);
    }
  }
  for (let p = 0; p < 40320; p++) {
    const perm = permFromCoord(p, 8);
    for (let i = 0; i < 8; i++) c.ep[i] = perm[i];
    for (let i = 0; i < 4; i++) c.ep[8 + i] = 8 + i;
    for (let k = 0; k < 10; k++) {
      const d = cloneCubie(c);
      applyMove(d, P2MOVES[k]);
      EP2[p * 10 + k] = epOf(d.ep);
    }
  }
  for (let p = 0; p < 24; p++) {
    const perm = permFromCoord(p, 4);
    for (let i = 0; i < 4; i++) c.ep[8 + i] = 8 + perm[i];
    for (let k = 0; k < 10; k++) {
      const d = cloneCubie(c);
      applyMove(d, P2MOVES[k]);
      SL22[p * 10 + k] = slice2Of(d.ep);
    }
  }
}

// ---------------------------------------------------------------------------
// Pruning tables, built by breadth-first search at startup. Values are
// admissible lower bounds on the moves still needed.
//   PFS[(flip,slice)] and PTS[(twist,slice)]: phase 1 (18 moves).
//   PCP[(cp,slice2)] and PEP[(ep,slice2)]: phase 2 (10 G1 moves).
// ---------------------------------------------------------------------------
let PFS: Uint8Array, PTS: Uint8Array, PCP: Uint8Array, PEP: Uint8Array;
let PFT: Uint8Array;
// Breadth-first search over a pair of coordinates (a, b), each moved by its
// own table. The queue keeps the two coordinates apart, so the inner loop
// needs no division. dist[a*nB+b] is the distance to (startA, startB).
function bfsPair(nA: number, nB: number, nMoves: number, moveA: Uint16Array | Uint8Array,
  moveB: Uint16Array | Uint8Array, startA: number, startB: number): Uint8Array {
  const nStates = nA * nB;
  const dist = new Uint8Array(nStates);
  dist.fill(255);
  const qA = new Int32Array(nStates);
  const qB = new Int32Array(nStates);
  dist[startA * nB + startB] = 0;
  qA[0] = startA;
  qB[0] = startB;
  let head = 0, tail = 1;
  while (head < tail) {
    const a = qA[head], b = qB[head];
    head++;
    const d = dist[a * nB + b] + 1;
    for (let m = 0; m < nMoves; m++) {
      const na = moveA[a * nMoves + m], nb = moveB[b * nMoves + m];
      const idx = na * nB + nb;
      if (dist[idx] === 255) { dist[idx] = d; qA[tail] = na; qB[tail] = nb; tail++; }
    }
  }
  return dist;
}
function buildPruneTables(): void {
  // (flip, slice): solved (0, 494).
  PFS = bfsPair(2048, 495, 18, FL18, SL18, 0, 494);
  // (twist, slice): solved (0, 494).
  PTS = bfsPair(2187, 495, 18, TW18, SL18, 0, 494);
  // (flip, twist): solved (0, 0). A third phase-1 bound; the max of the
  // three prunes noticeably harder than either pair alone.
  PFT = bfsPair(2048, 2187, 18, FL18, TW18, 0, 0);
  // (cp, slice2): solved (0, 0).
  PCP = bfsPair(40320, 24, 10, CP2, SL22, 0, 0);
  // (ep, slice2): solved (0, 0).
  PEP = bfsPair(40320, 24, 10, EP2, SL22, 0, 0);
}

// ---------------------------------------------------------------------------
// Search state for one solveView call.
// ---------------------------------------------------------------------------
const MAX_P1 = 12; // no cube needs more than 12 moves to reach G1.
let S_nodes = 0;          // nodes spent in this call
let S_limit = 0;          // node budget for this call
let S_stop = false;
let S_bestLen = 99;
let S_best: number[] = [];
let S_maxTotal = 22;      // only solutions of at most this length are wanted
let S_d1max = 0;          // phase-1 depth limit of the current IDA* iteration
let S_viewCube: Cubie = solvedCubie();
const S_p1 = new Int8Array(13);
const S_p2 = new Int8Array(32);
let S_found2 = -1; // phase-2 depth at which dfs2 reached a solved state
let S_p2start = 0; // S_nodes when the current phase-2 attempt began
let S_p2abort = false; // the current phase-2 attempt hit its per-node cap
const P2_CAP = 6000; // max nodes spent finishing one G1 state
const P2_DEEPEN = 3; // how far past the phase-2 lower bound to deepen exactly

function recordSolution(d1: number, d2: number): void {
  const total = d1 + d2;
  if (total >= S_bestLen) return;
  const sol = new Array<number>(total);
  for (let i = 0; i < d1; i++) sol[i] = S_p1[i];
  for (let i = 0; i < d2; i++) sol[d1 + i] = S_p2[i];
  S_best = sol;
  S_bestLen = total;
  S_maxTotal = total - 1;
}

function dfs2(cp: number, ep: number, s2: number, depth: number, limit: number, prevFace: number): boolean {
  if (S_stop) return false;
  if (++S_nodes >= S_limit) { S_stop = true; return false; }
  if (S_nodes - S_p2start >= P2_CAP) { S_p2abort = true; return false; }
  const a = PCP[cp * 24 + s2], b = PEP[ep * 24 + s2];
  const h = a > b ? a : b;
  if (h === 0) {
    S_found2 = depth;
    return true;
  }
  if (depth >= limit) return false;
  if (depth + h > limit) return false;
  for (let k = 0; k < 10; k++) {
    const m = P2MOVES[k];
    const f = (m / 3) | 0;
    if (f === prevFace) continue;
    if (prevFace >= 0 && f === (prevFace + 3) % 6 && f < prevFace) continue;
    S_p2[depth] = m;
    if (dfs2(CP2[cp * 10 + k], EP2[ep * 10 + k], SL22[s2 * 10 + k], depth + 1, limit, f)) return true;
    if (S_stop || S_p2abort) return false;
  }
  return false;
}

function tryPhase2(d1: number): void {
  // Replay the phase-1 path to get the G1 cubie state.
  const c = cloneCubie(S_viewCube);
  for (let i = 0; i < d1; i++) applyMove(c, S_p1[i]);
  const cp = cpOf(c.cp), ep = epOf(c.ep), s2 = slice2Of(c.ep);
  const a = PCP[cp * 24 + s2], b = PEP[ep * 24 + s2];
  const h2 = a > b ? a : b;
  const maxL2 = S_maxTotal - d1;
  if (h2 > maxL2) return;
  // Finishing one G1 state gets a fixed node cap: cheap states (short finish)
  // are worth it, expensive ones must not starve the phase-1 enumeration.
  // First deepen exactly a few levels past the lower bound, which finds the
  // shortest finish when it is close; then one first-found attempt at the
  // full limit, which still lands a solution when the finish is longer.
  S_p2start = S_nodes;
  S_p2abort = false;
  const deepEnd = Math.min(maxL2, h2 + P2_DEEPEN);
  for (let L = h2; L <= deepEnd; L++) {
    S_found2 = -1;
    if (dfs2(cp, ep, s2, 0, L, -1)) {
      recordSolution(d1, S_found2);
      return;
    }
    if (S_stop || S_p2abort) return;
  }
  if (deepEnd < maxL2) {
    S_found2 = -1;
    if (dfs2(cp, ep, s2, 0, maxL2, -1)) recordSolution(d1, S_found2);
  }
}

// Phase 1 as an explicit-stack iterative DFS, so a call can stop mid-iteration
// (node budget) and the next call resumes exactly where it left off instead
// of re-exploring the iteration from scratch. One frame per depth; `move` is
// the move that reached this node from its parent (root: -1).
type P1Frame = {
  flip: number; twist: number; slice: number;
  prevFace: number; nextM: number; depth: number; move: number; entered: boolean;
};
let S_stack: P1Frame[] = [];
function runP1Loop(): void {
  while (S_stack.length > 0) {
    if (S_stop) return;
    const f = S_stack[S_stack.length - 1];
    if (!f.entered) {
      f.entered = true;
      if (++S_nodes >= S_limit) { S_stop = true; return; }
      const a = PFS[f.flip * 495 + f.slice], b = PTS[f.twist * 495 + f.slice];
      const c = PFT[f.flip * 2187 + f.twist];
      let h = a > b ? a : b;
      if (c > h) h = c;
      if (h === 0) {
        // Fill the phase-1 path from the stack and try phase 2.
        for (let i = 0; i < f.depth; i++) S_p1[i] = S_stack[i + 1].move;
        tryPhase2(f.depth);
        if (S_stop) return;
      }
      if (f.depth >= S_d1max) { S_stack.pop(); continue; }
      // A solution through this node needs at least depth + h moves, and must
      // reach G1 within this iteration's depth limit to count here.
      if (f.depth + h > S_maxTotal || f.depth + h > S_d1max) { S_stack.pop(); continue; }
    }
    let pushed = false;
    while (f.nextM < 18) {
      const m = f.nextM++;
      const mf = (m / 3) | 0;
      if (mf === f.prevFace) continue;
      if (f.prevFace >= 0 && mf === (f.prevFace + 3) % 6 && mf < f.prevFace) continue;
      S_stack.push({
        flip: FL18[f.flip * 18 + m], twist: TW18[f.twist * 18 + m], slice: SL18[f.slice * 18 + m],
        prevFace: mf, nextM: 0, depth: f.depth + 1, move: m, entered: false,
      });
      pushed = true;
      break;
    }
    if (!pushed) S_stack.pop();
  }
}

// Solve one view of a cube: at most maxTotal moves, at most nodeBudget nodes.
// Phase 1 runs as IDA*: its depth limit rises from `state.nextD1` to 12, so
// shallow G1 states (and short solutions) are found before deep ones. The
// phase-1 stack lives in `state`, so a call that runs out of nodes resumes
// mid-iteration instead of redoing it, and later calls pick up where the
// last one stopped (depths already fully explored cannot improve under a
// tighter bound, since their shortest phase-2 finishes are already recorded).
// Returns the best move list found (in this view's coordinates), or null.
function solveView(cube: Cubie, maxTotal: number, nodeBudget: number,
  state: { nextD1: number; stack: P1Frame[]; d1max: number }): number[] | null {
  S_viewCube = cube;
  S_nodes = 0;
  S_limit = nodeBudget;
  S_stop = false;
  S_bestLen = 99;
  S_best = [];
  S_maxTotal = maxTotal;
  const flip = flipOf(cube.eo), twist = twistOf(cube.co), slice = sliceOf(cube.ep);
  const a = PFS[flip * 495 + slice], b = PTS[twist * 495 + slice];
  const c = PFT[flip * 2187 + twist];
  let h1 = a > b ? a : b;
  if (c > h1) h1 = c;
  S_stack = state.stack;
  while (!S_stop) {
    if (S_stack.length === 0) {
      if (state.nextD1 < h1) state.nextD1 = h1;
      if (state.nextD1 > MAX_P1) break;
      state.d1max = state.nextD1;
      S_d1max = state.d1max;
      S_stack.push({ flip, twist, slice, prevFace: -1, nextM: 0, depth: 0, move: -1, entered: false });
    }
    S_d1max = state.d1max;
    runP1Loop();
    if (S_stack.length === 0) state.nextD1 = state.d1max + 1;
  }
  state.stack = S_stack;
  return S_bestLen < 99 ? S_best : null;
}

// ---------------------------------------------------------------------------
// Views: relabel the cube so another axis becomes the phase-1 (UD) axis,
// optionally on the inverse cube. A whole-cube rotation R maps facelets by
// (position, normal) -> (R(position), R(normal)) and renames each sticker's
// colour by the face its normal rotates to.
// ---------------------------------------------------------------------------
type Vec = [number, number, number];
const NORMAL_OF_FACE: Vec[] = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
function faceOfNormal(n: Vec): number {
  for (let f = 0; f < 6; f++) {
    const v = NORMAL_OF_FACE[f];
    if (v[0] === n[0] && v[1] === n[1] && v[2] === n[2]) return f;
  }
  return -1;
}
// Facelet (face,row,col) -> position; and (position,normal) -> facelet index.
function faceletPos(face: number, row: number, col: number): Vec {
  if (face === 0) return [col - 1, 1, row - 1];
  if (face === 1) return [1, 1 - row, 1 - col];
  if (face === 2) return [col - 1, 1 - row, 1];
  if (face === 3) return [col - 1, -1, 1 - row];
  if (face === 4) return [-1, 1 - row, col - 1];
  return [1 - col, 1 - row, -1];
}
function faceletIndex(p: Vec, n: Vec): number {
  const f = faceOfNormal(n);
  let row: number, col: number;
  const [x, y, z] = p;
  if (f === 0) { row = z + 1; col = x + 1; }
  else if (f === 1) { row = 1 - y; col = 1 - z; }
  else if (f === 2) { row = 1 - y; col = x + 1; }
  else if (f === 3) { row = 1 - z; col = x + 1; }
  else if (f === 4) { row = 1 - y; col = z + 1; }
  else { row = 1 - y; col = 1 - x; }
  return f * 9 + row * 3 + col;
}
// Rotations: Rz(+90) makes old R the new U; Rx(-90) makes old F the new U.
const ROTATIONS: ((v: Vec) => Vec)[] = [
  ([x, y, z]) => [x, y, z],
  ([x, y, z]) => [-y, x, z],
  ([x, y, z]) => [x, z, -y],
];
const INV_ROTATIONS: ((v: Vec) => Vec)[] = [
  ([x, y, z]) => [x, y, z],
  ([x, y, z]) => [y, -x, z],
  ([x, y, z]) => [x, -z, y],
];
function relabelFacelets(s: string, rot: (v: Vec) => Vec): string {
  // rename[old face] = new face: the face whose normal is rot(old normal).
  const rename = new Array<number>(6);
  for (let f = 0; f < 6; f++) rename[f] = faceOfNormal(rot(NORMAL_OF_FACE[f]));
  const out = new Array<string>(54);
  for (let i = 0; i < 54; i++) {
    const face = (i / 9) | 0, rc = i % 9, row = (rc / 3) | 0, col = rc % 3;
    const p = faceletPos(face, row, col);
    const n = NORMAL_OF_FACE[face];
    const ni = faceletIndex(rot(p), rot(n));
    out[ni] = FACES[rename[FACES.indexOf(s[i])]];
  }
  return out.join('');
}
// Map a move list from relabelled coordinates back to the original cube:
// a move about relabelled face f' is a move about the original face whose
// normal rotates to f' (i.e. invRot applied to f'), same power.
function unmapMoves(moves: number[], invRot: (v: Vec) => Vec): number[] {
  const faceMap = new Array<number>(6);
  for (let f = 0; f < 6; f++) faceMap[f] = faceOfNormal(invRot(NORMAL_OF_FACE[f]));
  return moves.map((m) => faceMap[(m / 3) | 0] * 3 + (m % 3));
}

// ---------------------------------------------------------------------------
// Driver: one cube across its six views, as a resumable job. The job keeps
// the per-view search state, so later improvement chunks resume the phase-1
// depths instead of redoing them, and the whole set's budget can be aimed
// at the cubes whose solutions are still long.
// ---------------------------------------------------------------------------
type ViewPrep = { inv: boolean; axis: number; relabelled: Cubie };
type Job = {
  cube: Cubie;
  prepared: ViewPrep[];
  viewState: { nextD1: number }[];
  viewBest: (number[] | null)[];
  best: number[] | null;
  spent: number;
};
function mapBack(moves: number[], v: ViewPrep): number[] {
  let out = unmapMoves(moves, INV_ROTATIONS[v.axis]);
  if (v.inv) out = invertMoves(out);
  return out;
}
function makeJob(cube: Cubie): Job {
  // Six views: 3 axes x {cube, inverse}.
  const prepared: ViewPrep[] = [];
  for (let axis = 0; axis < 3; axis++) {
    for (const inv of [false, true]) {
      const c = inv ? invertCubie(cube) : cube;
      const relabelled = cubeFromFacelets(relabelFacelets(cubeToFacelets(c), ROTATIONS[axis]));
      if (relabelled === null) throw new Error('relabel failed');
      prepared.push({ inv, axis, relabelled });
    }
  }
  return {
    cube,
    prepared,
    viewState: [
      { nextD1: 0, stack: [] as P1Frame[], d1max: 0 },
      { nextD1: 0, stack: [] as P1Frame[], d1max: 0 },
      { nextD1: 0, stack: [] as P1Frame[], d1max: 0 },
      { nextD1: 0, stack: [] as P1Frame[], d1max: 0 },
      { nextD1: 0, stack: [] as P1Frame[], d1max: 0 },
      { nextD1: 0, stack: [] as P1Frame[], d1max: 0 },
    ],
    viewBest: [null, null, null, null, null, null],
    best: null,
    spent: 0,
    nextView: 0,
  };
}
// Run one solveView call on a view and fold the result into the job.
function runView(job: Job, i: number, maxTotal: number, chunk: number): void {
  const got = solveView(job.prepared[i].relabelled, maxTotal, chunk, job.viewState[i]);
  job.spent += S_nodes;
  if (got !== null) {
    const mapped = mapBack(got, job.prepared[i]);
    job.viewBest[i] = mapped;
    if (job.best === null || mapped.length < job.best.length) job.best = mapped;
  }
}
// Focused improvement: spend the whole chunk on ONE live view (rotating
// through them). A phase-1 depth iteration costs millions of nodes, so
// splitting a chunk across views leaves every iteration half-finished and
// nothing improves; a big focused chunk can complete an iteration and
// actually find a shorter solution.
function improveJobFocused(job: Job, chunkBudget: number): void {
  const live = [0, 1, 2, 3, 4, 5].filter((i) => job.viewState[i].stack.length > 0 || job.viewState[i].nextD1 <= MAX_P1);
  if (live.length === 0) return;
  const i = live[job.nextView % live.length];
  job.nextView++;
  runView(job, i, job.best === null ? 22 : job.best.length - 1, chunkBudget);
}
// Improvement loop: spend up to chunkBudget nodes round-robin over the live
// views (best first), always hunting for a solution shorter than the best.
function improveJob(job: Job, chunkBudget: number): void {
  const end = job.spent + chunkBudget;
  const order = [0, 1, 2, 3, 4, 5].sort((a, b) => {
    const la = job.viewBest[a] === null ? 99 : job.viewBest[a]!.length;
    const lb = job.viewBest[b] === null ? 99 : job.viewBest[b]!.length;
    return la - lb;
  });
  let oi = 0;
  while (job.spent < end) {
    const live = order.filter((i) => job.viewState[i].stack.length > 0 || job.viewState[i].nextD1 <= MAX_P1);
    if (live.length === 0) return;
    const i = live[oi % live.length];
    oi++;
    const chunk = Math.min(250000, end - job.spent);
    if (chunk <= 0) return;
    runView(job, i, job.best === null ? 22 : job.best.length - 1, chunk);
  }
}
// First solve of a cube: quick scan of all six views, then improvement,
// then (only if nothing was found) a widened-bound fallback.
function startJob(cube: Cubie, budget: number): Job {
  const job = makeJob(cube);
  const perViewFirst = Math.max(20000, Math.floor(budget * 0.35 / 6));
  for (let i = 0; i < 6; i++) {
    const chunk = Math.min(perViewFirst, budget - job.spent);
    if (chunk <= 0) break;
    runView(job, i, 22, chunk);
  }
  improveJob(job, Math.max(0, budget * 0.85 - job.spent));
  if (job.best === null) {
    for (const v of job.viewState) { v.nextD1 = 0; v.stack = []; }
    for (const maxTotal of [26, 30]) {
      for (let i = 0; i < 6 && job.best === null; i++) {
        const chunk = Math.min(400000, Math.max(0, budget - job.spent));
        if (chunk <= 0) break;
        runView(job, i, maxTotal, chunk);
      }
      if (job.best !== null) break;
    }
  }
  return job;
}

// ---------------------------------------------------------------------------
// Main: read /input (or $MAKEFUN_INPUT_DIR), write /output (or $MAKEFUN_OUTPUT_DIR).
// The whole set shares one deterministic node budget; no clock is read.
// ---------------------------------------------------------------------------
const TOTAL_NODES = 100000000;
const FIRST_BUDGET = 3000000;
const IMPROVE_CHUNK = 2000000;
const FOCUSED_CHUNK = 8000000;
// Fraction of the total node budget spent in the spread (round-robin) phase
// before switching to focused chunks for the expensive deep iterations.
const SPREAD_FRACTION = 0.6;
function main(): void {
  const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  buildCoordTables();
  buildPruneTables();
  const ids = readdirSync(I).sort();
  const cubes: { id: string; cube: Cubie }[] = [];
  for (const id of ids) {
    const text = readFileSync(join(I, id, 'cube.txt'), 'utf8').trim();
    const cube = cubeFromFacelets(text);
    if (cube === null) throw new Error(`${id}/cube.txt names no cube`);
    cubes.push({ id, cube });
  }
  // Stage 1: a first solve for every cube.
  const jobs = cubes.map(({ cube }) => startJob(cube, FIRST_BUDGET));
  let spent = jobs.reduce((s, j) => s + j.spent, 0);
  // Stage 2: aim the remaining budget at the longest solutions.
  // Spread phase (round-robin 2M chunks): finishes the cheap phase-1
  // iterations (depth <= 11) across all views, securing a good baseline.
  // Focused phase (8M chunks to one view at a time): once the cheap work is
  // done (or the spread budget is used up), concentrates on completing the
  // expensive depth-12 iterations for the worst cubes, which is where the
  // remaining 1-2 move improvements come from.
  const spreadLimit = TOTAL_NODES * SPREAD_FRACTION;
  while (spent < TOTAL_NODES) {
    const order = jobs
      .filter((j) => (j.best === null || j.best.length >= 18) && j.viewState.some((v) => v.stack.length > 0 || v.nextD1 <= MAX_P1))
      .sort((a, b) => (b.best === null ? 99 : b.best.length) - (a.best === null ? 99 : a.best.length));
    if (order.length === 0) break;
    const cheapRemains = jobs.some((j) => j.viewState.some((v) => v.nextD1 <= 11));
    const focused = spent >= spreadLimit || !cheapRemains;
    for (const job of order) {
      if (spent >= TOTAL_NODES) break;
      const before = job.spent;
      if (focused) improveJobFocused(job, Math.min(FOCUSED_CHUNK, TOTAL_NODES - spent));
      else improveJob(job, Math.min(IMPROVE_CHUNK, TOTAL_NODES - spent));
      spent += job.spent - before;
    }
  }
  for (let k = 0; k < cubes.length; k++) {
    const { id, cube } = cubes[k];
    const moves = jobs[k].best;
    if (moves === null) throw new Error(`no solution found for ${id}`);
    // Verify before writing: replay the solution on the scrambled cube.
    const check = cloneCubie(cube);
    applyMoves(check, moves);
    if (!isSolved(check)) throw new Error(`solution for ${id} does not solve the cube`);
    mkdirSync(join(O, id), { recursive: true });
    writeFileSync(join(O, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
}
main();
