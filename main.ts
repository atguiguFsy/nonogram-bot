// Nonogram solver: exact line solving by forward/backward DP over block
// placements, propagation to a fixed point, probing (each unknown cell tried
// both ways, a contradicting value ruled out), then depth-first search over
// the most constrained line. Deterministic: every budget is counted in line
// solves, never in wall-clock time, so two runs write the same bytes.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then one clue line per
//         row top to bottom, then one per column left to right; an empty
//         line's clue is "0").
// Output: /output/<id>/solution.txt, one line per row of '#' / '.' cells.
// A puzzle left unsolved inside its budget still gets a well-formed grid
// (unknown cells written '.'), so every instance is always answered.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budget for the whole set, counted in line solves. Each puzzle gets an
// equal share of what is left when it starts, capped so one hard puzzle
// cannot eat the wall budget the whole set shares (the big puzzles do not
// fall to this search even with several times the cap, so the cap is spent
// where it can still win: the small and mid-size puzzles).
const TOTAL_WORK_BUDGET = 2000000;
const MAX_SHARE_PER_PUZZLE = 150000;
let workUsed = 0;
// Probing work allowed for one puzzle (a share of its own budget).
const PROBE_WORK_CAP = 100000;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function parsePuzzle(text: string): Puzzle {
  const lines = text.split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (s: string): number[] => {
    const t = s.trim();
    if (t === '0' || t === '') return [];
    return t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

// ---- line solver (scratch buffers reused across calls: solveLine is only
// ever called sequentially, never re-entrantly) ----
const MAXL = 128;
const MAXK = 64;
const prefBuf = new Uint8Array((MAXK + 1) * (MAXL + 1));
const suffBuf = new Uint8Array((MAXK + 1) * (MAXL + 1));
const fbBuf = new Int32Array(MAXL + 1);
const ebBuf = new Int32Array(MAXL + 1);
const fmBuf = new Int32Array(MAXL + 1);
const rowBuf = new Int8Array(MAXL);
const rowOut = new Int8Array(MAXL);
const colBuf = new Int8Array(MAXL);
const colOut = new Int8Array(MAXL);
const colTmp = new Int8Array(MAXL);

// Solve one line exactly: `cells` (0 unknown / 1 filled / 2 empty) against
// `clue`. Writes the cells every consistent placement agrees on into `out`
// and returns true, or false when no placement fits (contradiction).
function solveLine(cells: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = cells.length;
  const k = clue.length;
  const W = L + 1;
  const pref = prefBuf;
  const suff = suffBuf;
  const fb = fbBuf;
  const eb = ebBuf;
  for (let i = 0; i < L; i++) {
    fb[i + 1] = fb[i]! + (cells[i] === FILLED ? 1 : 0);
    eb[i + 1] = eb[i]! + (cells[i] === EMPTY ? 1 : 0);
  }
  // Boundary entries the loops below never write (blocks in an empty
  // prefix/suffix) must be zeroed explicitly: the scratch buffers are
  // reused across calls, so a stale 1 from a longer line would otherwise
  // leak into this line's tables.
  for (let j = 1; j <= k; j++) pref[j * W] = 0;
  for (let j = 0; j < k; j++) suff[j * W + L] = 0;

  // pref[j * W + i]: blocks 0..j-1 fit inside cells [0, i).
  for (let i = 0; i <= L; i++) pref[i] = fb[i] === 0 ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (pref[base + i - 1] === 1 && cells[i - 1] !== FILLED) ok = 1;
      const s = i - len;
      if (ok === 0 && s >= 0 && eb[i]! - eb[s]! === 0) {
        if (j === 1) {
          if (pref[s] === 1) ok = 1;
        } else if (s >= 1 && cells[s - 1] !== FILLED && pref[prev + s - 1] === 1) {
          ok = 1;
        }
      }
      pref[base + i] = ok;
    }
  }
  if (pref[k * W + L] !== 1) return false;

  // suff[j * W + i]: blocks j..k-1 fit inside cells [i, L).
  for (let i = 0; i <= L; i++) suff[k * W + i] = fb[L]! - fb[i]! === 0 ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W;
    const next = (j + 1) * W;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (cells[i] !== FILLED && suff[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (ok === 0 && e <= L && eb[e]! - eb[i]! === 0) {
        if (j === k - 1) {
          if (suff[k * W + e] === 1) ok = 1;
        } else if (e < L && cells[e] !== FILLED && suff[next + e + 1] === 1) {
          ok = 1;
        }
      }
      suff[base + i] = ok;
    }
  }

  // Every placement start of every block that fits: a difference array over
  // the line marks the cells some placement covers (can be filled).
  const fillMark = fmBuf;
  for (let i = 0; i <= L; i++) fillMark[i] = 0;
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    const prev = j * W;
    const next = (j + 1) * W;
    for (let s = 0; s + len <= L; s++) {
      if (eb[s + len]! - eb[s]! !== 0) continue;
      const left =
        j === 0 ? pref[s] === 1 : s >= 1 && cells[s - 1] !== FILLED && pref[prev + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1
          ? suff[k * W + e] === 1
          : e < L && cells[e] !== FILLED && suff[next + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }

  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    if (cells[c] !== UNKNOWN) {
      out[c] = cells[c]!;
      continue;
    }
    const canFill = run > 0;
    let canEmpty = false;
    for (let j = 0; j <= k; j++) {
      if (pref[j * W + c] === 1 && suff[j * W + c + 1] === 1) {
        canEmpty = true;
        break;
      }
    }
    if (!canEmpty && !canFill) return false;
    out[c] = canFill && !canEmpty ? FILLED : !canFill && canEmpty ? EMPTY : UNKNOWN;
  }
  return true;
}

type PropResult = 'solved' | 'stuck' | 'contradiction' | 'over-budget';

// Propagate line solving to a fixed point on `grid` (changed in place).
// With no seed, every line starts dirty; with a seed cell, only its row and
// column do (the grid is already at a fixed point elsewhere), which keeps
// trial propagations cheap.
function propagate(
  p: Puzzle,
  grid: Int8Array,
  budget: number,
  seedRow = -1,
  seedCol = -1,
): PropResult {
  const { width: W, height: H } = p;
  const rowDirty = new Uint8Array(H);
  const colDirty = new Uint8Array(W);
  if (seedRow < 0) {
    rowDirty.fill(1);
    colDirty.fill(1);
  } else {
    rowDirty[seedRow] = 1;
    colDirty[seedCol] = 1;
  }
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (rowDirty[y] === 0) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++workUsed > budget) return 'over-budget';
      if (!solveLine(rowBuf.subarray(0, W), p.rows[y]!, rowOut.subarray(0, W)))
        return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (colDirty[x] === 0) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++workUsed > budget) return 'over-budget';
      if (!solveLine(colBuf.subarray(0, H), p.cols[x]!, colOut.subarray(0, H)))
        return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(p, grid) ? 'solved' : 'contradiction';
}

function lineClue(cells: ArrayLike<number>): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H } = p;
  const same = (a: number[], b: number[]): boolean =>
    a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) {
    if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
  }
  for (let x = 0; x < W; x++) {
    for (let y = 0; y < H; y++) colTmp[y] = grid[y * W + x]!;
    if (!same(lineClue(colTmp.subarray(0, H)), p.cols[x]!)) return false;
  }
  return true;
}

// Probing on `grid` (changed in place): every unknown cell tried both ways
// with propagation; a value that contradicts is ruled out, and cells both
// trials agree on are set. Runs within `budget` (an absolute work count).
function probe(p: Puzzle, grid: Int8Array, budget: number): PropResult {
  const { width: W } = p;
  let r = propagate(p, grid, budget);
  if (r !== 'stuck') return r;
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = Math.floor(cell / W);
      const x = cell % W;
      const gA = grid.slice();
      gA[cell] = FILLED;
      const ra = propagate(p, gA, budget, y, x);
      if (ra === 'over-budget') return 'over-budget';
      if (ra === 'solved') {
        grid.set(gA);
        return 'solved';
      }
      const gB = grid.slice();
      gB[cell] = EMPTY;
      const rb = propagate(p, gB, budget, y, x);
      if (rb === 'over-budget') return 'over-budget';
      if (rb === 'solved') {
        // Either trial solving is a valid grid, whatever the other did.
        grid.set(gB);
        return 'solved';
      }
      if (ra === 'contradiction' && rb === 'contradiction') return 'contradiction';
      let changed = false;
      if (ra === 'contradiction') {
        grid.set(gB);
        changed = true;
      } else if (rb === 'contradiction') {
        grid.set(gA);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && gA[i] !== UNKNOWN && gA[i] === gB[i]) {
            grid[i] = gA[i]!;
            changed = true;
          }
        }
        if (changed) {
          const rr = propagate(p, grid, budget);
          if (rr === 'over-budget') return 'over-budget';
          if (rr !== 'stuck') return rr;
        }
      }
      if (changed) moved = true;
    }
  }
  return 'stuck';
}

// Branch cell: the first unknown cell of the row or column with the fewest
// unknown cells (most constrained line first).
function branchCell(p: Puzzle, grid: Int8Array): number {
  const { width: W, height: H } = p;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

// Solve one puzzle within its work budget (an absolute count of line
// solves). Returns the solved grid, or the best partial grid when the
// budget ran out (still written out, so the instance stays answered).
function solvePuzzle(p: Puzzle, budget: number): Int8Array {
  const { width: W } = p;
  const start = new Int8Array(p.width * p.height);
  const probeBudget = Math.min(budget, workUsed + PROBE_WORK_CAP);
  const wProbe0 = workUsed;
  const pr = probe(p, start, probeBudget);
  if (DEBUG) {
    let unk = 0;
    for (const c of start) if (c === UNKNOWN) unk++;
    console.error('  probe:', pr, 'work:', workUsed - wProbe0, 'unknowns:', unk);
  }
  if (pr === 'solved') return start;
  if (pr === 'contradiction') return start;
  let overBudget = false;
  const visit = (grid: Int8Array, seedRow: number, seedCol: number): Int8Array | null => {
    if (overBudget) return null;
    const status = propagate(p, grid, budget, seedRow, seedCol);
    if (status === 'over-budget') {
      overBudget = true;
      return null;
    }
    if (status === 'contradiction') return null;
    if (status === 'solved') return grid;
    const cell = branchCell(p, grid);
    const y = Math.floor(cell / W);
    const x = cell % W;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const found = visit(g, y, x);
      if (found) return found;
      if (overBudget) return null;
    }
    return null;
  };
  const solved = visit(start, -1, -1);
  if (solved) return solved;
  return start;
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const { width: W, height: H } = p;
  const lines: string[] = [];
  for (let y = 0; y < H; y++) {
    let row = '';
    for (let x = 0; x < W; x++) row += grid[y * W + x] === FILLED ? '#' : '.';
    lines.push(row);
  }
  return lines.join('\n') + '\n';
}

const DEBUG = process.env.MAKEFUN_DEBUG === '1';
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
for (let i = 0; i < ids.length; i++) {
  const id = ids[i]!;
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  // Equal share of the remaining budget for this puzzle and the ones after,
  // capped per puzzle.
  const share = Math.min(
    Math.floor((TOTAL_WORK_BUDGET - workUsed) / (ids.length - i)),
    MAX_SHARE_PER_PUZZLE,
  );
  const budget = workUsed + Math.max(share, 1);
  const w0 = workUsed;
  const t0 = Date.now();
  const grid = solvePuzzle(puzzle, budget);
  if (DEBUG) {
    const solved = verify(puzzle, grid);
    console.error(id, 'solved:', solved, 'work:', workUsed - w0, 'ms:', Date.now() - t0);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
