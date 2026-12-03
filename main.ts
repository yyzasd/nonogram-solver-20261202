// Nonogram solver for make.fun's nonogram-solver-01.
//
// Approach, in four layers, all deterministic (budgets counted in work,
// never in wall-clock time, so two runs write identical bytes):
//
//   1. Exact line solving. Each row/column is solved by dynamic
//      programming: forward/backward reachability over its blocks tells
//      which cells every consistent placement agrees on. Repeated to a
//      fixed point over rows and columns.
//   2. Placement probing. For a line with few placements, every placement
//      is tried in turn (with line solving after each); cells that come
//      out the same in every surviving trial are forced, and placements
//      that contradict are dead. One trial covers a whole line, so this
//      is far stronger per unit of work than probing single cells.
//   3. Depth-first search. Branch on the placements of the most
//      constrained line (or on one cell when no line has few placements),
//      line-solving at every node.
//   4. Belief-propagation-guided search, for the large puzzles where
//      layers 1-3 settle almost nothing. Belief propagation over the
//      row/column automaton factors gives a per-cell probability of
//      being filled (about 99% accurate on the large puzzles); a
//      depth-first search then branches on cells in decreasing
//      confidence order, trying the BP-preferred value first, with line
//      solving at every node. No cell is ever hard-fixed from BP: every
//      assignment is a branch point that backtracking can revisit, so
//      the few cells BP gets wrong are corrected by the search.
//
// Input:  /input/<id>/puzzle.txt ("<width> <height>", then one line of
//         block lengths per row, then one per column; "0" is an empty clue)
// Output: /output/<id>/solution.txt (one line per row, '#' filled, '.' empty)
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Work budgets (counted, never timed, so the run is deterministic).
const PROBE_WORK = 200000; // line solves spent inside probing, per puzzle
const CELL_PROBE_WORK = 150000; // line solves spent inside cell probing, per puzzle
const PROBE_PLACEMENT_CAP = 48; // probe a line only with this many placements
const PROBE_MAX_PASSES = 8; // probing passes over all lines, per puzzle
const DFS_NODE_BUDGET = 8000; // search nodes, per puzzle
const DFS_PLACEMENT_CAP = 128; // branch on a line only with few placements
const DFS_UNKNOWN_GATE = 2500; // skip the search when more cells are unknown
const BP_ITERS = 50; // belief propagation rounds, per puzzle
const BP_DAMPING = 0.7; // belief propagation damping
const BP_EPS = 1e-9; // weight of a ruled-out value for a known cell
const BP_DFS_NODE_BUDGET = 20000; // BP-guided search nodes, per puzzle

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };
type Status = 'solved' | 'stuck' | 'contradiction';

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

// Scratch tables for solveLine, grown once to the longest line seen and
// reused by every call, so the hot path allocates nothing.
const scratch = {
  preEmpty: new Int32Array(0),
  preFilled: new Int32Array(0),
  fwd: new Uint8Array(0),
  bwd: new Uint8Array(0),
  canEmpty: new Uint8Array(0),
  fillMark: new Int32Array(0),
};

function ensureScratch(L: number, k: number): void {
  if (scratch.preEmpty.length < L + 1) {
    scratch.preEmpty = new Int32Array(L + 1);
    scratch.preFilled = new Int32Array(L + 1);
    scratch.canEmpty = new Uint8Array(L);
    scratch.fillMark = new Int32Array(L + 1);
  }
  if (scratch.fwd.length < (k + 1) * (L + 1)) scratch.fwd = new Uint8Array((k + 1) * (L + 1));
  if (scratch.bwd.length < (k + 1) * (L + 2)) scratch.bwd = new Uint8Array((k + 1) * (L + 2));
}

/**
 * Solve one line exactly: `line` (cells) against `clue`. Every placement of
 * the blocks consistent with the known cells is considered; cells every
 * placement agrees on are written into `out`, the rest stay UNKNOWN.
 * Returns false when no placement fits (a contradiction).
 */
function solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
  const L = line.length;
  const k = clue.length;
  ensureScratch(L, k);
  const { preEmpty, preFilled, fwd, bwd, canEmpty, fillMark } = scratch;
  for (let i = 0; i < L; i++) {
    preEmpty[i + 1] = preEmpty[i]! + (line[i] === EMPTY ? 1 : 0);
    preFilled[i + 1] = preFilled[i]! + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, b: number): boolean => preEmpty[b]! - preEmpty[a]! === 0;
  const noFilled = (a: number, b: number): boolean => preFilled[b]! - preFilled[a]! === 0;
  // fwd[j * (L + 1) + i]: blocks 0..j-1 fit inside [0, i).
  const W1 = L + 1;
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    fwd[base] = 0; // no block fits in an empty prefix; the scratch is reused,
    // so this entry must be written, not left over from an earlier call.
    for (let i = 1; i <= L; i++) {
      let ok = fwd[base + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        ok = j === 1 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1;
      }
      fwd[base + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  // bwd[j * (L + 2) + i]: blocks j..k-1 fit inside [i, L).
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    // Blocks j..k-1 cannot fit in an empty suffix; the scratch is reused,
    // so these two entries must be written, not left over from an earlier call.
    bwd[base + L] = 0;
    bwd[base + L + 1] = 0;
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[base + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        ok = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[next + e + 1] === 1;
      }
      bwd[base + i] = ok ? 1 : 0;
    }
  }
  // A cell can stay empty when some split of the blocks leaves it out.
  canEmpty.fill(0, 0, L);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // A cell must be filled when some block covers it in every placement:
  // mark every cell covered by at least one feasible placement of a block.
  fillMark.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right =
        j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]!++;
      fillMark[e]!--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c]!;
    const mustFill = run > 0;
    const mayEmpty = canEmpty[c] === 1;
    if (!mustFill && !mayEmpty) return false;
    out[c] = mustFill && mayEmpty ? UNKNOWN : mustFill ? FILLED : EMPTY;
  }
  return true;
}

/** Whether a fully known line's blocks equal its clue. */
function clueMatches(line: Int8Array, clue: number[]): boolean {
  let bi = 0;
  let run = 0;
  for (let i = 0; i < line.length; i++) {
    if (line[i] === FILLED) run++;
    else if (run > 0) {
      if (bi >= clue.length || clue[bi] !== run) return false;
      bi++;
      run = 0;
    }
  }
  if (run > 0) {
    if (bi >= clue.length || clue[bi] !== run) return false;
    bi++;
  }
  return bi === clue.length;
}

/** The block lengths of a line of cells (FILLED or not). */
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

/** Whether a grid with no unknown cell satisfies every clue. */
function verify(puzzle: Puzzle, grid: Int8Array): boolean {
  const { width: W, height: H, rows, cols } = puzzle;
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), rows[y]!)) return false;
  for (let x = 0; x < W; x++) {
    const col: number[] = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
    if (!same(lineClue(col), cols[x]!)) return false;
  }
  return true;
}

/**
 * Line solving to a fixed point on `grid` (changed in place), from the dirty
 * lines given (all of them by default). Stops at `budget` with 'stuck'.
 * `work` counts the lines actually solved.
 */
function lineSolve(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: number = Infinity,
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
  trail: number[] | null = null,
): { status: Status; work: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more; ) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x]!;
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        // A fully known line is never re-solved by the DP, so check it
        // directly: a contradiction here must be reported now, not only
        // when the whole grid is filled, or a search only learns about
        // it after wasting every decision that filled the rest of the
        // grid. This is what lets the BP-guided search finish the
        // largest puzzles instead of refilling a wrong grid over and over.
        if (!clueMatches(rowBuf, rows[y]!)) return { status: 'contradiction', work };
        continue;
      }
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y]!, rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x]!;
          if (trail) trail.push(y * W + x);
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x]!;
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) {
        if (!clueMatches(colBuf, cols[x]!)) return { status: 'contradiction', work };
        continue;
      }
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x]!, colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y]!;
          if (trail) trail.push(y * W + x);
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  return { status: verify(puzzle, grid) ? 'solved' : 'contradiction', work };
}

/**
 * The number of placements of a line consistent with its known cells,
 * capped at cap + 1 (a huge count is reported as cap + 1, cheaply).
 */
function countPlacements(line: Int8Array, clue: number[], cap: number): number {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const cnt = new Float64Array((k + 1) * W1);
  let filled = 0;
  for (let i = 0; i <= L; i++) {
    if (i > 0 && line[i - 1] === FILLED) filled++;
    cnt[i] = filled === 0 ? 1 : 0;
  }
  const preEmpty = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) preEmpty[i + 1] = preEmpty[i]! + (line[i] === EMPTY ? 1 : 0);
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    for (let i = 0; i <= L; i++) {
      let c = 0;
      if (i > 0 && line[i - 1] !== FILLED) c += cnt[j * W1 + i - 1]!;
      const s = i - len;
      if (s >= 0 && preEmpty[i]! - preEmpty[s]! === 0) {
        if (j === 1) c += cnt[s]!;
        else if (s >= 1 && line[s - 1] !== FILLED) c += cnt[(j - 1) * W1 + s - 1]!;
      }
      cnt[j * W1 + i] = Math.min(c, cap + 1);
    }
  }
  return cnt[k * W1 + L]!;
}

/** Every placement of a line consistent with its known cells (up to limit). */
function enumPlacements(line: Int8Array, clue: number[], limit: number): Int8Array[] {
  const L = line.length;
  const k = clue.length;
  const out: Int8Array[] = [];
  const cur = new Int8Array(L);
  function rec(j: number, pos: number): void {
    if (out.length >= limit) return;
    if (j === k) {
      for (let i = pos; i < L; i++) if (line[i] === FILLED) return;
      out.push(cur.slice());
      return;
    }
    const len = clue[j]!;
    for (let s = pos; s + len <= L; s++) {
      if (out.length >= limit) return;
      let ok = true;
      for (let t = pos; t < s; t++) if (line[t] === FILLED) { ok = false; break; }
      if (!ok) break;
      for (let t = s; t < s + len; t++) if (line[t] === EMPTY) { ok = false; break; }
      if (!ok) continue;
      const after = s + len;
      if (j < k - 1) {
        if (after >= L) break;
        if (line[after] === FILLED) continue;
      }
      for (let t = s; t < s + len; t++) cur[t] = 1;
      rec(j + 1, j === k - 1 ? after : after + 1);
      for (let t = s; t < s + len; t++) cur[t] = 0;
      if (line[s] === FILLED) break;
    }
  }
  rec(0, 0);
  return out;
}

/**
 * Placement probing on `grid` (changed in place). After line solving to a
 * fixed point, every line with few placements is probed: each placement is
 * tried in turn with line solving, and the cells that come out the same in
 * every surviving trial are forced. Passes repeat until one moves nothing
 * or the work budget runs out.
 */
function probe(puzzle: Puzzle, grid: Int8Array, budget: number): { status: Status; work: number } {
  const { width: W, height: H, rows, cols } = puzzle;
  let work = 0;
  const first = lineSolve(puzzle, grid, budget);
  work += first.work;
  if (first.status !== 'stuck' || work >= budget) return { status: first.status, work };
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  // Scratch for the intersection of trial grids, one line at a time.
  const inter = new Int8Array(Math.max(W, H));
  const differs = new Uint8Array(Math.max(W, H));
  for (let pass = 0; pass < PROBE_MAX_PASSES; pass++) {
    let moved = false;
    // Rows, then columns; each line is probed at most once per pass.
    for (let isRow = 0; isRow < 2 && work < budget; isRow++) {
      const n = isRow === 0 ? H : W;
      for (let idx = 0; idx < n && work < budget; idx++) {
        const L = isRow === 0 ? W : H;
        const buf = isRow === 0 ? rowBuf : colBuf;
        const clue = isRow === 0 ? rows[idx]! : cols[idx]!;
        let unknown = 0;
        for (let i = 0; i < L; i++) {
          buf[i] = isRow === 0 ? grid[idx * W + i]! : grid[i * W + idx]!;
          if (buf[i] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        if (countPlacements(buf, clue, PROBE_PLACEMENT_CAP) > PROBE_PLACEMENT_CAP) continue;
        const placements = enumPlacements(buf, clue, PROBE_PLACEMENT_CAP);
        if (placements.length <= 1) continue; // line solving already settled it
        let survivors = 0;
        inter.fill(0, 0, L);
        differs.fill(0, 0, L);
        for (const pl of placements) {
          if (work >= budget) break;
          const g = grid.slice();
          if (isRow === 0) {
            for (let x = 0; x < W; x++) g[idx * W + x] = pl[x]! ? FILLED : EMPTY;
          } else {
            for (let y = 0; y < H; y++) g[y * W + idx] = pl[y]! ? FILLED : EMPTY;
          }
          const dr = new Uint8Array(H);
          const dc = new Uint8Array(W);
          if (isRow === 0) {
            dr[idx] = 1;
            dc.fill(1);
          } else {
            dr.fill(1);
            dc[idx] = 1;
          }
          const r = lineSolve(puzzle, g, budget - work, dr, dc);
          work += r.work;
          if (r.status === 'solved') {
            grid.set(g);
            return { status: 'solved', work };
          }
          if (r.status === 'contradiction') continue; // placement is dead
          survivors++;
          for (let i = 0; i < L; i++) {
            const v = isRow === 0 ? g[idx * W + i]! : g[i * W + idx]!;
            if (survivors === 1) inter[i] = v;
            else if (inter[i] !== v) differs[i] = 1;
          }
        }
        if (survivors === 0) return { status: 'contradiction', work };
        let changed = false;
        for (let i = 0; i < L; i++) {
          if (differs[i] === 1 || inter[i] === UNKNOWN) continue;
          if (isRow === 0) {
            if (grid[idx * W + i] === UNKNOWN) {
              grid[idx * W + i] = inter[i]!;
              changed = true;
            }
          } else if (grid[i * W + idx] === UNKNOWN) {
            grid[i * W + idx] = inter[i]!;
            changed = true;
          }
        }
        if (changed) {
          moved = true;
          const r = lineSolve(puzzle, grid, budget - work);
          work += r.work;
          if (r.status !== 'stuck') return { status: r.status, work };
          if (work >= budget) return { status: 'stuck', work };
        }
      }
    }
    if (!moved) break;
    const r = lineSolve(puzzle, grid, budget - work);
    work += r.work;
    if (r.status !== 'stuck') return { status: r.status, work };
  }
  return { status: 'stuck', work };
}

/** Line solving with one cell set, on a copy: the copy and its status. */
function trial(
  puzzle: Puzzle,
  grid: Int8Array,
  cell: number,
  value: number,
  budget: number,
): { grid: Int8Array; status: Status; work: number } {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(puzzle, g, budget, dr, dc);
  return { grid: g, status: r.status, work: r.work };
}

/**
 * Cell probing on `grid` (changed in place): line solving, then each
 * unknown cell tried filled and empty; a value that contradicts is ruled
 * out, the cells both trials agree on are set, until a full pass moves
 * nothing. This is what makes progress when every line still has too many
 * placements for placement probing to bite.
 */
function cellProbe(puzzle: Puzzle, grid: Int8Array, budget: number): { status: Status; work: number } {
  let work = 0;
  const first = lineSolve(puzzle, grid, budget);
  work += first.work;
  if (first.status !== 'stuck' || work >= budget) return { status: first.status, work };
  for (let moved = true; moved; ) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (work >= budget) return { status: 'stuck', work };
      const a = trial(puzzle, grid, cell, FILLED, budget - work);
      work += a.work;
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work };
      }
      const b = trial(puzzle, grid, cell, EMPTY, budget - work);
      work += b.work;
      if (work >= budget) return { status: 'stuck', work };
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          const rr = lineSolve(puzzle, grid, budget - work);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
    }
  }
  return { status: 'stuck', work };
}

/**
 * Depth-first search over a partially solved grid. At each node the grid is
 * line-solved to a fixed point (only the dirty lines are re-solved, so a
 * node stays cheap); then the most constrained line is branched on: every
 * placement is tried in turn when there are few of them, otherwise a single
 * cell of that line is tried both ways. Nodes are counted, never timed.
 *
 * `dirtyRows`/`dirtyCols` name the lines that may have changed since the
 * parent's fixed point (null = all of them, for the root call).
 */
function dfs(
  puzzle: Puzzle,
  grid: Int8Array,
  budget: { nodes: number },
  dirtyRows: Uint8Array | null = null,
  dirtyCols: Uint8Array | null = null,
): Int8Array | null {
  const { width: W, height: H } = puzzle;
  if (++budget.nodes > DFS_NODE_BUDGET) return null;
  const r = lineSolve(puzzle, grid, Infinity, dirtyRows, dirtyCols);
  if (r.status === 'contradiction') return null;
  if (r.status === 'solved') return grid;
  // Candidate lines, fewest unknown cells first (cheap scan, no DP yet).
  const cands: { isRow: boolean; idx: number; unk: number }[] = [];
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ isRow: true, idx: y, unk });
  }
  for (let x = 0; x < W; x++) {
    let unk = 0;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk > 0) cands.push({ isRow: false, idx: x, unk });
  }
  cands.sort((a, b) => a.unk - b.unk);
  const rowBuf = new Int8Array(W);
  const colBuf = new Int8Array(H);
  let best: { isRow: boolean; idx: number; count: number } | null = null;
  for (let ci = 0; ci < cands.length && ci < 6; ci++) {
    const c = cands[ci]!;
    let buf: Int8Array;
    let clue: number[];
    if (c.isRow) {
      buf = rowBuf;
      for (let x = 0; x < W; x++) buf[x] = grid[c.idx * W + x]!;
      clue = puzzle.rows[c.idx]!;
    } else {
      buf = colBuf;
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + c.idx]!;
      clue = puzzle.cols[c.idx]!;
    }
    const n = countPlacements(buf, clue, DFS_PLACEMENT_CAP);
    if (n === 0) return null; // no placement fits: contradiction
    if (n <= DFS_PLACEMENT_CAP) {
      best = { isRow: c.isRow, idx: c.idx, count: n };
      break;
    }
  }
  const first = cands[0]!;
  if (!best) {
    // No line with a countable few placements: branch on one cell of the
    // most constrained line.
    let cell = -1;
    if (first.isRow) {
      for (let x = 0; x < W; x++) if (grid[first.idx * W + x] === UNKNOWN) { cell = first.idx * W + x; break; }
    } else {
      for (let y = 0; y < H; y++) if (grid[y * W + first.idx] === UNKNOWN) { cell = y * W + first.idx; break; }
    }
    if (cell < 0) return null;
    const cy = (cell / W) | 0;
    const cx = cell % W;
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[cy] = 1;
      dc[cx] = 1;
      const s = dfs(puzzle, g, budget, dr, dc);
      if (s) return s;
      if (budget.nodes > DFS_NODE_BUDGET) return null;
    }
    return null;
  }
  // Branch on every placement of the chosen line.
  let lineBuf: Int8Array;
  let clue: number[];
  if (best.isRow) {
    lineBuf = new Int8Array(W);
    for (let x = 0; x < W; x++) lineBuf[x] = grid[best.idx * W + x]!;
    clue = puzzle.rows[best.idx]!;
  } else {
    lineBuf = new Int8Array(H);
    for (let y = 0; y < H; y++) lineBuf[y] = grid[y * W + best.idx]!;
    clue = puzzle.cols[best.idx]!;
  }
  const placements = enumPlacements(lineBuf, clue, DFS_PLACEMENT_CAP);
  for (const pl of placements) {
    const g = grid.slice();
    let dr: Uint8Array;
    let dc: Uint8Array;
    if (best.isRow) {
      for (let x = 0; x < W; x++) g[best.idx * W + x] = pl[x]! ? FILLED : EMPTY;
      dr = new Uint8Array(H);
      dc = new Uint8Array(W).fill(1);
      dr[best.idx] = 1;
    } else {
      for (let y = 0; y < H; y++) g[y * W + best.idx] = pl[y]! ? FILLED : EMPTY;
      dr = new Uint8Array(H).fill(1);
      dc = new Uint8Array(W);
      dc[best.idx] = 1;
    }
    const s = dfs(puzzle, g, budget, dr, dc);
    if (s) return s;
    if (budget.nodes > DFS_NODE_BUDGET) return null;
  }
  return null;
}

// ---- Belief propagation over row/column automaton factors ----
// One factor per line; cells are binary variables of degree 2 (one row
// factor, one column factor). Messages are weighted automaton
// forward-backward passes; a cell's belief is the product of its two
// incoming messages. Fixed iteration count and damping, no clock, no
// randomness: the beliefs are a deterministic function of the puzzle.
type Auto = { nStates: number; trans0: Int32Array; trans1: Int32Array; accept: Uint8Array };

// The automaton for one clue: states are (block index, run length), with
// a final state once every block is placed. trans0/trans1 give the next
// state on emitting an empty/filled cell, or -1 when it cannot be emitted.
function buildAuto(clue: number[]): Auto {
  const k = clue.length;
  const offsets = new Int32Array(k + 1);
  for (let j = 0; j < k; j++) offsets[j + 1] = offsets[j]! + clue[j]! + 1;
  const nStates = offsets[k]! + 1;
  const trans0 = new Int32Array(nStates).fill(-1);
  const trans1 = new Int32Array(nStates).fill(-1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let r = 0; r <= len; r++) {
      const s = offsets[j]! + r;
      if (r === 0) {
        trans0[s] = s;
        trans1[s] = s + 1;
      } else if (r < len) {
        trans1[s] = s + 1;
      } else {
        trans0[s] = offsets[j + 1]!;
      }
    }
  }
  trans0[offsets[k]!] = offsets[k]!;
  const accept = new Uint8Array(nStates);
  accept[offsets[k]!] = 1;
  if (k > 0) accept[offsets[k - 1]! + clue[k - 1]!] = 1;
  return { nStates, trans0, trans1, accept };
}

// Factor-to-cell messages for one line. w[i*2+b] is the incoming
// probability of cell i being b (from the other factor); msg[i*2+b] is
// the outgoing message. F and B are caller-provided scratch of
// (L+1)*nStates, reused across calls. Returns false when no placement
// fits the weights.
function factorMessages(
  auto: Auto,
  L: number,
  w: Float64Array,
  msg: Float64Array,
  F: Float64Array,
  B: Float64Array,
): boolean {
  const S = auto.nStates;
  const { trans0, trans1, accept } = auto;
  F.fill(0, 0, (L + 1) * S);
  F[0] = 1;
  for (let i = 0; i < L; i++) {
    const fBase = i * S;
    const nBase = (i + 1) * S;
    const w0 = w[i * 2]!;
    const w1 = w[i * 2 + 1]!;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      const f = F[fBase + s]!;
      if (f === 0) continue;
      const s0 = trans0[s]!;
      const s1 = trans1[s]!;
      if (s0 >= 0 && w0 > 0) {
        const v = f * w0;
        F[nBase + s0]! += v;
        sum += v;
      }
      if (s1 >= 0 && w1 > 0) {
        const v = f * w1;
        F[nBase + s1]! += v;
        sum += v;
      }
    }
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) F[nBase + s]! *= inv;
  }
  B.fill(0, 0, (L + 1) * S);
  let bsum = 0;
  for (let s = 0; s < S; s++) {
    if (accept[s]) {
      B[L * S + s] = 1;
      bsum++;
    }
  }
  if (bsum === 0) return false;
  const binv = 1 / bsum;
  for (let s = 0; s < S; s++) B[L * S + s]! *= binv;
  for (let i = L - 1; i >= 0; i--) {
    const cBase = i * S;
    const nBase = (i + 1) * S;
    const w0 = w[i * 2]!;
    const w1 = w[i * 2 + 1]!;
    let sum = 0;
    for (let s = 0; s < S; s++) {
      let tot = 0;
      const s0 = trans0[s]!;
      const s1 = trans1[s]!;
      if (s0 >= 0 && w0 > 0) tot += w0 * B[nBase + s0]!;
      if (s1 >= 0 && w1 > 0) tot += w1 * B[nBase + s1]!;
      B[cBase + s] = tot;
      sum += tot;
    }
    if (sum === 0) return false;
    const inv = 1 / sum;
    for (let s = 0; s < S; s++) B[cBase + s]! *= inv;
  }
  for (let i = 0; i < L; i++) {
    const fBase = i * S;
    const bBase = (i + 1) * S;
    let m0 = 0;
    let m1 = 0;
    for (let s = 0; s < S; s++) {
      const f = F[fBase + s]!;
      if (f === 0) continue;
      const s0 = trans0[s]!;
      const s1 = trans1[s]!;
      if (s0 >= 0) m0 += f * B[bBase + s0]!;
      if (s1 >= 0) m1 += f * B[bBase + s1]!;
    }
    const tot = m0 + m1;
    if (tot === 0) return false;
    msg[i * 2] = m0 / tot;
    msg[i * 2 + 1] = m1 / tot;
  }
  return true;
}

// Run BP on the puzzle; known cells in `grid` act as strong evidence.
// Returns the belief P(filled) per cell, or null when a factor dies.
function runBP(puzzle: Puzzle, grid: Int8Array): Float64Array | null {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowAuto = rows.map(buildAuto);
  const colAuto = cols.map(buildAuto);
  const rowMsg = new Float64Array(H * W * 2).fill(0.5);
  const colMsg = new Float64Array(H * W * 2).fill(0.5);
  let maxS = 0;
  for (const a of rowAuto) maxS = Math.max(maxS, a.nStates);
  for (const a of colAuto) maxS = Math.max(maxS, a.nStates);
  const maxL = Math.max(W, H);
  const F = new Float64Array((maxL + 1) * maxS);
  const B = new Float64Array((maxL + 1) * maxS);
  const w = new Float64Array(maxL * 2);
  const msg = new Float64Array(maxL * 2);
  const knownWeight = (cell: number, b: number): number => {
    const g = grid[cell]!;
    if (g === UNKNOWN) return -1; // use the incoming message
    return g === FILLED ? (b === 1 ? 1 : BP_EPS) : b === 0 ? 1 : BP_EPS;
  };
  for (let it = 0; it < BP_ITERS; it++) {
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        const kw0 = knownWeight(c, 0);
        const kw1 = knownWeight(c, 1);
        w[x * 2] = kw0 < 0 ? colMsg[c * 2]! : kw0;
        w[x * 2 + 1] = kw1 < 0 ? colMsg[c * 2 + 1]! : kw1;
      }
      if (!factorMessages(rowAuto[y]!, W, w, msg, F, B)) return null;
      for (let x = 0; x < W; x++) {
        const c = y * W + x;
        const o0 = rowMsg[c * 2]!;
        const o1 = rowMsg[c * 2 + 1]!;
        rowMsg[c * 2] = BP_DAMPING * msg[x * 2]! + (1 - BP_DAMPING) * o0;
        rowMsg[c * 2 + 1] = BP_DAMPING * msg[x * 2 + 1]! + (1 - BP_DAMPING) * o1;
      }
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        const kw0 = knownWeight(c, 0);
        const kw1 = knownWeight(c, 1);
        w[y * 2] = kw0 < 0 ? rowMsg[c * 2]! : kw0;
        w[y * 2 + 1] = kw1 < 0 ? rowMsg[c * 2 + 1]! : kw1;
      }
      if (!factorMessages(colAuto[x]!, H, w, msg, F, B)) return null;
      for (let y = 0; y < H; y++) {
        const c = y * W + x;
        const o0 = colMsg[c * 2]!;
        const o1 = colMsg[c * 2 + 1]!;
        colMsg[c * 2] = BP_DAMPING * msg[y * 2]! + (1 - BP_DAMPING) * o0;
        colMsg[c * 2 + 1] = BP_DAMPING * msg[y * 2 + 1]! + (1 - BP_DAMPING) * o1;
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let c = 0; c < W * H; c++) {
    const r0 = rowMsg[c * 2]!;
    const r1 = rowMsg[c * 2 + 1]!;
    const c0 = colMsg[c * 2]!;
    const c1 = colMsg[c * 2 + 1]!;
    const p1 = r1 * c1;
    const p0 = r0 * c0;
    belief[c] = p0 + p1 > 0 ? p1 / (p0 + p1) : 0.5;
  }
  return belief;
}

// BP-guided depth-first search (iterative, with a trail for undo).
// Cells are branched on in decreasing BP-confidence order; the
// BP-preferred value is tried first and backtracking corrects the few
// cells BP gets wrong. No cell is ever hard-fixed: every assignment is
// a branch point that backtracking can revisit. lineSolve runs at every
// node on the dirty lines only, so a wrong branch contradicts as soon
// as its line can no longer fit any placement, and the forced cells it
// fills cascade into the next branches.
function bpDfs(
  puzzle: Puzzle,
  grid: Int8Array,
  belief: Float64Array,
  budget: { nodes: number },
): Int8Array | null {
  const { width: W, height: H } = puzzle;
  const order: number[] = [];
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) order.push(i);
  order.sort((a, b) => {
    const da = Math.abs(belief[a]! - 0.5);
    const db = Math.abs(belief[b]! - 0.5);
    if (da !== db) return db - da;
    return a - b;
  });
  const trail: number[] = [];
  const prefVal = (cell: number): number => (belief[cell]! >= 0.5 ? FILLED : EMPTY);
  const undoTo = (mark: number): void => {
    while (trail.length > mark) grid[trail.pop()!] = UNKNOWN;
  };
  const dirtyFor = (cell: number): { dr: Uint8Array; dc: Uint8Array } => {
    const dr = new Uint8Array(H);
    const dc = new Uint8Array(W);
    dr[(cell / W) | 0] = 1;
    dc[cell % W] = 1;
    return { dr, dc };
  };
  type Frame = { cell: number; p: number; stage: number; trailMark: number; resumePos: number };
  const stack: Frame[] = [];
  let pos = 0;
  // Backtrack: find the topmost frame whose other value is untried, try
  // it; pop frames whose both values failed. Returns 'solved' when a
  // retry completes the grid, 'continue' when a retry is in progress,
  // 'exhausted' when the whole tree is done.
  const backtrack = (): 'solved' | 'continue' | 'exhausted' => {
    while (stack.length > 0) {
      const f = stack[stack.length - 1]!;
      if (f.stage === 0) {
        undoTo(f.trailMark);
        f.stage = 1;
        const v = prefVal(f.cell) === FILLED ? EMPTY : FILLED;
        grid[f.cell] = v;
        trail.push(f.cell);
        const { dr, dc } = dirtyFor(f.cell);
        const r = lineSolve(puzzle, grid, Infinity, dr, dc, trail);
        if (r.status === 'solved') return 'solved';
        if (r.status === 'contradiction') {
          undoTo(f.trailMark);
          stack.pop();
          continue;
        }
        pos = f.resumePos;
        return 'continue';
      }
      undoTo(f.trailMark);
      stack.pop();
    }
    return 'exhausted';
  };
  const r0 = lineSolve(puzzle, grid, Infinity, null, null, trail);
  if (r0.status === 'solved') return grid;
  if (r0.status === 'contradiction') return null;
  for (;;) {
    if (++budget.nodes > BP_DFS_NODE_BUDGET) return null;
    while (pos < order.length && grid[order[pos]!] !== UNKNOWN) pos++;
    if (pos >= order.length) {
      const bt = backtrack();
      if (bt === 'solved') return grid;
      if (bt === 'exhausted') return null;
      continue;
    }
    const p = pos;
    const cell = order[p]!;
    stack.push({ cell, p, stage: 0, trailMark: trail.length, resumePos: p + 1 });
    grid[cell] = prefVal(cell);
    trail.push(cell);
    const { dr, dc } = dirtyFor(cell);
    const r = lineSolve(puzzle, grid, Infinity, dr, dc, trail);
    if (r.status === 'solved') return grid;
    if (r.status === 'contradiction') {
      const bt = backtrack();
      if (bt === 'solved') return grid;
      if (bt === 'exhausted') return null;
      continue;
    }
    pos = p + 1;
  }
}

/** Solve one puzzle: probe first, then search. Always returns a grid. */
function solvePuzzle(puzzle: Puzzle): { grid: Int8Array; solved: boolean } {
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const pr = probe(puzzle, grid, PROBE_WORK);
  if (pr.status === 'solved') return { grid, solved: true };
  if (pr.status === 'contradiction') return { grid, solved: false };
  let unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  if (unknown > DFS_UNKNOWN_GATE) {
    // The large puzzles: probing settles almost nothing here (line
    // solving alone cannot finish them by design), and the plain search
    // cannot start with this many unknowns, so cell probing would only
    // burn the shared wall-clock budget. Belief propagation sees the
    // global structure instead; the guided search finishes the puzzle
    // from there. When BP fails or the search budget runs out, answer
    // the partial grid (0 points) rather than spending more time.
    const belief = runBP(puzzle, grid);
    if (belief) {
      const budget = { nodes: 0 };
      const sol = bpDfs(puzzle, grid, belief, budget);
      if (sol) return { grid: sol, solved: true };
    }
    return { grid, solved: false };
  }
  // Placement probing bites only when lines have few placements; when it
  // stalls, fall back to probing single cells, which makes progress from a
  // blank grid where placement probing cannot start.
  const cp = cellProbe(puzzle, grid, CELL_PROBE_WORK);
  if (cp.status === 'solved') return { grid, solved: true };
  if (cp.status === 'contradiction') return { grid, solved: false };
  // With this many cells still unknown, probing settled almost nothing
  // and the search below cannot finish the puzzle inside its node budget;
  // answer the partial grid instead of burning the shared wall-clock
  // budget on it.
  unknown = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
  if (unknown > DFS_UNKNOWN_GATE) return { grid, solved: false };
  const budget = { nodes: 0 };
  const sol = dfs(puzzle, grid, budget);
  if (sol) return { grid: sol, solved: true };
  // Unfinished: answer with the partial grid, unknowns written empty.
  // It is a valid format (0 points) and keeps the instance answered.
  return { grid, solved: false };
}

function gridText(puzzle: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const puzzle = parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const { grid } = solvePuzzle(puzzle);
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
