// Nonogram solver for make.fun bounty nonogram-solver-01-run-20261202.
// One program answers all 10 instances in a set: exact line solving by
// forward/backward placement DP, full probing, then deterministic depth-first
// search over single cells. Deterministic by construction: every budget is
// counted in line solves, never in wall-clock time, so two runs write
// identical bytes.
//
// Input:  /input/<id>/puzzle.txt  ("<width> <height>", then row clues top to
//         bottom, then column clues left to right; an empty clue is "0").
// Output: /output/<id>/solution.txt, one line a row, '#' filled, '.' empty.
//
// A puzzle the search cannot finish inside its work budget is still answered
// with its best partial grid (unknown cells written '.'), which is valid
// format and simply earns 0 for that instance.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

type Puzzle = { width: number; height: number; rows: number[][]; cols: number[][] };

function readPuzzle(text: string): Puzzle {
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

type Status = 'solved' | 'stuck' | 'contradiction';

/** Shared work counter so every budget is deterministic. */
class Budget {
  used = 0;
  limit: number;
  constructor(limit: number) {
    this.limit = limit;
  }
  spend(n: number): boolean {
    this.used += n;
    return this.used <= this.limit;
  }
  get left(): number {
    return this.limit - this.used;
  }
}

/**
 * One puzzle's solver. All scratch buffers are allocated once and reused,
 * so a line solve costs no allocation; that is what makes the work budget
 * buy enough search on the big grids.
 */
class Ctx {
  p: Puzzle;
  M: number;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  fwd: Uint8Array;
  bwd: Uint8Array;
  canEmpty: Uint8Array;
  fillMark: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;

  constructor(p: Puzzle) {
    this.p = p;
    this.M = Math.max(p.width, p.height);
    const M = this.M;
    this.emptyBefore = new Int32Array(M + 1);
    this.filledBefore = new Int32Array(M + 1);
    this.fwd = new Uint8Array((M + 1) * (M + 1));
    this.bwd = new Uint8Array((M + 1) * (M + 2));
    this.canEmpty = new Uint8Array(M);
    this.fillMark = new Int32Array(M + 1);
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
  }

  /**
   * One line solved exactly: every placement of the clue's blocks consistent
   * with the known cells is considered; cells all placements agree on are
   * written to `out`. Returns false when no placement fits.
   */
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    const emptyBefore = this.emptyBefore;
    const filledBefore = this.filledBefore;
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i]! + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i]! + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b]! - emptyBefore[a]! === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b]! - filledBefore[a]! === 0;

    // fwd[j][i]: blocks 0..j-1 fit inside [0, i). The DP reads boundary
    // cells (fwd[j][0], bwd[j][L]) that its loops never write, so the
    // reused scratch must start zeroed, exactly like a fresh array.
    const W1 = L + 1;
    const fwd = this.fwd;
    fwd.fill(0);
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      for (let i = 1; i <= L; i++) {
        let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
        const s = i - len;
        if (!ok && s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] === 1;
          else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
        }
        fwd[j * W1 + i] = ok ? 1 : 0;
      }
    }
    if (fwd[k * W1 + L] !== 1) return false;

    // bwd[j][i]: blocks j..k-1 fit inside [i, L).
    const W2 = L + 2;
    const bwd = this.bwd;
    bwd.fill(0);
    for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      for (let i = L - 1; i >= 0; i--) {
        let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
        const e = i + len;
        if (!ok && e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] === 1;
          else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        }
        bwd[j * W2 + i] = ok ? 1 : 0;
      }
    }

    const canEmpty = this.canEmpty;
    for (let c = 0; c < L; c++) {
      canEmpty[c] = 0;
      if (line[c] === FILLED) continue;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) {
          canEmpty[c] = 1;
          break;
        }
      }
    }
    const fillMark = this.fillMark;
    for (let c = 0; c <= L; c++) fillMark[c] = 0;
    for (let j = 0; j < k; j++) {
      const len = clue[j]!;
      for (let s = 0; s + len <= L; s++) {
        if (!noEmpty(s, s + len)) continue;
        const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
        if (!left) continue;
        const e = s + len;
        const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
        if (!right) continue;
        fillMark[s]!++;
        fillMark[e]!--;
      }
    }
    let run = 0;
    for (let c = 0; c < L; c++) {
      run += fillMark[c]!;
      const f = run > 0;
      const e = canEmpty[c] === 1;
      if (!f && !e) return false;
      out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
    }
    return true;
  }

  /** Line solving to a fixed point on `grid` (changed in place). */
  propagate(
    grid: Int8Array,
    budget: Budget,
    dirtyRows: Uint8Array | null = null,
    dirtyCols: Uint8Array | null = null,
  ): { status: Status; work: number } {
    const p = this.p;
    const W = p.width;
    const H = p.height;
    const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
    const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
    const rowBuf = this.rowBuf;
    const rowOut = this.rowOut;
    const colBuf = this.colBuf;
    const colOut = this.colOut;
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
        if (unknown === 0) continue;
        if (!budget.spend(1)) return { status: 'stuck', work };
        work++;
        if (!this.solveLine(rowBuf, p.rows[y]!, rowOut)) return { status: 'contradiction', work };
        for (let x = 0; x < W; x++) {
          if (rowOut[x] !== rowBuf[x]) {
            grid[y * W + x] = rowOut[x]!;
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
        if (unknown === 0) continue;
        if (!budget.spend(1)) return { status: 'stuck', work };
        work++;
        if (!this.solveLine(colBuf, p.cols[x]!, colOut)) return { status: 'contradiction', work };
        for (let y = 0; y < H; y++) {
          if (colOut[y] !== colBuf[y]) {
            grid[y * W + x] = colOut[y]!;
            rowDirty[y] = 1;
            more = true;
          }
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
    return { status: this.verify(grid) ? 'solved' : 'contradiction', work };
  }

  verify(grid: Int8Array): boolean {
    const p = this.p;
    const W = p.width;
    const H = p.height;
    const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) if (!same(lineClue(grid.subarray(y * W, (y + 1) * W)), p.rows[y]!)) return false;
    for (let x = 0; x < W; x++) {
      const col: number[] = [];
      for (let y = 0; y < H; y++) col.push(grid[y * W + x]!);
      if (!same(lineClue(col), p.cols[x]!)) return false;
    }
    return true;
  }

  /** One trial: set one cell, propagate on a copy. */
  trial(grid: Int8Array, cell: number, value: number, budget: Budget): { grid: Int8Array; status: Status } {
    const g = grid.slice();
    g[cell] = value;
    const dr = new Uint8Array(this.p.height);
    const dc = new Uint8Array(this.p.width);
    dr[(cell / this.p.width) | 0] = 1;
    dc[cell % this.p.width] = 1;
    const r = this.propagate(g, budget, dr, dc);
    return { grid: g, status: r.status };
  }

  /**
   * Full probing on `grid` (changed in place): propagate, then try unknown
   * cells both ways; a value that contradicts is ruled out, cells both trials
   * agree on are set. `maxLineUnknowns` restricts trials to cells sitting in
   * a nearly-settled line (used on the big grids, where trying every cell
   * costs more than it settles); Infinity tries every unknown cell.
   */
  probe(grid: Int8Array, budget: Budget, maxLineUnknowns: number): Status {
    const p = this.p;
    const W = p.width;
    const H = p.height;
    let r = this.propagate(grid, budget);
    if (r.status !== 'stuck') return r.status;
    const rowUnknown = new Int32Array(H);
    const colUnknown = new Int32Array(W);
    for (let moved = true; moved; ) {
      moved = false;
      for (let y = 0; y < H; y++) {
        rowUnknown[y] = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) rowUnknown[y]!++;
      }
      for (let x = 0; x < W; x++) {
        colUnknown[x] = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) colUnknown[x]!++;
      }
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        const y = (cell / W) | 0;
        const x = cell % W;
        if (rowUnknown[y]! > maxLineUnknowns && colUnknown[x]! > maxLineUnknowns) continue;
        if (budget.left <= 0) return 'stuck';
        const a = this.trial(grid, cell, FILLED, budget);
        if (a.status === 'solved') {
          grid.set(a.grid);
          return 'solved';
        }
        const b = this.trial(grid, cell, EMPTY, budget);
        if (b.status === 'solved' && a.status === 'contradiction') {
          grid.set(b.grid);
          return 'solved';
        }
        if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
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
            const r2 = this.propagate(grid, budget);
            if (r2.status !== 'stuck') return r2.status;
          }
        }
        if (changed) moved = true;
      }
    }
    return 'stuck';
  }

  /** Branch cell: first unknown cell of the line with fewest unknowns. */
  branchCell(grid: Int8Array): number {
    const p = this.p;
    const W = p.width;
    const H = p.height;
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

  /** Depth-first search with probing at every node. */
  search(budget: Budget, maxLineUnknowns: number): Int8Array | null {
    const visit = (grid: Int8Array): Int8Array | null => {
      if (budget.left <= 0) return null;
      const status = this.probe(grid, budget, maxLineUnknowns);
      if (status === 'solved') return grid;
      if (status === 'contradiction' || budget.left <= 0) return null;
      const cell = this.branchCell(grid);
      if (cell < 0) return null;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice();
        g[cell] = v;
        const found = visit(g);
        if (found) return found;
        if (budget.left <= 0) return null;
      }
      return null;
    };
    return visit(new Int8Array(this.p.width * this.p.height));
  }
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

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// One deterministic work pool for the whole set; each puzzle draws from it
// in instance order, capped by size so one hard puzzle cannot starve the rest.
// Big grids probe only near-settled lines: trying every cell there costs more
// than it settles.
const pool = new Budget(600000);
for (const id of readdirSync(I).sort()) {
  const puzzle = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  const ctx = new Ctx(puzzle);
  const cells = puzzle.width * puzzle.height;
  const cap = cells <= 900 ? 20000 : cells <= 2500 ? 150000 : 60000;
  const budget = new Budget(Math.min(cap, pool.left));
  const maxLU = cells <= 2500 ? Infinity : 12;
  const solved = ctx.search(budget, maxLU);
  pool.used += budget.used;
  const grid = solved ?? (() => {
    // Unsolved inside budget: a cheap line-solved partial grid, unknowns
    // written empty. Valid format, earns 0 for that instance either way.
    const g = new Int8Array(cells);
    ctx.propagate(g, new Budget(2000));
    return g;
  })();
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(puzzle, grid));
}
