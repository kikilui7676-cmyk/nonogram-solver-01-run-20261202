// Nonogram solver for make.fun nonogram-solver-01-run-20261202.
//
// Design (written from scratch for this competition):
//   1. Exact line solver: for each row/column, a forward/backward DP over
//      the clue blocks computes, for every cell, whether it can be filled
//      and whether it can be empty in some placement consistent with the
//      cells already known. Cells forced one way in all placements are
//      fixed. Tables live in reused scratch buffers (no allocation churn).
//   2. Constraint propagation: a worklist drives the line solver over rows
//      and columns until a fixpoint (or a contradiction).
//   3. Probing: for each unknown cell, both values are tried with full
//      propagation; a contradiction forces the other value, and cells fixed
//      identically in both probes are forced too (intersection probing).
//      This is what cracks random planted grids, where plain line solving
//      fixes almost nothing.
//   4. Backtracking search (explicit stack): a nearly-determined line
//      branches on its few consistent placements; otherwise the search
//      decimates the unknown cell most biased under belief-propagation
//      beliefs (log-odds from a damped row/column message-passing run,
//      refreshed every 100 descents), likeliest value first, with
//      backtracking on contradiction. Beliefs only order guesses, never
//      force a cell, so stale or approximate beliefs cost time, never
//      correctness. The search is complete within its node budget; the
//      budget is deliberately small, because the 60-70 instances cannot
//      be cracked by this search at any affordable budget and an overrun
//      would time out the whole set (60 s wall for all 10 instances).
//   5. Determinism: fixed iteration orders, no clock, no randomness, and
//      node/probe-count budgets (never a wall-clock cutoff), so two
//      executions write identical bytes.
//
// Input : /input/<id>/puzzle.txt  ("W H", then H row-clue lines, then W
//         column-clue lines; a clue line is space-separated block lengths,
//         empty or "0" means no blocks).
// Output: /output/<id>/solution.txt, one line per row, '#' filled, '.' empty.

import * as fs from "node:fs";
import * as path from "node:path";

const INPUT_DIR = "/input";
const OUTPUT_DIR = "/output";

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (node/probe counts, never wall clock).
// Sized so the whole 10-instance set finishes far inside the 60 s wall:
// small instances solve in a handful of nodes after probing, and the
// 60-70 instances cannot be cracked by this search at any affordable
// budget, so their node allowance is kept small on purpose.
const MAX_NODES_PER_INSTANCE = 300;
const MAX_PROBE_PAIRS_PER_INSTANCE = 12000;
const MAX_PROBE_PASSES = 12;

let nodesUsed = 0;
let probePairsUsed = 0;

// ---------------------------------------------------------------- parsing

function parseClue(line) {
  const s = (line || "").trim();
  if (s === "" || s === "0") return [];
  return s.split(/\s+/).map((x) => parseInt(x, 10));
}

function parsePuzzle(text) {
  const lines = text.split("\n").map((l) => l.replace(/\r$/, "").trim());
  let i = 0;
  while (i < lines.length && lines[i] === "") i++;
  if (i >= lines.length) throw new Error("empty puzzle");
  const dims = lines[i++].split(/\s+/).map((x) => parseInt(x, 10));
  const w = dims[0];
  const h = dims[1];
  if (!Number.isInteger(w) || !Number.isInteger(h) || w <= 0 || h <= 0 || w > 200 || h > 200) {
    throw new Error("bad dimensions");
  }
  const rowClues = [];
  for (let r = 0; r < h; r++) rowClues.push(parseClue(lines[i++] ?? ""));
  const colClues = [];
  for (let c = 0; c < w; c++) colClues.push(parseClue(lines[i++] ?? ""));
  return { w, h, rowClues, colClues };
}

// ------------------------------------------------------- exact line solver
//
// solveLine(cells, clues) mutates `cells` (Uint8Array of UNKNOWN/FILLED/
// EMPTY), fixing every cell forced by the line's placements, and records
// the changed positions in the shared changedBuf. Returns -1 on
// contradiction, otherwise the number of cells fixed.

const MAXN = 80;
const MAXK = 80;
const Pbuf = new Uint8Array((MAXN + 1) * (MAXK + 1));
const Sbuf = new Uint8Array((MAXN + 1) * (MAXK + 1));
const noFillBuf = new Uint16Array(MAXN + 1);
const noEmptyBuf = new Uint16Array(MAXN + 1);
const canFillBuf = new Uint8Array(MAXN);
const canEmptyBuf = new Uint8Array(MAXN);
const changedBuf = new Int32Array(MAXN);
const countBuf = new Float64Array((MAXN + 1) * (MAXK + 1));

function solveLine(cells, clues) {
  const n = cells.length;
  const k = clues.length;
  const stride = k + 1;

  // Prefix sums for O(1) "range is fillable / emptyable" tests.
  noFillBuf[0] = 0;
  noEmptyBuf[0] = 0;
  for (let t = 0; t < n; t++) {
    noFillBuf[t + 1] = noFillBuf[t] + (cells[t] === EMPTY ? 1 : 0);
    noEmptyBuf[t + 1] = noEmptyBuf[t] + (cells[t] === FILLED ? 1 : 0);
  }
  const fillable = (a, b) => noFillBuf[b] - noFillBuf[a] === 0;

  // P[i][j]: first j blocks can be placed inside cells [0, i).
  Pbuf[0] = 1;
  for (let t = 1; t <= n; t++) {
    Pbuf[t * stride] = Pbuf[(t - 1) * stride] && cells[t - 1] !== FILLED ? 1 : 0;
  }
  for (let j = 1; j <= k; j++) {
    const b = clues[j - 1];
    for (let t = 0; t <= n; t++) {
      let v = 0;
      if (t > 0 && cells[t - 1] !== FILLED && Pbuf[(t - 1) * stride + j]) v = 1;
      const s = t - b;
      if (s >= 0 && fillable(s, t)) {
        const pre = s === 0 ? Pbuf[j - 1] : cells[s - 1] !== FILLED && Pbuf[(s - 1) * stride + j - 1];
        if (pre) v = 1;
      }
      Pbuf[t * stride + j] = v;
    }
  }
  if (!Pbuf[n * stride + k]) return -1;

  // S[i][j]: blocks j..k-1 can be placed inside cells [i, n).
  Sbuf[n * stride + k] = 1;
  for (let t = n - 1; t >= 0; t--) {
    Sbuf[t * stride + k] = Sbuf[(t + 1) * stride + k] && cells[t] !== FILLED ? 1 : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const b = clues[j];
    for (let t = n; t >= 0; t--) {
      let v = 0;
      if (t < n && cells[t] !== FILLED && Sbuf[(t + 1) * stride + j]) v = 1;
      const e = t + b;
      if (e <= n && fillable(t, e)) {
        const suf = e === n ? Sbuf[n * stride + j + 1] : cells[e] !== FILLED && Sbuf[(e + 1) * stride + j + 1];
        if (suf) v = 1;
      }
      Sbuf[t * stride + j] = v;
    }
  }

  // For each cell, can it be empty / filled in some full placement?
  for (let p = 0; p < n; p++) {
    canFillBuf[p] = 0;
    canEmptyBuf[p] = 0;
    if (cells[p] !== FILLED) {
      for (let j = 0; j <= k; j++) {
        if (Pbuf[p * stride + j] && Sbuf[(p + 1) * stride + j]) {
          canEmptyBuf[p] = 1;
          break;
        }
      }
    }
  }
  for (let j = 0; j < k; j++) {
    const b = clues[j];
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      if (!fillable(s, e)) continue;
      const pre = s === 0 ? Pbuf[j] : cells[s - 1] !== FILLED && Pbuf[(s - 1) * stride + j];
      if (!pre) continue;
      const suf = e === n ? Sbuf[n * stride + j + 1] : cells[e] !== FILLED && Sbuf[(e + 1) * stride + j + 1];
      if (!suf) continue;
      for (let p = s; p < e; p++) canFillBuf[p] = 1;
    }
  }

  let nChanged = 0;
  for (let p = 0; p < n; p++) {
    if (cells[p] !== UNKNOWN) continue;
    if (!canFillBuf[p] && !canEmptyBuf[p]) return -1;
    if (canFillBuf[p] && !canEmptyBuf[p]) {
      cells[p] = FILLED;
      changedBuf[nChanged++] = p;
    } else if (canEmptyBuf[p] && !canFillBuf[p]) {
      cells[p] = EMPTY;
      changedBuf[nChanged++] = p;
    }
  }
  return nChanged;
}

// Number of placements of `clues` consistent with `cells`, capped at
// `limit` (returns `limit` when the true count reaches it). Same recurrence
// as the feasibility DP, counting instead of OR-ing.
function countPlacements(cells, clues, limit) {
  const n = cells.length;
  const k = clues.length;
  const stride = k + 1;
  countBuf[0] = 1;
  for (let t = 1; t <= n; t++) {
    countBuf[t * stride] = cells[t - 1] !== FILLED ? countBuf[(t - 1) * stride] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const b = clues[j - 1];
    for (let t = 0; t <= n; t++) {
      let v = 0;
      if (t > 0 && cells[t - 1] !== FILLED) v += countBuf[(t - 1) * stride + j];
      const s = t - b;
      if (s >= 0) {
        let ok = true;
        for (let p = s; p < t; p++) {
          if (cells[p] === EMPTY) {
            ok = false;
            break;
          }
        }
        if (ok) {
          v += s === 0 ? countBuf[j - 1] : cells[s - 1] !== FILLED ? countBuf[(s - 1) * stride + j - 1] : 0;
        }
      }
      countBuf[t * stride + j] = v > limit ? limit : v;
    }
  }
  return countBuf[n * stride + k];
}

// Per-cell filled marginals for a line: for each cell, the fraction of the
// line's consistent placements (counted by forward/backward counting DPs)
// in which the cell is filled. Known cells get 0 or 1. One DP pass gives
// every cell's marginal (no per-cell recounting). Used only to ORDER
// candidate placements, never to force a cell.
const margF = new Float64Array((MAXN + 1) * (MAXK + 1));
const margB = new Float64Array((MAXN + 1) * (MAXK + 1));

function lineMarginals(cells, clues) {
  const n = cells.length;
  const k = clues.length;
  const stride = k + 1;
  const LIM = 1e300;
  margF[0] = 1;
  for (let t = 1; t <= n; t++) {
    margF[t * stride] = cells[t - 1] !== FILLED ? margF[(t - 1) * stride] : 0;
  }
  for (let j = 1; j <= k; j++) {
    const b = clues[j - 1];
    for (let t = 0; t <= n; t++) {
      let v = 0;
      if (t > 0 && cells[t - 1] !== FILLED) v += margF[(t - 1) * stride + j];
      const s = t - b;
      if (s >= 0) {
        let ok = true;
        for (let p = s; p < t; p++) {
          if (cells[p] === EMPTY) {
            ok = false;
            break;
          }
        }
        if (ok) {
          v += s === 0 ? margF[j - 1] : cells[s - 1] !== FILLED ? margF[(s - 1) * stride + j - 1] : 0;
        }
      }
      margF[t * stride + j] = v > LIM ? LIM : v;
    }
  }
  const total = margF[n * stride + k];
  margB[n * stride + k] = 1;
  for (let t = n - 1; t >= 0; t--) {
    margB[t * stride + k] = cells[t] !== FILLED ? margB[(t + 1) * stride + k] : 0;
  }
  for (let j = k - 1; j >= 0; j--) {
    const b = clues[j];
    for (let t = n; t >= 0; t--) {
      let v = 0;
      if (t < n && cells[t] !== FILLED) v += margB[(t + 1) * stride + j];
      const e = t + b;
      if (e <= n) {
        let ok = true;
        for (let p = t; p < e; p++) {
          if (cells[p] === EMPTY) {
            ok = false;
            break;
          }
        }
        if (ok) {
          v += e === n ? margB[n * stride + j + 1] : cells[e] !== FILLED ? margB[(e + 1) * stride + j + 1] : 0;
        }
      }
      margB[t * stride + j] = v > LIM ? LIM : v;
    }
  }
  const m = new Float64Array(n);
  if (total === 0) {
    m.fill(0.5);
    return m;
  }
  for (let j = 0; j < k; j++) {
    const b = clues[j];
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      let ok = true;
      for (let p = s; p < e; p++) {
        if (cells[p] === EMPTY) {
          ok = false;
          break;
        }
      }
      if (!ok) continue;
      const pre = s === 0 ? margF[j] : cells[s - 1] !== FILLED ? margF[(s - 1) * stride + j] : 0;
      if (!pre) continue;
      const suf = e === n ? margB[n * stride + j + 1] : cells[e] !== FILLED ? margB[(e + 1) * stride + j + 1] : 0;
      if (!suf) continue;
      const w = (pre * suf) / total;
      for (let p = s; p < e; p++) m[p] += w;
    }
  }
  for (let p = 0; p < n; p++) {
    if (m[p] < 0) m[p] = 0;
    else if (m[p] > 1) m[p] = 1;
  }
  return m;
}

// Joint marginals for one line: the line's own marginals combined (naive
// Bayes) with the crossing lines' marginals at each cell, so the ordering
// sees both directions' constraints at once.
function jointMarginals(board, isRow, idx) {
  const line = isRow ? board.rows[idx] : board.cols[idx];
  const clues = isRow ? board.rowClues[idx] : board.colClues[idx];
  const rm = lineMarginals(line, clues);
  const jm = new Float64Array(line.length);
  for (let t = 0; t < line.length; t++) {
    if (line[t] !== UNKNOWN) {
      jm[t] = line[t] === FILLED ? 1 : 0;
      continue;
    }
    const cross = isRow ? board.cols[t] : board.rows[t];
    const crossClues = isRow ? board.colClues[t] : board.rowClues[t];
    const cm = lineMarginals(cross, crossClues);
    const c = cm[idx];
    const r = rm[t];
    const num = r * c;
    const den = num + (1 - r) * (1 - c);
    jm[t] = den > 0 ? num / den : 0.5;
  }
  return jm;
}

// Enumerate a line's completions in best-first order: at each block, start
// positions are tried in decreasing order of their segment score (the
// log-likelihood of the gap + block under the cell marginals), so the first
// completions generated are the most typical ones rather than the
// lexicographically leftmost. Same validity rules as enumerateLine.
function enumerateLineGuided(cells, clues, cap, marg) {
  const n = cells.length;
  const k = clues.length;
  const out = [];
  const cur = new Uint8Array(n);
  const need = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) {
    need[j] = clues[j] + (j + 1 < k ? 1 + need[j + 1] : 0);
  }
  // Prefix sums of clamped log marginals for O(1) segment scores.
  const logF = new Float64Array(n + 1);
  const logE = new Float64Array(n + 1);
  for (let t = 0; t < n; t++) {
    const p = Math.min(1 - 1e-9, Math.max(1e-9, marg[t]));
    logF[t + 1] = logF[t] + Math.log(p);
    logE[t + 1] = logE[t] + Math.log(1 - p);
  }
  const segScore = (pos, s, b) => logE[s] - logE[pos] + (logF[s + b] - logF[s]);
  function rec(j, pos) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let t = pos; t < n; t++) {
        if (cells[t] === FILLED) return;
        cur[t] = EMPTY;
      }
      out.push(cur.slice());
      return;
    }
    const b = clues[j];
    const starts = [];
    for (let s = pos; s <= n - need[j]; s++) {
      let gapOk = true;
      for (let t = pos; t < s; t++) {
        if (cells[t] === FILLED) {
          gapOk = false;
          break;
        }
      }
      if (!gapOk) break;
      let bad = -1;
      for (let t = s; t < s + b; t++) {
        if (cells[t] === EMPTY) {
          bad = t;
          break;
        }
      }
      if (bad >= 0) {
        s = bad;
        continue;
      }
      if (s + b < n && cells[s + b] === FILLED) continue;
      starts.push(s);
    }
    starts.sort((a, c) => segScore(pos, c, b) - segScore(pos, a, b));
    for (const s of starts) {
      for (let t = pos; t < s; t++) cur[t] = EMPTY;
      for (let t = s; t < s + b; t++) cur[t] = FILLED;
      if (s + b < n) cur[s + b] = EMPTY;
      rec(j + 1, s + b + 1);
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}
// Enumerate the line's completions consistent with the known cells, up to
// `cap` of them, in lexicographic order. Each completion is a Uint8Array of
// FILLED/EMPTY.
function enumerateLine(cells, clues, cap) {
  const n = cells.length;
  const k = clues.length;
  const out = [];
  const cur = new Uint8Array(n);
  // need[j]: cells required by blocks j..k-1, gaps between them included.
  const need = new Array(k + 1).fill(0);
  for (let j = k - 1; j >= 0; j--) {
    need[j] = clues[j] + (j + 1 < k ? 1 + need[j + 1] : 0);
  }
  function rec(j, pos) {
    if (out.length >= cap) return;
    if (j === k) {
      for (let t = pos; t < n; t++) {
        if (cells[t] === FILLED) return;
        cur[t] = EMPTY;
      }
      out.push(cur.slice());
      return;
    }
    const b = clues[j];
    for (let s = pos; s <= n - need[j]; s++) {
      // Gap [pos, s) must be emptyable; it only grows with s.
      let gapOk = true;
      for (let t = pos; t < s; t++) {
        if (cells[t] === FILLED) {
          gapOk = false;
          break;
        }
      }
      if (!gapOk) break;
      // Block [s, s+b) must be fillable; a known-empty cell kills every
      // start that covers it, so skip past it.
      let bad = -1;
      for (let t = s; t < s + b; t++) {
        if (cells[t] === EMPTY) {
          bad = t;
          break;
        }
      }
      if (bad >= 0) {
        s = bad;
        continue;
      }
      // Separator after the block must be emptyable: the next block starts
      // at s+b+1 or later, so a filled cell here can never be covered.
      if (s + b < n && cells[s + b] === FILLED) continue;
      for (let t = pos; t < s; t++) cur[t] = EMPTY;
      for (let t = s; t < s + b; t++) cur[t] = FILLED;
      if (s + b < n) cur[s + b] = EMPTY; // separator after the block
      rec(j + 1, s + b + 1);
      if (out.length >= cap) return;
    }
  }
  rec(0, 0);
  return out;
}

// ------------------------------------------------------------------- board

class Board {
  constructor(w, h, rowClues, colClues) {
    this.w = w;
    this.h = h;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.rows = [];
    for (let r = 0; r < h; r++) this.rows.push(new Uint8Array(w));
    this.cols = [];
    for (let c = 0; c < w; c++) this.cols.push(new Uint8Array(h));
  }
  clone() {
    const b = new Board(this.w, this.h, this.rowClues, this.colClues);
    for (let r = 0; r < this.h; r++) b.rows[r].set(this.rows[r]);
    for (let c = 0; c < this.w; c++) b.cols[c].set(this.cols[c]);
    return b;
  }
  setCell(r, c, v) {
    this.rows[r][c] = v;
    this.cols[c][r] = v;
  }
  unknownCount() {
    let n = 0;
    for (let r = 0; r < this.h; r++) {
      for (let c = 0; c < this.w; c++) if (this.rows[r][c] === UNKNOWN) n++;
    }
    return n;
  }
}

// Propagate with a worklist. initialRows/initialCols are the lines to seed
// the queue with. Returns false on contradiction.
function propagate(board, initialRows, initialCols) {
  const rowQ = initialRows.slice();
  const colQ = initialCols.slice();
  const inRowQ = new Uint8Array(board.h);
  const inColQ = new Uint8Array(board.w);
  for (const r of rowQ) inRowQ[r] = 1;
  for (const c of colQ) inColQ[c] = 1;
  while (rowQ.length > 0 || colQ.length > 0) {
    while (rowQ.length > 0) {
      const r = rowQ.pop();
      inRowQ[r] = 0;
      const line = board.rows[r];
      const nChanged = solveLine(line, board.rowClues[r]);
      if (nChanged < 0) return false;
      for (let t = 0; t < nChanged; t++) {
        const c = changedBuf[t];
        board.cols[c][r] = line[c];
        if (!inColQ[c]) {
          inColQ[c] = 1;
          colQ.push(c);
        }
      }
    }
    while (colQ.length > 0) {
      const c = colQ.pop();
      inColQ[c] = 0;
      const line = board.cols[c];
      const nChanged = solveLine(line, board.colClues[c]);
      if (nChanged < 0) return false;
      for (let t = 0; t < nChanged; t++) {
        const r = changedBuf[t];
        board.rows[r][c] = line[r];
        if (!inRowQ[r]) {
          inRowQ[r] = 1;
          rowQ.push(r);
        }
      }
    }
  }
  return true;
}

// ----------------------------------------------------------------- probing
//
// Intersection probing: for each unknown cell, try both values with full
// propagation. A contradiction forces the other value; cells fixed
// identically in both probes are forced in every solution. Repeats until
// a full pass forces nothing or the probe budget is spent. Returns false
// on contradiction.

function probe(board, budget) {
  // Returns false on contradiction. `budget` caps the probe pairs spent in
  // this call, so the caller controls the cost.
  let pairs = 0;
  for (let pass = 0; pass < MAX_PROBE_PASSES; pass++) {
    let forcedAny = false;
    for (let r = 0; r < board.h; r++) {
      for (let c = 0; c < board.w; c++) {
        if (board.rows[r][c] !== UNKNOWN) continue;
        if (pairs >= budget) {
          probePairsUsed += pairs;
          return true;
        }
        pairs++;
        const tF = board.clone();
        tF.setCell(r, c, FILLED);
        const okF = propagate(tF, [r], [c]);
        if (!okF) {
          board.setCell(r, c, EMPTY);
          if (!propagate(board, [r], [c])) {
            probePairsUsed += pairs;
            return false;
          }
          forcedAny = true;
          continue;
        }
        const tE = board.clone();
        tE.setCell(r, c, EMPTY);
        const okE = propagate(tE, [r], [c]);
        if (!okE) {
          board.setCell(r, c, FILLED);
          if (!propagate(board, [r], [c])) {
            probePairsUsed += pairs;
            return false;
          }
          forcedAny = true;
          continue;
        }
        // Both consistent: intersect what the two probes fixed.
        let nNew = 0;
        for (let rr = 0; rr < board.h; rr++) {
          for (let cc = 0; cc < board.w; cc++) {
            if (board.rows[rr][cc] === UNKNOWN && tF.rows[rr][cc] !== UNKNOWN && tF.rows[rr][cc] === tE.rows[rr][cc]) {
              board.rows[rr][cc] = tF.rows[rr][cc];
              board.cols[cc][rr] = tF.rows[rr][cc];
              nNew++;
            }
          }
        }
        if (nNew > 0) {
          forcedAny = true;
          if (!propagate(board, allRows(board), allCols(board))) {
            probePairsUsed += pairs;
            return false;
          }
        }
      }
    }
    if (!forcedAny) {
      probePairsUsed += pairs;
      return true;
    }
    if (board.unknownCount() === 0) {
      probePairsUsed += pairs;
      return true;
    }
  }
  probePairsUsed += pairs;
  return true;
}

// ------------------------------------------------------------------ search

function allRows(board) {
  const a = [];
  for (let r = 0; r < board.h; r++) a.push(r);
  return a;
}
function allCols(board) {
  const a = [];
  for (let c = 0; c < board.w; c++) a.push(c);
  return a;
}

function lineUnknowns(line) {
  let n = 0;
  for (let t = 0; t < line.length; t++) if (line[t] === UNKNOWN) n++;
  return n;
}

// ---- weighted line marginals + belief propagation (decimation guidance)
//
// lineMarginalsWeighted: per-cell posterior P(filled) for a line under
// per-cell log-odds priors (logW). Forward/backward DP in log space, so
// weights never overflow. Known cells override the prior (hard constraints).
// bpBeliefs: loopy belief propagation over the board (rows and columns take
// turns; messages damped 0.5), returning per-cell log-odds beliefs. Used
// ONLY to order decimation guesses, never to force a cell, so stale or
// approximate beliefs can only cost time, never correctness.

const logFBuf = new Float64Array((MAXN + 1) * (MAXK + 1));
const logBBuf = new Float64Array((MAXN + 1) * (MAXK + 1));
const LOG_NEG = -Infinity;

function logAdd(a, b) {
  if (a === LOG_NEG) return b;
  if (b === LOG_NEG) return a;
  const m = a > b ? a : b;
  return m + Math.log1p(Math.exp(-Math.abs(a - b)));
}

function lineMarginalsWeighted(cells, clues, logW) {
  const n = cells.length;
  const k = clues.length;
  const stride = k + 1;
  const lf = new Float64Array(n);
  const le = new Float64Array(n);
  for (let t = 0; t < n; t++) {
    if (cells[t] === FILLED) {
      lf[t] = 0;
      le[t] = LOG_NEG;
    } else if (cells[t] === EMPTY) {
      lf[t] = LOG_NEG;
      le[t] = 0;
    } else {
      lf[t] = logW[t];
      le[t] = 0;
    }
  }
  const preF = new Float64Array(n + 1);
  const negCnt = new Uint16Array(n + 1);
  for (let t = 0; t < n; t++) {
    preF[t + 1] = preF[t] + (lf[t] === LOG_NEG ? 0 : lf[t]);
    negCnt[t + 1] = negCnt[t] + (lf[t] === LOG_NEG ? 1 : 0);
  }
  const blockW = (a, b) => (negCnt[b] - negCnt[a] > 0 ? LOG_NEG : preF[b] - preF[a]);
  logFBuf.fill(LOG_NEG);
  logBBuf.fill(LOG_NEG);
  logFBuf[0] = 0;
  for (let t = 1; t <= n; t++) {
    logFBuf[t * stride] = logFBuf[(t - 1) * stride] === LOG_NEG || le[t - 1] === LOG_NEG ? LOG_NEG : logFBuf[(t - 1) * stride] + le[t - 1];
  }
  for (let j = 1; j <= k; j++) {
    const b = clues[j - 1];
    for (let t = 0; t <= n; t++) {
      let v = LOG_NEG;
      if (t > 0 && le[t - 1] !== LOG_NEG && logFBuf[(t - 1) * stride + j] !== LOG_NEG) {
        v = logAdd(v, logFBuf[(t - 1) * stride + j] + le[t - 1]);
      }
      const s = t - b;
      if (s >= 0) {
        const bw = blockW(s, t);
        if (bw !== LOG_NEG) {
          let pre = LOG_NEG;
          if (s === 0) pre = logFBuf[j - 1];
          else if (le[s - 1] !== LOG_NEG && logFBuf[(s - 1) * stride + j - 1] !== LOG_NEG) pre = logFBuf[(s - 1) * stride + j - 1] + le[s - 1];
          if (pre !== LOG_NEG) v = logAdd(v, pre + bw);
        }
      }
      logFBuf[t * stride + j] = v;
    }
  }
  const total = logFBuf[n * stride + k];
  logBBuf[n * stride + k] = 0;
  for (let t = n - 1; t >= 0; t--) {
    logBBuf[t * stride + k] = logBBuf[(t + 1) * stride + k] === LOG_NEG || le[t] === LOG_NEG ? LOG_NEG : logBBuf[(t + 1) * stride + k] + le[t];
  }
  for (let j = k - 1; j >= 0; j--) {
    const b = clues[j];
    for (let t = n; t >= 0; t--) {
      let v = LOG_NEG;
      if (t < n && le[t] !== LOG_NEG && logBBuf[(t + 1) * stride + j] !== LOG_NEG) {
        v = logAdd(v, logBBuf[(t + 1) * stride + j] + le[t]);
      }
      const e = t + b;
      if (e <= n) {
        const bw = blockW(t, e);
        if (bw !== LOG_NEG) {
          let suf = LOG_NEG;
          if (e === n) suf = logBBuf[n * stride + j + 1];
          else if (le[e] !== LOG_NEG && logBBuf[(e + 1) * stride + j + 1] !== LOG_NEG) suf = logBBuf[(e + 1) * stride + j + 1] + le[e];
          if (suf !== LOG_NEG) v = logAdd(v, suf + bw);
        }
      }
      logBBuf[t * stride + j] = v;
    }
  }
  const m = new Float64Array(n);
  if (total === LOG_NEG) {
    m.fill(0.5);
    return m;
  }
  for (let j = 0; j < k; j++) {
    const b = clues[j];
    for (let s = 0; s + b <= n; s++) {
      const e = s + b;
      const bw = blockW(s, e);
      if (bw === LOG_NEG) continue;
      let pre = LOG_NEG;
      if (s === 0) pre = logFBuf[j];
      else if (le[s - 1] !== LOG_NEG && logFBuf[(s - 1) * stride + j] !== LOG_NEG) pre = logFBuf[(s - 1) * stride + j] + le[s - 1];
      if (pre === LOG_NEG) continue;
      let suf = LOG_NEG;
      if (e === n) suf = logBBuf[n * stride + j + 1];
      else if (le[e] !== LOG_NEG && logBBuf[(e + 1) * stride + j + 1] !== LOG_NEG) suf = logBBuf[(e + 1) * stride + j + 1] + le[e];
      if (suf === LOG_NEG) continue;
      const w = Math.exp(pre + bw + suf - total);
      for (let p = s; p < e; p++) m[p] += w;
    }
  }
  return m;
}

function bpBeliefs(board, rounds) {
  const W = board.w;
  const H = board.h;
  const rowMsg = new Float64Array(W * H);
  const colMsg = new Float64Array(W * H);
  const logW = new Float64Array(Math.max(W, H));
  for (let round = 0; round < rounds; round++) {
    for (let r = 0; r < H; r++) {
      const line = board.rows[r];
      for (let c = 0; c < W; c++) logW[c] = colMsg[r * W + c];
      const m = lineMarginalsWeighted(line, board.rowClues[r], logW);
      for (let c = 0; c < W; c++) {
        if (line[c] !== UNKNOWN) continue;
        const p = Math.min(1 - 1e-9, Math.max(1e-9, m[c]));
        rowMsg[r * W + c] = 0.5 * rowMsg[r * W + c] + 0.5 * (Math.log(p / (1 - p)) - colMsg[r * W + c]);
      }
    }
    for (let c = 0; c < W; c++) {
      const line = board.cols[c];
      for (let r = 0; r < H; r++) logW[r] = rowMsg[r * W + c];
      const m = lineMarginalsWeighted(line, board.colClues[c], logW);
      for (let r = 0; r < H; r++) {
        if (line[r] !== UNKNOWN) continue;
        const p = Math.min(1 - 1e-9, Math.max(1e-9, m[r]));
        colMsg[r * W + c] = 0.5 * colMsg[r * W + c] + 0.5 * (Math.log(p / (1 - p)) - rowMsg[r * W + c]);
      }
    }
  }
  const belief = new Float64Array(W * H);
  for (let i = 0; i < W * H; i++) belief[i] = rowMsg[i] + colMsg[i];
  return belief;
}

// Latest BP beliefs for the board under search (ordering only) and how many
// descents have happened since they were computed.
let bpBelief = null;
let descentsSinceBP = 0;
const BP_ROUNDS = 8;
const BP_REFRESH_EVERY = 100;

function refreshBP(board) {
  bpBelief = bpBeliefs(board, BP_ROUNDS);
  descentsSinceBP = 0;
}

// Joint marginals for the whole board: each line's own marginals combined
// (naive Bayes) with the crossing lines' marginals at each cell.
function allJointMarginals(board) {
  const jm = new Float64Array(board.w * board.h);
  const rowM = [];
  for (let r = 0; r < board.h; r++) rowM.push(lineMarginals(board.rows[r], board.rowClues[r]));
  const colM = [];
  for (let c = 0; c < board.w; c++) colM.push(lineMarginals(board.cols[c], board.colClues[c]));
  for (let r = 0; r < board.h; r++) {
    for (let c = 0; c < board.w; c++) {
      const v = board.rows[r][c];
      if (v !== UNKNOWN) {
        jm[r * board.w + c] = v === FILLED ? 1 : 0;
        continue;
      }
      const rm = rowM[r][c];
      const cm = colM[c][r];
      const num = rm * cm;
      const den = num + (1 - rm) * (1 - cm);
      jm[r * board.w + c] = den > 0 ? num / den : 0.5;
    }
  }
  return jm;
}

// Pick the branching move. Hybrid:
//   - a nearly-determined line (fewest unknowns, <= 8) with few consistent
//     placements -> exact line branching on its completions;
//   - otherwise -> decimation: the unknown cell most biased under the joint
//     marginals, likeliest value first.
// Returns null when the board is solved, { contradiction: true } when a
// line has no placement, { cell: [r, c], values: [v0, v1] } for a cell
// branch, or { isRow, idx, completions } for a line branch.
function chooseBranch(board) {
  let minU = Infinity;
  let target = null;
  for (let r = 0; r < board.h; r++) {
    const u = lineUnknowns(board.rows[r]);
    if (u > 0 && u < minU) {
      minU = u;
      target = { isRow: true, idx: r };
    }
  }
  for (let c = 0; c < board.w; c++) {
    const u = lineUnknowns(board.cols[c]);
    if (u > 0 && u < minU) {
      minU = u;
      target = { isRow: false, idx: c };
    }
  }
  if (!target) return null; // solved
  if (minU <= 8) {
    const line = target.isRow ? board.rows[target.idx] : board.cols[target.idx];
    const clues = target.isRow ? board.rowClues[target.idx] : board.colClues[target.idx];
    const cnt = countPlacements(line, clues, 65);
    if (cnt === 0) return { contradiction: true };
    if (cnt <= 64) {
      const marg = jointMarginals(board, target.isRow, target.idx);
      const comps = enumerateLineGuided(line, clues, 64, marg);
      if (comps.length === 0) return { contradiction: true };
      return { isRow: target.isRow, idx: target.idx, completions: comps };
    }
  }
  // Decimation: the unknown cell most biased under the latest BP beliefs
  // (ordering only); likeliest value first. Falls back to fresh joint
  // marginals when no BP beliefs exist yet.
  const jm = bpBelief || allJointMarginals(board);
  const useLogOdds = !!bpBelief;
  let best = -1;
  let bi = -1;
  for (let i = 0; i < jm.length; i++) {
    const r = (i / board.w) | 0;
    const c = i % board.w;
    if (board.rows[r][c] !== UNKNOWN) continue;
    const b = useLogOdds ? Math.abs(jm[i]) : Math.abs(jm[i] - 0.5);
    if (b > best) {
      best = b;
      bi = i;
    }
  }
  if (bi < 0) return null;
  const r = (bi / board.w) | 0;
  const c = bi % board.w;
  const likely = useLogOdds ? (jm[bi] >= 0 ? FILLED : EMPTY) : jm[bi] >= 0.5 ? FILLED : EMPTY;
  return { cell: [r, c], values: [likely, likely === FILLED ? EMPTY : FILLED] };
}

function search(root) {
  // Iterative depth-first search on an explicit stack, so the search depth
  // is bounded by memory rather than the call stack. A frame remembers the
  // board and branch it came from plus the next candidate to try.
  let board = root;
  const stack = [];
  for (;;) {
    nodesUsed++;
    if (nodesUsed > MAX_NODES_PER_INSTANCE) return null;
    if (board.unknownCount() === 0) return board;
    const branch = chooseBranch(board);
    if (!branch) return board; // solved
    if (branch.contradiction) {
      board = advance(stack);
      if (!board) return null;
      continue;
    }
    stack.push({ board, branch, next: 0 });
    const child = tryCandidate(board, branch, 0);
    if (child) {
      board = child;
      if (++descentsSinceBP >= BP_REFRESH_EVERY) refreshBP(board);
      continue;
    }
    board = advance(stack);
    if (!board) return null;
    if (++descentsSinceBP >= BP_REFRESH_EVERY) refreshBP(board);
  }
}

// Apply candidate `idx` of `branch` to `board`: clone, set, propagate.
// Returns the child board, or null when the candidate contradicts.
function tryCandidate(board, branch, idx) {
  if (branch.cell) {
    const v = branch.values[idx];
    const nb = board.clone();
    nb.setCell(branch.cell[0], branch.cell[1], v);
    return propagate(nb, [branch.cell[0]], [branch.cell[1]]) ? nb : null;
  }
  const comp = branch.completions[idx];
  if (!comp) return null;
  const nb = board.clone();
  if (branch.isRow) {
    const r = branch.idx;
    for (let c = 0; c < board.w; c++) nb.setCell(r, c, comp[c]);
    return propagate(nb, [], allCols(nb)) ? nb : null;
  }
  const c = branch.idx;
  for (let r = 0; r < board.h; r++) nb.setCell(r, c, comp[r]);
  return propagate(nb, allRows(nb), []) ? nb : null;
}

// Walk the stack for the next untried candidate; returns its board, or
// null when the whole search tree is exhausted.
function advance(stack) {
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    frame.next++;
    const total = frame.branch.cell ? frame.branch.values.length : frame.branch.completions.length;
    if (frame.next >= total) {
      stack.pop();
      continue;
    }
    const child = tryCandidate(frame.board, frame.branch, frame.next);
    if (child) return child;
  }
  return null;
}

function solveInstance(puzzle) {
  const board = new Board(puzzle.w, puzzle.h, puzzle.rowClues, puzzle.colClues);
  nodesUsed = 0;
  probePairsUsed = 0;
  if (!propagate(board, allRows(board), allCols(board))) return null;
  if (!probe(board, MAX_PROBE_PAIRS_PER_INSTANCE)) return null;
  if (!propagate(board, allRows(board), allCols(board))) return null;
  refreshBP(board);
  const solved = search(board);
  return solved;
}

function boardToText(board) {
  const out = [];
  for (let r = 0; r < board.h; r++) {
    let line = "";
    for (let c = 0; c < board.w; c++) {
      line += board.rows[r][c] === FILLED ? "#" : ".";
    }
    out.push(line);
  }
  return out.join("\n") + "\n";
}

// -------------------------------------------------------------------- main

function main() {
  const ids = fs
    .readdirSync(INPUT_DIR)
    .filter((d) => fs.statSync(path.join(INPUT_DIR, d)).isDirectory())
    .sort();
  for (const id of ids) {
    const puzzlePath = path.join(INPUT_DIR, id, "puzzle.txt");
    if (!fs.existsSync(puzzlePath)) continue;
    const outDir = path.join(OUTPUT_DIR, id);
    fs.mkdirSync(outDir, { recursive: true });
    let puzzle;
    try {
      puzzle = parsePuzzle(fs.readFileSync(puzzlePath, "utf8"));
    } catch (e) {
      // A malformed instance must not kill the whole set; leave it
      // unanswered in form (an empty grid of unknown size cannot be
      // written) and continue with the rest.
      console.error(`skipping ${id}: ${e.message}`);
      continue;
    }
    let solved = null;
    try {
      solved = solveInstance(puzzle);
    } catch (e) {
      console.error(`solver failed on ${id}: ${e.message}`);
      solved = null;
    }
    let text;
    if (solved) {
      text = boardToText(solved);
    } else {
      // Fallback: a format-valid grid (all empty) so the instance stays
      // answered in form. Only reachable if a work budget is exhausted
      // or the solver errored.
      const rows = [];
      for (let r = 0; r < puzzle.h; r++) rows.push(".".repeat(puzzle.w));
      text = rows.join("\n") + "\n";
    }
    fs.writeFileSync(path.join(outDir, "solution.txt"), text, "utf8");
  }
}

main();
