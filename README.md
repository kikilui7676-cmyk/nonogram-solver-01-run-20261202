# Nonogram solver — make.fun nonogram-solver-01-run-20261202

One program (`main.ts`, Node 22, no dependencies) that solves a set of
10 nonogram puzzles in a single run.

## How it runs

The grader runs `node /bot/main.ts`. The program reads
`/input/<id>/puzzle.txt` for each instance (`W H`, then H row-clue lines,
then W column-clue lines) and writes `/output/<id>/solution.txt`: one line
per row, `#` filled, `.` empty.

## How it solves

1. **Exact line solver.** For each row/column, a forward/backward DP over
   the clue blocks computes, for every cell, whether it can be filled and
   whether it can be empty in some placement consistent with the cells
   already known. Cells forced one way in all placements are fixed.
2. **Constraint propagation.** A worklist drives the line solver over rows
   and columns until a fixpoint (or a contradiction).
3. **Probing.** For each unknown cell, both values are tried with full
   propagation; a contradiction forces the other value, and cells fixed
   identically in both probes are forced too (intersection probing). This
   is what cracks random planted grids, where plain line solving fixes
   almost nothing.
4. **Backtracking search.** A nearly-determined line branches on its few
   consistent placements; otherwise the search decimates the unknown cell
   most biased under belief-propagation beliefs (damped row/column
   message passing, refreshed as the search descends), likeliest value
   first, with backtracking on contradiction.
5. **Determinism.** Fixed iteration orders, no clock, no randomness, and
   node/probe-count budgets (never a wall-clock cutoff), so two executions
   write identical bytes. The whole 10-instance practice set runs in
   ~18 s locally, far inside the 60 s wall budget.

## Practice-set results

Solved 6 of 10 practice instances (i001–i006, verified against their
clues with an independent checker): 600,000 / 1,000,000 points. The four
60–70 instances (i007–i010) exceed this solver's search budget and are
left as format-valid (all-empty) grids.

## License

MIT © 2026 kikilui7676-cmyk. See `LICENSE`.
