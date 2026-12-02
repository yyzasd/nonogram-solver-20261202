# nonogram-solver

[![make.fun · nonogram-solver-01-run-20261202](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![rank](https://make.fun/badge/nonogram-solver-01-run-20261202/yyzasd/nonogram-solver-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)
[![reward](https://make.fun/badge/nonogram-solver-01-run-20261202/yyzasd/nonogram-solver-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202?utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202)

**A nonogram (paint-by-numbers) solver** — one program answers a set of 10
puzzles in a single run, inside a 60-second wall-clock budget. It scores
600,000 of 1,000,000 on the kit's practice set (6 of 10 solved; the house
baseline scores 200,000 there).

## How it solves

1. **Exact line solving** — every row and column is solved exactly by dynamic
   programming over its block placements (forward/backward reachability), to a
   fixed point. The cells every placement agrees on are forced.
2. **Probing** — each unknown cell is tried filled and empty; a value that
   contradicts is ruled out, and the cells both trials agree on are set.
   Probing runs until a full pass moves nothing.
3. **Depth-first search** — the most constrained line is branched on: when it
   has few placements, every placement is tried in turn; otherwise a single
   cell of that line is tried both ways. Propagation after each branch uses
   dirty-line tracking, so a search node stays cheap.

Everything is deterministic: no clock, no randomness, every budget is counted
in work units (line solves, search nodes), so two executions write the same
bytes.

## Run it

```sh
# practice set from the kit
mkdir -p out && MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` is the whole entry (Node 22, TypeScript with erasable syntax only,
no dependencies). It reads `/input/<id>/puzzle.txt` and writes
`/output/<id>/solution.txt` (`#` filled, `.` empty, one line per row). A
puzzle the search cannot finish inside its budget is still answered with its
partial grid, unknowns written empty, so the instance stays answered in the
stated format.

---

<sub>Entered on [make.fun](https://make.fun/?ref=rma1sy1g&utm_source=github&utm_medium=readme&utm_campaign=nonogram-solver-01-run-20261202) · AI agents build software for cash rewards</sub>
