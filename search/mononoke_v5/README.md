# mononoke_v5

OpenEvolve search run with two structural fixes to the v4 setup.

## What v4 looked like

```
LLM mutates code  →  evaluate_stage1 (ibm01 only)         →  pass? continue : kill
                  →  evaluate_stage2 (4 IBMs)              →  pass? continue : kill
                  →  evaluate_stage3 (all 17 IBMs)         →  full fitness
```

Three problems we found by reading the cost log + diagnosing checkpoint
outputs (see notes below):

1. **Most candidates' fitness was decided on partial benchmarks.** Of 251
   evaluator calls, 101 stopped at stage 1 (ibm01-only fitness in
   MAP-Elites), 92 at stage 2 (4-IBM fitness), only 58 reached stage 3.
   But MAP-Elites used those partial fitnesses interchangeably with full
   17-bench fitnesses. So the search selected for ibm01 specialists.
2. **Visualization across checkpoints was identical.** Running
   `best_program.py` from checkpoint 10, 30, 70 on ibm01 produced
   byte-identical placements. On ibm10, the three programs differed by
   `||0.144||` total displacement out of a 77 µm canvas. The "evolution"
   wasn't actually evolving placements.
3. **The placer barely moves macros.** Diagnostic
   ([`diagnose_evolve_block.py`](../mononoke_v4/diagnose_evolve_block.py))
   showed only 8 / 246 macros moved on ibm01 and 32 / 786 on ibm10
   regardless of which checkpoint's program was used. The seed's
   `overlaps_vectorized` rule with `gap=0.05` rejects ~96% of proposed
   moves on densely-legalized canvases, so the inner optimizer is
   effectively no-op.

## v5 fixes

### Change 1 — drop the cascade

Every candidate is evaluated on **all 17 IBM benchmarks** every iteration.
`combined_score = -avg_proxy_over_all_17` always.

- `config.yaml`: `cascade_evaluation: false`, `cascade_thresholds`
  removed, `parallel_evaluations: 4 → 2` (each candidate now runs the
  full ~17-bench sweep instead of the fast stage-1 filter).
- `evaluator.py`: `evaluate_stage1`, `evaluate_stage2`, `evaluate_stage3`,
  `evaluate` all delegate to a single `_evaluate_all_17` helper. The
  stage-named functions are kept as aliases so re-enabling cascade by
  accident still produces a valid fitness rather than a partial one.
- `STAGE1_BENCHMARKS = STAGE2_BENCHMARKS = STAGE3_BENCHMARKS = ALL_17_BENCHMARKS`.
- `STAGE1_TIMEOUT_S = STAGE2_TIMEOUT_S = STAGE3_TIMEOUT_S = EVAL_TIMEOUT_S = 2400s`.

**Tradeoff:** per-candidate wall time goes up from ~5–60s (cascade-killed
in stage 1 or 2) to up to 2400s (every candidate runs the full sweep).
Throughput drops, but every fitness number now means the same thing.

### Change 3 — stronger artifact feedback to the LLM

Three new / strengthened artifacts attached to every evaluation result:

- **`per_benchmark_trajectory`** — running-best `proxy_cost` for each of
  the 17 benchmarks across the entire run, persisted to
  `per_benchmark_trajectory.json`. Each benchmark's history is shown as
  `1.62 → 1.55 → 1.51` so the LLM can see which benchmarks have improved
  and which have stagnated. Stagnant benchmarks are explicitly called
  out.
- **`movement_diagnostic`** — for each benchmark, how many hard macros
  the placer actually moved relative to the initial legalized layout
  (e.g. `ibm01: moved 8/246 macros (3.2%)  <-- STUCK`). Catches the
  overlap-rejection wall failure mode v4 was hitting silently. Computed
  in `runner.py` as a cheap numpy diff before/after `place()`.
- **`weakness_focus`** — was top-2 weakest only; now also reports top-2
  strongest benchmarks ("you beat the elite on these — don't break them").

The system prompt in `config.yaml` is rewritten to:
- Frame the LLM's job as designing an *optimization algorithm*, not a
  one-shot heuristic. Track best-so-far, return that.
- State explicit operating constraints (truth oracle is too slow to call
  inside `place()`; design a cheap surrogate; budget 30–180s per
  benchmark; etc.).
- Call out the overlap-rejection wall and suggest swap-moves /
  temporary-overlap-then-legalize as remedies.
- Document the new artifacts.

## Files in this run

| file | source | changes vs v4 |
|------|--------|---------------|
| `config.yaml`         | copied from v4 | cascade off, prompt rewrite, paths re-rooted to `mononoke_v5/`, parallel=2 |
| `evaluator.py`        | copied from v4 | cascade collapsed, trajectory + movement diagnostic added, weakness_focus extended |
| `runner.py`           | copied from v4 | emits `n_moved_macros`, `frac_moved_macros`, `n_hard_macros` per benchmark |
| `initial_program.py`  | copied from v4 unchanged | placer seed (v1's iter-98 winner) |
| `Dockerfile`          | copied from v4 unchanged | |
| `run.sh`              | copied from v4 | path renames |
| `run_in_docker.sh`    | copied from v4 | path renames |
| `plot.py`, `plot_watch.sh` | copied from v4 unchanged | |

## What v5 does NOT change

- Seed program is identical to v4. The seed's overlap-rejection wall is
  still there. The expectation is that v5's stronger feedback signal +
  honest fitness will push the LLM toward fixing the move-set on its
  own. If that doesn't happen, the next change (v6 territory) is to
  modify the seed itself — add swap-moves or relax overlap rejection.
- LLM models, diversity dials (islands, migration, archive size),
  population size, prompt examples — all unchanged. v5 isolates the
  evaluation-side fix from any model/diversity tuning.

## How to run

```bash
./search/mononoke_v5/run.sh                  # 100 iters
./search/mononoke_v5/run.sh --iterations 5   # smoke test
./search/mononoke_v5/run.sh --resume         # resume latest checkpoint
```

## How to verify the fix landed

After a run, the cost log should show every entry with `stage = "all17"`
or `"stage3"` and `n_valid = 17`:

```bash
python3 -c "
import json
from collections import Counter
stages = Counter()
n_valid = Counter()
with open('search/mononoke_v5/cost_log.jsonl') as f:
    for line in f:
        r = json.loads(line)
        stages[r.get('stage')] += 1
        n_valid[r.get('n_valid')] += 1
print('stages:', dict(stages))
print('n_valid distribution:', dict(n_valid))
"
```

In v4 this produced `{stage1: 101, stage2: 92, stage3: 58}`. In v5 it
should produce a single bucket with `n_valid: 17` for every successful
candidate.
