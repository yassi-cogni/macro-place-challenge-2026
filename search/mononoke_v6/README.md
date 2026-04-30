# mononoke_v6 — DREAMPlace seed

## Goal

Break out of the SA-basin plateau seen at `mononoke_v1`–`v4` (best ~1.50 avg
across all 17 IBMs) by seeding evolution with a **DREAMPlace-style analytical
placer** instead of an SA-refined legalization. The hypothesis is that
LLM-driven mutation in a different basin produces structurally different
candidates and avoids the local optima v4 settled into.

## Seed source

- [search/mononoke_v6/initial_program.py](initial_program.py) wraps
  [macro_place/dreamplace_seed.py](../../macro_place/dreamplace_seed.py).
- The DREAMPlace global-placement step is FIXED (outside `EVOLVE-BLOCK`); the
  LLM may only mutate the *post-DREAMPlace polish* step.
- Standalone validation of the seed: `submissions/dreamplace_seed/placer.py`.

## DREAMPlace-style pipeline

1. **Smoothed weighted-average HPWL** (γ-annealed from 4.0 → 0.5 over
   `gp_iters`).
2. **Bell-shaped density penalty** on a `grid × grid` bilinear deposition
   grid (default 64). Soft macros + ports are pre-deposited as a fixed
   "background" so the gradient repels hard macros from already-occupied
   regions.
3. **Nesterov gradient descent** with momentum 0.9 and λ-ramped density
   warmup over the first 15% of iters.
4. **Tetris-style legalization** with spiral search + brute-force grid
   fallback (largest-area first).
5. (Disabled in seed — moved to EVOLVE-BLOCK) **SA polish** on real HPWL.

## What the LLM may mutate

`EVOLVE-BLOCK` covers only the polish step. Suggested directions in the
seed comments: short SA polish, rip-up & reinsert, second-pass tighter
legalization. Structural rewrites of the global step are explicitly
discouraged — that's the whole point of the seed.

## Run command

```bash
./run.sh --iterations 100        # default
./run.sh --resume                # resume from latest checkpoint
```

`run.sh` writes to `search/mononoke_v6/openevolve_output/{checkpoints,logs,thinking}`,
[cost_log.jsonl](cost_log.jsonl), and [run.log](run.log).

Configuration: identical diversity dials to v4 (see `config.yaml` —
`exploration_ratio=0.20`, `num_islands=6`, `migration_interval=100`,
`temperature=0.9`). Knob deltas vs v4 deferred until v5 has a baseline.

## Outcome

### Seed standalone (verified 2026-04-29, final hybrid-cooling run)

| metric | value |
|---|---|
| ibm01 | 1.2144 (zero overlaps) |
| ibm09 | **1.1795** (below leaderboard #1 average!) |
| **all 17 avg** | **1.5473** (vs SA 2.1251 +27.2%, vs RePlAce 1.4578 −6.1%) |
| valid / 17 | **17/17, zero overlaps** |
| total runtime | 174.86s |

The seed at ~1.55 is roughly tied with mononoke_v4's evolved best (1.50)
while occupying a fundamentally different basin (analytical placement vs
SA refinement). Wirelength is excellent (0.05–0.08); the bottleneck is
congestion (1.3–2.6).

### Tuning history (chronological)

| variant | sa_polish_iters | cooling | avg_proxy |
|---|---|---|---|
| 4K, step-frac cool | 4_000 | step | 1.5492 (initial) |
| 200K, step-frac cool | 200_000 | step (mistuned) | 1.5994 (regression) |
| 200K, time-frac cool | 200_000 | elapsed-time | 1.6056 (still worse) |
| **4K, hybrid cool** | **4_000** | **max(step, time)** | **1.5473** ✓ shipped |

**Lesson:** the analytical placement sits near a strong local optimum on
the smoothed surrogate; extra SA time pulls it AWAY toward a different
(worse) optimum on real HPWL. Short polish > long polish, regardless of
cooling. The EVOLVE-BLOCK is the right place for polish-strategy
mutation; the seed should stay minimal.

**Cooling fix:** the original 4K-iter run used step-fraction cooling that
*coincidentally* worked. After bumping to 200K and discovering the
mistune, the schedule was rewritten to `frac = max(step_frac, time_frac)`
so it completes regardless of which limit terminates the loop. Verified
on iter=4000 boundary cases: cooling now actually finishes.

### Per-benchmark seed scores

| ibm | 01 | 02 | 03 | 04 | 06 | 07 | 08 | 09 | 10 | 11 | 12 | 13 | 14 | 15 | 16 | 17 | 18 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| proxy | 1.21 | 1.65 | 1.50 | 1.42 | 1.82 | 1.52 | 1.59 | **1.18** | 1.60 | 1.27 | 1.75 | 1.42 | 1.62 | 1.63 | 1.58 | 1.74 | 1.80 |

### Evolution outcome

| metric | value |
|---|---|
| Best after 100 iters | TBD |
| Best avg_proxy (verified all 17) | TBD |

## Notes

- The original `mononoke_v2` planning doc proposed a from-scratch DREAMPlace
  port but the attempt landed at ibm01=1.28 standalone and was abandoned in
  favor of an SA seed. This v5 reattempts that direction with two changes:
  (a) the analytical step is no longer asked to optimize proxy_cost directly
  (LLM-evolved polish closes the surrogate gap), (b) soft macros are encoded
  in the density grid so wirelength/congestion are co-optimized rather than
  fighting each other.
