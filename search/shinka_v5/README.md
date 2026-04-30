# shinka_v5 — DREAMPlace seed

## Goal

Same goal as `mononoke_v5` (different harness): break out of the SA-basin
plateau by seeding evolution with a **DREAMPlace-style analytical placer**
instead of a legalize-only baseline. `shinka_v3` plateaued near avg=1.50
across all 17 IBMs; v4 retries from a fundamentally different starting
algorithm.

## Seed source

- [search/shinka_v5/initial.py](initial.py) — same helper-rich infrastructure
  as `shinka_v3` (NetIndex, vectorized HPWL, etc.), but with the legalize-only
  Step 1 replaced by a DREAMPlace global-placement step.
- The DREAMPlace step uses the SHARED implementation in
  [macro_place/dreamplace_seed.py](../../macro_place/dreamplace_seed.py)
  (same file as `mononoke_v5`).
- Standalone validation of the seed lives in the parent worktree:
  `submissions/dreamplace_seed/placer.py`.

## DREAMPlace-style pipeline

See [mononoke_v5/README.md](../../../macro-place-challenge-2026/search/mononoke_v5/README.md)
for a full description. Identical pipeline.

## What the LLM may mutate

`EVOLVE-BLOCK` covers the polish step only — DREAMPlace global placement
is fixed. Shinka's helper library (`build_net_index`, `compute_total_hpwl`,
`incremental_hpwl_delta`, `net_centroid_for_macro`, etc.) is fully available
inside the EVOLVE-BLOCK.

## Run command

```bash
./run.sh                      # 50 generations, 1200s wall per evaluator
```

Configuration: same as `shinka_v3` (Opus 4.6 + Qwen 3.6 ensemble, 50 gens,
20-min wall cap per evaluator). Knob deltas deferred until v4 has a baseline.

## Outcome

### Seed standalone (verified 2026-04-29 in parent worktree)

| metric | value |
|---|---|
| ibm01 | 1.2144 (zero overlaps) |
| ibm09 | **1.1795** (below leaderboard #1 average) |
| **all 17 avg** | **1.5473** (vs SA 2.1251 +27.2%, vs RePlAce 1.4578 −6.1%) |
| valid / 17 | **17/17, zero overlaps** |
| total runtime | 174.86s |

The seed at ~1.55 is roughly tied with shinka_v3's evolved best (~1.50)
while occupying a fundamentally different basin. See
[mononoke_v5 README](../../../macro-place-challenge-2026/search/mononoke_v5/README.md)
for the full per-benchmark breakdown and tuning history — same numbers,
since the placer is shared.

### Evolution outcome

| metric | value |
|---|---|
| Best after 50 generations | TBD |
| Best avg_proxy (verified all 17) | TBD |

## Notes

- Shared implementation with `mononoke_v5` so improvements to the DREAMPlace
  pipeline propagate to both runs. Edit `macro_place/dreamplace_seed.py` once,
  copy to the `.shinka` worktree once.
