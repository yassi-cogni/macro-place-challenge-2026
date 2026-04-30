# mononoke_v6 seed (DREAMPlace) vs mononoke_v4 best — per benchmark

Comparison of the v5 DREAMPlace seed (standalone, sa_polish_iters=4000 with
hybrid step+time cooling, verified 2026-04-29) against the per-benchmark
best programs in v4's MAP-Elites database after 100 iterations.

**Caveat:** v4's column is the BEST program v4 ever found *for that specific
benchmark*, not a single program scored across all 17. The v4 single-best
program (combined_score) achieved avg=1.5012 on the 4-IBM proxy set; on
the all-17 set it has not been re-evaluated.

| ibm | v4 best (per-bench) | v5 seed | Δ (v5 − v4) | leaderboard #1 (Cezar best) |
|---|---|---|---|---|
| 01 | 1.1987 | 1.2144 | +0.016 | 0.8843 |
| 02 | 1.6719 | 1.6528 | **−0.019** | — |
| 03 | 1.4224 | 1.5044 | +0.082 | — |
| 04 | 1.4366 | 1.4212 | **−0.015** | — |
| 06 | 1.7370 | 1.8184 | +0.081 | — |
| 07 | 1.5384 | 1.5161 | **−0.022** | — |
| 08 | 1.5694 | 1.5900 | +0.021 | — |
| 09 | 1.1939 | **1.1795** | **−0.014** | — |
| 10 | 1.4101 | 1.6036 | +0.193 | — |
| 11 | 1.2702 | 1.2661 | **−0.004** | — |
| 12 | 1.6665 | 1.7466 | +0.080 | — |
| 13 | 1.4420 | 1.4226 | **−0.019** | — |
| 14 | 1.6769 | 1.6237 | **−0.053** | — |
| 15 | 1.6431 | 1.6291 | **−0.014** | — |
| 16 | 1.5680 | 1.5779 | +0.010 | — |
| 17 | 1.7619 | 1.7418 | **−0.020** | — |
| 18 | 1.8053 | 1.7956 | **−0.010** | 1.5115 |
| **avg** | **1.5184** | **1.5473** | +0.029 | 1.2224 |

**v5 wins on 10/17 benchmarks** out of the gate. Losses concentrated on
ibm03 / ibm06 / ibm10 / ibm12 — these are also where the polish step has
the biggest gap (cong ~2.0–2.6). The bumped polish budget should help
most on these.

**The interesting finding:** the v4 per-benchmark elite is composed of
DIFFERENT programs across benchmarks (MAP-Elites). The v5 seed is a
SINGLE program that beats the v4 elite on 10/17 benchmarks. This is
exactly the basin-jump argument — v5's analytical step produces a
distribution of placements that's structurally different from v4's
SA-refined ones.

## What evolution should do

The v4 lineage already explored the SA basin thoroughly (38 iterations of
zero global-best progress at the end). The v5 LLM should NOT re-discover SA
— it should refine the polish step around the analytical placement:

- ibm03 / ibm06 / ibm10 / ibm12 are the priority targets (largest
  v4-vs-v5 gaps, all in the +0.08 to +0.19 range).
- ibm09 / ibm11 / ibm14 are already strong; minor polish should suffice.
- Per-benchmark `weakness_focus` artifact in the evaluator surfaces this
  to the LLM automatically.
