# shinka_v2 — Production Shinka run, with extended thinking

## Goal

Same task as `shinka_v1` (full 17-IBM macro placement, 50 generations, 85%
Opus / 15% Qwen FixedSampler), but with several improvements layered on
based on what we learned from v1:

  1. **Vectorized helpers** (`build_net_index`, `compute_total_hpwl`,
     `incremental_hpwl_delta`, `net_centroid_for_macro`,
     `compute_density_proxy`, `compute_proxy_estimate`) — 50–100×
     faster than naive Python loops; kills the 600s timeout failure
     mode that consumed most of v1.
  2. **Pre-imported `time`/`math`/`random`** at module scope — kills the
     `name 'time' is not defined` failure mode.
  3. **Anti-plateau prompt section** with concrete unstuck patterns.
  4. **Lower-proxy-is-better** explicit objective in the prompt.
  5. **Anthropic extended thinking ON** (`reasoning_efforts: ["high"]`,
     8192 thinking-token budget per Opus draw). Qwen thinking is
     already on at the vLLM server level (`--reasoning-parser qwen3`).
  6. **3 islands + dynamic islands + cross-island migration** (was 2
     islands, no migration). `enable_dynamic_islands: true`,
     `stagnation_threshold: 8`.
  7. **Prompt evolution + meta-recommendations** every 10 gens.

No cascade — every candidate evaluated on the full 17-IBM suite per call;
bad candidates eat their 600s budget and we move on.

## Setup

| | |
|---|---|
| Branch | `shinka_princess_mononoke` |
| Repo commit | _filled in by run.log_ |
| Shinka version | `shinka-evolve==0.0.5` (PyPI) |
| Mutation LLMs | `claude-opus-4-6` (85%) + `Qwen/Qwen3.6-27B` local (15%) |
| Selection strategy | `FixedSampler` with `prior_probs: [0.85, 0.15]` |
| Generations | 50 |
| Per-evaluation wall | **600 s** strict (`SUBPROCESS_TIMEOUT_S` in `evaluate.py`) |
| Benchmarks per evaluation | All 17 IBMs (ibm01–04, 06–18) |
| Eval / proposal concurrency | 1 / 1 (Opus rate-limit + shared Qwen endpoint) |
| Embedding dedupe | OFF |
| Text-feedback channel | ON (prior failure traceback fed into next prompt) |

## Why FixedSampler instead of UCB

User asked for 85% Opus. UCB drifts based on observed reward and
`cost_aware_coef`, so we'd lose the hard mix. `FixedSampler` samples from
fixed `prior_probs` and ignores reward updates for selection (still tracks
them for reporting).

## Why no cascade

User accepted the tradeoff: full 17 benchmarks per candidate, hard 600s wall.
Mononoke_v1 (OpenEvolve) ran cascade `ibm01 → 4 IBMs → all 17` to short-
circuit bad candidates. Shinka has no built-in cascade; replicating it would
mean either (a) implementing staging inside `evaluate.py` (extra complexity)
or (b) waiting for upstream support. We chose (b)-by-omission for v1.

Worst case: 50 candidates × 600s ≈ 8.3 hours of pure evaluation wall + LLM
proposal time on top. Realistic case (most candidates finish in 2–6 min):
~3–6 hours.

## Files

| File | Purpose |
|---|---|
| `initial.py` | Seed: legalize-only baseline + `overlaps_vectorized` helpers + EVOLVE-BLOCK. Same shape as `mononoke_v1/initial_program.py`. |
| `runner.py` | Subprocess child. Loads candidate, runs `MyPlacer.place()` on all 17 benchmarks sequentially, prints one JSON line per benchmark + a final SUMMARY line. Resource-limited via `setrlimit`. Lifted from `mononoke_v1/runner.py`. |
| `evaluate.py` | Shinka entry point. Subprocesses `runner.py`, parses JSON, writes `metrics.json` + `correct.json`. `combined_score = -avg_proxy` over benchmarks the candidate completed validly (overlap=0). Partial credit (some valid) is penalized by `OVERLAP_PENALTY=100` to keep full-clean candidates ahead. Bypasses `run_shinka_eval` for crash isolation. |
| `config.yaml` | FixedSampler 85/15, `embedding_model=null`, `use_text_feedback=true`, 2 islands, archive 20. |
| `run.sh` | Sources `.env` (for `ANTHROPIC_API_KEY`), exports `SHINKA_V1_TASK_DIR`, then `shinka_run --num_generations 50`. |

## Reproduce

```bash
./run.sh
```

Equivalently:
```bash
shinka_run \
  --task-dir search/shinka_v1 \
  --config-fname config.yaml \
  --results_dir search/shinka_v1/results \
  --num_generations 50 \
  --max-evaluation-jobs 1 --max-proposal-jobs 1 --max-db-workers 2
```

## Cost — no cap

User opted out of `evo.max_api_costs`. Opus 4.6 input/output token mix on
this seed (~6 KB code + ~2 KB system message) and 16K max output is roughly
$0.05–0.20 per draw. With 85% × 50 = ~42 Opus draws, expected spend is
~$2–10. If the LLM hits `max_patch_resamples=3` on every iter that ~3x's,
so worst case ~$30. Watch `cost_log.jsonl` (Shinka writes per-call cost
metadata).

## What success looks like

- Run completes 50 generations without crashing the worker.
- At least one candidate produces a valid placement on all 17 benchmarks
  (`correct=true`, `n_valid=17`).
- Best avg_proxy < seed (~1.55). Beating will_seed (1.5338) is a meaningful
  bar; beating RePlAce (1.4578) puts us in serious-submission territory.
- Per-iter wall time mostly < 600s (the strict eval cap); LLM proposal time
  on top.

## Outcome

_Filled in after the run completes._

| Metric | Value |
|---|---|
| Iterations completed | _N/N_ |
| Wall-clock | _hh:mm_ |
| Best avg_proxy | _1.???_ |
| Best benchmark | _ibmNN at score_ |
| Worst benchmark | _ibmNN at score_ |
| Total Opus draws | _N (cost: $?)_ |
| Total Qwen draws | _N_ |
| Failure rate | _N/50 (Y%)_ |
| Timeouts (>600s) | _N_ |
| LLM diff-parse failures | _N_ |
