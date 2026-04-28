# shinka_v3 — Production Shinka run, with thinking traces persisted

## Goal

Identical config to `shinka_v2` plus two upstream patches that make the
extended-thinking traces actually visible:

  1. **Persist `response.thought` into `metadata.json`** at
     `shinka/core/async_runner.py:3014` — Shinka was capturing the
     Anthropic thinking blocks into `QueryResult.thought` but never
     writing them anywhere on disk. We now also drop a `thought.txt`
     next to each attempt's `metadata.json` so it's grep-friendly.
  2. **Fix `local_openai.py` reasoning capture** — vLLM (with
     `--reasoning-parser qwen3`) returns Qwen's chain-of-thought
     under the `reasoning` key, not `reasoning_content`. Shinka was
     silently dropping it. Patched the provider to read either name.

  Both patches live in /fsx/yassi/ShinkaEvolve/ (the cloned repo,
  installed editable into this venv via `uv pip install -e`).

Carried over from v1/v2:

  - Vectorized HPWL/density helpers (~50× faster than naive Python).
  - Pre-imported `time`/`math`/`random` at module scope.
  - Anti-plateau + lower-proxy-is-better prompt sections.
  - Anthropic extended thinking ON (`reasoning_efforts: ["high"]`,
    8192 thinking-token budget). Qwen thinking on at vLLM server.
  - 3 islands + dynamic islands + cross-island migration.
  - Prompt evolution + meta-recommendations every 10 gens.
  - `job.time: "00:20:00"` (was 12:00) so our 600s evaluator timeout
    fires first and writes a clean `metrics.json`.

No cascade — every candidate evaluated on the full 17-IBM suite per call;
bad candidates eat their 600s budget and we move on.

## Verifying thought traces

```
find search/shinka_v3/results -name metadata.json -path "*gen_1*" | head | \
  xargs -I {} python -c "import json; m=json.load(open('{}')); print(m.get('llm_model'), len(m.get('thought',''))); print(m.get('thought','')[:300])"
```

You should see ~thousands of characters of thought text for Opus calls
and ~hundreds-to-thousands for Qwen calls.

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
