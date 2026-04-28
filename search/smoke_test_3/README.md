# Smoke Test #3 — Shinka plumbing on the macro-placement task

## Goal

Validate **ShinkaEvolve + our subprocess evaluator + our EVOLVE-BLOCK seed**
end-to-end on the real macro-placement task. The Shinka analogue of
[`search/smoke_test_2`](../smoke_test_2/README.md): just 3 iterations on ibm01
to shake out wiring bugs before any real run.

If anything breaks here, the bug is in our task-side adapter (the
`evaluate.py` + `runner.py` glue, the `initial.py` shape, or the local-model
URI) — NOT in Shinka itself, which is upstream-pinned (`shinka-evolve==0.0.5`,
commit `67b74ba`).

## Setup

- **Branch:** `shinka_princess_mononoke`
- **Repo commit at run time:** _filled in after the first run_
- **Shinka version:** `shinka-evolve==0.0.5` (PyPI) — see `RESEARCH.md`
- **LLM:** `Qwen/Qwen3.6-27B` at `http://ip-10-3-25-40:8000/v1` (vLLM)
  - Wired via Shinka's `local/<model>@<url>` syntax in `config.yaml`.
- **Embeddings:** _disabled_ (`embedding_model: null`) — Qwen exposes no
  `/v1/embeddings` path; we don't want a silent fall-through to the OpenAI
  default.
- **Iterations:** 3
- **Benchmark:** `ibm01` only (smallest, fastest — runs in ~1.7 s).
- **Cascade:** N/A — Shinka has no built-in cascade staging.
- **Subprocess isolation:** ON. `evaluate.py` shells out to `runner.py`, the
  same crash-isolated child process used by smoke_test_2.

## Files

| File | Purpose |
|---|---|
| `initial.py` | Seed: legalizes macros, EVOLVE-BLOCK invites LLM to add a refinement step. Defines `run_experiment()` for completeness, but Shinka never imports this file directly — `runner.py` does. Standalone proxy on ibm01: ~1.225. |
| `runner.py` | Subprocess child. Loads candidate, runs `MyPlacer.place()`, computes proxy via `macro_place.objective`, prints one JSON line. Never raises. Identical to smoke_test_2's runner. |
| `evaluate.py` | Shinka entry point. Subprocesses `runner.py`, parses JSON, writes `metrics.json` and `correct.json` for Shinka to consume. `combined_score = -proxy_cost`. |
| `config.yaml` | Loaded via `shinka_run --config-fname`. Pins the local Qwen URI, disables embeddings, enables `use_text_feedback` so the LLM sees the prior iteration's traceback. |
| `run.sh` | Authoritative invocation. |

## Why bypass `run_shinka_eval`?

`shinka.core.run_shinka_eval` imports the candidate program in-process and
calls its `experiment_fn_name`. That defeats subprocess isolation: a segfault
or runaway loop in C extensions inside the candidate would take down the
Shinka worker. We already pay for crash isolation in smoke_test_2 via
`runner.py`, and we want to keep that contract here. So `evaluate.py` writes
`metrics.json` + `correct.json` directly (the same files Shinka would have
written on its own), and skips the in-process `run_shinka_eval` helper.

## Reproduce

```bash
./run.sh
```

(Equivalently from the repo root:
`shinka_run --task-dir search/smoke_test_3 --config-fname config.yaml \
            --results_dir search/smoke_test_3/results --num_generations 3`.)

## What success looks like

- All 3 iterations produce a metric (success or failure both fine).
- At least one iteration has `correct=true` (`overlap_count == 0`) in the
  per-iter `correct.json`.
- Initial program ("gen 0" / seed) records `combined_score ≈ -1.225` (matches
  our standalone test from smoke_test_2).
- `results/` contains the Shinka run state: `programs/`, `metrics.json` per
  candidate, `job_log.{out,err}`, and at least the seed's `correct.json`.
- LLM diff parse failure rate ≤ ~30% (post-run, grep `run.log` for
  `No valid diffs` and `LLM returned None`).

## Outcome

_Filled in after the run._

| Iter | Status | Score | Δ from seed | Notes |
|---|---|---|---|---|
| seed | — | — | — | — |
| 1 | — | — | — | — |
| 2 | — | — | — | — |
| 3 | — | — | — | — |

### Issue rate (vs the 30% threshold)

| Failure mode | Count | Rate |
|---|---|---|
| `No valid diffs found` | — | — |
| `LLM returned None` | — | — |
| LLM produced invalid Python | — | — |
| LLM produced runtime error | — | — |

### Verified working (planned)

- Shinka task-dir contract → `evaluate.py` discovered, `initial.py` detected.
- `local/Qwen/...@http://...` URI resolves to the vLLM endpoint without an
  `OPENAI_API_KEY` set.
- Subprocess isolation: a candidate-side crash is contained, next iteration
  proceeds unaffected.
- `use_text_feedback=true` propagates the traceback into the next prompt.
- Per-iter wall time, runner timing, score distribution recorded.

### Action items before scaling up

_Filled in after the run._
