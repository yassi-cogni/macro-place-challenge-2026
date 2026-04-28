# mononoke_v1 — Production OpenEvolve Run

Branch: `princess_mononoke`. Companion: [../README.md](../README.md) for run conventions, [../../NOTES.md](../../NOTES.md) for repo-wide notes, [../../PLAN.md](../../PLAN.md) for the design rationale.

## Goal

A real OpenEvolve search on our macro-placement task, with everything we need
to do the job:

- Three-stage cascade (ibm01 → 4 IBMs → all 17) so we don't waste compute on
  bad candidates.
- Subprocess-isolated runner (`runner.py`) so an LLM-generated infinite loop
  or segfault can't take down the OpenEvolve worker.
- Artifact feedback to the LLM: when iter N crashes, iter N+1 sees the
  traceback in its prompt context.
- Cost log (`cost_log.jsonl`) recording per-stage wall time and outcome.
- Static HTML progress plot (`plot.py`) comparing us to the public leaderboard.
- Docker wrapper for host isolation (scope b: one container per run).

Target: beat will_seed (1.5338) by iter 250, beat RePlAce (1.4578) by iter 500.

## Setup

| | |
|---|---|
| Branch | `princess_mononoke` |
| Repo commit | *populated by run.sh in the log* |
| OpenEvolve commit | `80945ed` (editable from `/fsx/yassi/openevolve`) |
| LLM | `Qwen/Qwen3.6-27B` at `http://ip-10-3-25-40:8000/v1` |
| Iterations (default) | 500 |
| Checkpoint cadence | 25 iters |
| Cascade thresholds | `[-1.4, -1.3]` (combined_score = -avg_proxy) |
| Per-stage timeouts | 60s / 240s / 1800s |

## Files

| File | Purpose |
|---|---|
| `initial_program.py` | Seed: legalize-only baseline. EVOLVE-BLOCK invites refinement. |
| `runner.py` | Subprocess child. Loads candidate, runs `place()` on N benchmarks, prints JSONL summary. Resource-limited via `setrlimit`. |
| `evaluator.py` | OpenEvolve evaluator. Defines `evaluate_stage1/2/3`. Subprocesses `runner.py`. Returns `EvaluationResult(metrics, artifacts)` so failures feed back to next iteration's prompt. |
| `config.yaml` | Qwen-only, 4 islands, cascade ON, 500 iters, MAP-Elites on (combined_score, runtime). System prompt inlined. |
| `Dockerfile` | Container image: `pytorch/pytorch:2.5.1-cuda12.4-cudnn9-runtime` + numpy/scipy/openai/yaml/dacite/flask. Mounts repo + openevolve at runtime. |
| `run_in_docker.sh` | Production wrapper. Builds image if missing, runs OpenEvolve in container with 64GB/16cpu caps, repo + openevolve mounted, network up so we can reach Qwen. |
| `run.sh` | Host wrapper (no Docker). For development iteration. |
| `plot.py` | Static HTML/PNG progress plot vs leaderboard baselines. |

## Reproduce

```bash
# Smoke (3 iters on host, no Docker):
./run.sh --iterations 3

# Full run on host:
./run.sh --iterations 500

# Production (Docker, host-isolated):
./run_in_docker.sh --iterations 500

# Resume:
./run.sh --resume

# Plot (re-run anytime):
python plot.py && open openevolve_output/progress.html
```

## Decision gates

Per [../../PLAN.md](../../PLAN.md) §8:

- **Iter 100**: best should beat greedy (`avg_proxy < 2.2`). If not → prompt
  bug or cascade too strict. Stop, fix, restart.
- **Iter 250**: best should beat will_seed (`avg_proxy < 1.53`). If not →
  reseed initial program with a stronger baseline.
- **Iter 500**: best should approach/beat RePlAce (`avg_proxy < 1.46`). If
  yes → promote to `submissions/<team>/placer.py` and full 17-benchmark
  confirm. If no → post-mortem; consider DREAMPlace port for v2.

## Smoke test #3 (3 iters on host) — outcome

✅ **Stack works end-to-end.** Two issues found and fixed during the smoke.

| Iter | Stage reached | Result | Notes |
|---|---|---|---|
| seed | stage 2 | combined_score=-1.3835 | 4-IBM avg = 1.3835, 7.4s total |
| 1 (LLM) | stage 2 | timeout | passed stage 1 with proxy=1.2353 (better than seed!) but O(N²) overlap loop too slow at scale |
| 2 (LLM) | stage 1 | timeout | same pattern |
| 3 (LLM) | stage 1 | timeout | same pattern |

**LLM protocol failure rate: 0%.** All 3 calls produced valid Python diffs.

### What we found and fixed

1. **MAP-Elites crash on failed candidates** — when a candidate failed before
   producing a summary, our evaluator omitted `total_runtime_s` from metrics,
   breaking the feature_dimensions grid. **Fix:** always emit all
   feature_dimensions keys, even on failure.
2. **Cost log JSON corruption** — `Infinity` is not valid JSON. **Fix:**
   clamp to `null` in `_log_call`.
3. **Cascade timeouts were too tight** — 240s for 4 IBMs assumed near-seed
   speed (~7s). LLM-produced O(N²) Python overlap checks blow up to ~120s
   on ibm10. **Fix:** bumped to 120s / 600s / 2400s and added a vectorization
   hint to the system prompt.
4. **Artifact feedback verified working** — `artifacts_json` field in the
   per-program checkpoint JSON contains `{"stage": "stage2", "error_type":
   "timeout_after_240s", "per_benchmark_report": "ibm01: ok proxy=1.2353
   ..."}`. So the LLM's next iteration *will* see the prior timeout reason.

### Carry-over caveat (not blocking)

OpenEvolve doesn't carry forward the *successful* stage-1 score when stage 2
fails — the candidate is recorded with `combined_score=-1e6`. We lose the
signal that "your ibm01 was great." We could fix this by computing
`combined_score` from the deepest *successful* stage instead of the failed
one — but that changes ranking semantics and we want to think about it
before doing it. Logged as a deferred item.

## Action items pulled from smoke test #2

- [x] Add artifact feedback (verified working in smoke #3)
- [x] Implement cascade (stage1/2/3, tightened thresholds [-1.4, -1.3])
- [x] Subprocess isolation (runner.py with rlimits)
- [x] Cost log (verified writing valid JSONL after Infinity fix)
- [x] Static plotter
- [x] Docker wrapper
- [x] Smoke test the full mononoke_v1 stack (3 iters)
- [ ] First production run (500 iters) — pending decision to launch
- [ ] (Deferred) Carry-forward of last-successful-stage score on cascade timeout
