# Smoke Test #1 — bundled function_minimization

## Goal

Validate that **OpenEvolve plumbing works end-to-end** with the Qwen 3.6
endpoint on our cluster. Uses OpenEvolve's bundled
`function_minimization` example (evolve a 2D function minimizer) — totally
unrelated to macro placement, but it has a tiny self-contained evaluator
and one EVOLVE-BLOCK, so it's the cleanest test of the framework itself.

If anything breaks here, the bug is in our setup (venv, endpoint, config),
NOT in our task code.

## Setup

- **Branch:** `princess_mononoke`
- **Repo commit at run time:** `14afab9` (this commit precedes the
  retroactive addition of `run.sh` and `README.md`)
- **OpenEvolve commit:** `80945ed`
- **LLM:** `Qwen/Qwen3.6-27B` at `http://ip-10-3-25-40:8000/v1` (vLLM)
- **Iterations:** 5
- **Wall-clock:** ~3:15

## Reproduce

```bash
./run.sh
```

## Outcome

✅ **Passed.** End-to-end success.

| Metric | Value |
|---|---|
| Initial program `combined_score` | 1.2148 |
| Best program `combined_score` | 1.2754 (iter 1) |
| Improvement | +0.0607 (+5.0%) |
| Iter wall time | 25–43 s (mostly LLM thinking) |
| Successful iterations | 3 / 5 |
| Failed iterations | 2 / 5 (40%) |

### What the LLM produced

At iteration 1, Qwen replaced the random-search baseline with a **simulated
annealing** algorithm — cooling schedule, Gaussian neighbor proposal,
Metropolis acceptance. Structurally novel mutation, not just a constant
tweak. Best program saved to
`openevolve_output/best/best_program.py`.

### Notable issues to monitor in real runs

- **40% LLM failure rate** on this 5-iter run:
  - 1× `No valid diffs found in response` — Qwen output didn't match the
    SEARCH/REPLACE diff format.
  - 1× `LLM returned None response` — likely a timeout or empty response.
- 40% is over the user's 30% threshold trigger, BUT this is a 5-sample run.
  We need a longer run (50+ iters) before deciding to swap to Opus. If the
  rate stays >30% on smoke test #2 with longer runs, pull Opus in.

### Verified working

- OpenAI SDK ↔ Qwen vLLM endpoint compatibility
- `--reasoning-parser qwen3` correctly puts answer in `content`
- Two-island MAP-Elites engaged (cells occupied in both islands)
- Diff-based evolution (`SEARCH/REPLACE` blocks)
- Checkpoint dir layout: `openevolve_output/checkpoints/checkpoint_5/`
- Best program export: `openevolve_output/best/best_program.py`
