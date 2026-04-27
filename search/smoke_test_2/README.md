# Smoke Test #2 — our actual macro-placement task

## Goal

Validate **OpenEvolve + our subprocess evaluator + our EVOLVE-BLOCK seed**
end-to-end on the real macro-placement task. Just 3 iterations on ibm01 to
shake out wiring bugs before any real search.

If anything breaks here, the bug is in our task code (evaluator, runner,
seed, prompt) — NOT in OpenEvolve itself, which we already validated in
[smoke_test_1](../smoke_test_1/README.md).

## Setup

- **Branch:** `princess_mononoke`
- **Repo commit at run time:** `14afab9`
- **OpenEvolve commit:** `80945ed`
- **LLM:** `Qwen/Qwen3.6-27B` at `http://ip-10-3-25-40:8000/v1` (vLLM)
- **Iterations:** 3
- **Benchmark:** `ibm01` only (smallest, fastest — runs in ~1.7s)
- **Cascade:** OFF
- **Subprocess isolation:** ON (our `runner.py` runs candidates in a child
  process with memory + CPU rlimits, so segfaults can't kill the worker)

## Files

| File | Purpose |
|---|---|
| `initial_program.py` | Seed: legalizes macros, EVOLVE-BLOCK invites LLM to add a refinement step. Standalone proxy=1.225 on ibm01 (verified). |
| `runner.py` | Subprocess child. Loads candidate, runs `place()`, computes proxy via `macro_place.objective`, prints one JSON line. Never raises. |
| `evaluator.py` | OpenEvolve evaluator. Subprocesses runner, parses JSON, returns `combined_score = -proxy_cost`. Failure → -1e6. |
| `config.yaml` | Qwen-only, 2 islands, no cascade, 90s evaluator timeout. |
| `system_prompt.md` | (inlined into config.yaml — short for smoke test) |

## Reproduce

```bash
./run.sh
```

## What success looks like

- All 3 iterations produce a metric (success or failure both fine).
- At least one iteration has `valid=1.0` (no overlaps).
- Initial program saved with `combined_score ≈ -1.225` (matches our standalone test).
- Checkpoint written at `openevolve_output/checkpoints/checkpoint_3/`.
- LLM diff parse failure rate ≤ ~30% (we'll grep for `No valid diffs found`
  and `LLM returned None` after the run).

## Outcome

✅ **Passed.** Plumbing works AND the LLM made a real improvement on iter 1.

| Iter | Status | Score | Δ from seed | Notes |
|---|---|---|---|---|
| seed | valid | -1.2253 | — | legalize-only baseline (proxy=1.225 on ibm01) |
| 1 | valid | **-1.2099** | **+0.0153 (-1.3% proxy)** | New best. LLM added net-centroid greedy refinement. |
| 2 | valid | -1.2103 | +0.0150 | Similar centroid-toward refinement, slightly different. |
| 3 | invalid | -1e6 | — | `IndexError: index 1285 out of bounds for axis 0 with size 1140` — LLM iterated `benchmark.net_nodes` but indexed into `all_pos` (size n_hard) without filtering correctly. |

### What the LLM produced (best, iter 1)

It implemented **wirelength-driven greedy refinement**:
1. Compute net centroids (mean of connected pin positions per net).
2. For each movable macro, take a step toward its incident-net centroid.
3. Try multiple step sizes (1.0×, 0.7×, 0.4×, 0.2×, 0.1×) and pick best.
4. Decay step size linearly over iterations.

This is genuine domain-aware code — not a constant tweak. The mutation is
structurally similar to a force-directed placement step, which is exactly
what the system prompt suggested as a good idea.

### Issue rate (vs the 30% threshold)

| Failure mode | Count | Rate |
|---|---|---|
| `No valid diffs found` | 0 | 0% |
| `LLM returned None` | 0 | 0% |
| LLM produced invalid Python | 0 | 0% |
| LLM produced runtime error (IndexError) | 1 | 33% |

**0% LLM-protocol failures** (Qwen returned valid diffs every time). The one
failure was a *correctness* bug in the generated code — exactly the kind of
thing the artifact feedback channel exists for. We should populate
`artifacts` in `evaluator.py` so iter N+1 sees the error message from iter N.

### Verified working

- Subprocess isolation: the iter-3 IndexError was contained, iter 4 (if any)
  would have continued unaffected.
- Real proxy_cost flowed through cleanly (matches our standalone test:
  -1.2253 expected vs -1.2253 observed).
- Both islands engaged.
- Per-iter wall time: 27–62 s (LLM thinking dominates).
- Best program saved to `openevolve_output/best/best_program.py`.

### Action items before mononoke_v1

1. **Add artifact feedback** to `evaluator.py`: when a candidate fails, return
   the traceback as `artifacts={'error_traceback': ...}` so the LLM sees its
   prior mistake in the next prompt.
2. **Implement cascade stages** (`evaluate_stage1/2/3`): smoke #2 saw a 31s
   runtime per candidate on ibm01 alone. For 500 iters across 4 IBMs, we
   need cascade gating or wall-time will be unbearable.
3. **Promote the iter-1 best to a versioned submission** (optional, not
   needed before scaling up — we already match will_seed on ibm01).
4. **Cascade thresholds:** smoke distribution was [-1.2253, -1.2099, -1.2103,
   -1e6]. Initial cascade threshold of `[-2.0, -1.6]` from PLAN.md is too
   loose (would let everything through stage 1). Tighten to `[-1.4, -1.3]`
   once cascade is implemented — kills programs worse than greedy on ibm01.
