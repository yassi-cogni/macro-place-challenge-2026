# OpenEvolve — Mental Map

How OpenEvolve works, the five critical components, and the design rules we
must respect. Companion to [PLAN.md](PLAN.md) and [NOTES.md](NOTES.md).

---

## The loop in one sentence

> **Sample a good program → ask LLM to mutate it → run evaluator → store new
> program+metrics in the population → repeat.**

Everything else is infrastructure around that loop.

```
                ┌─────────────────────────────────────────────┐
                │                                             │
                ▼                                             │
   ┌─────────────────────┐                                    │
   │  DATABASE           │                                    │
   │  • MAP-Elites grid  │     pick parent +                  │
   │  • Islands          │ ──► inspirations ──┐               │
   │  • Best per cell    │                    ▼               │
   └─────────────────────┘            ┌──────────────┐        │
            ▲                         │  SAMPLER     │        │
            │                         │ build prompt │        │
            │ store program           └──────┬───────┘        │
            │ + metrics                      │                │
            │                                ▼                │
   ┌─────────────────────┐            ┌──────────────┐        │
   │  EVALUATOR          │            │ LLM ENSEMBLE │        │
   │  • subprocess child │            │ Qwen 0.85    │        │
   │  • cascade stages   │ ◄────────  │ Opus  0.15   │        │
   │  • returns metrics  │ run code   │ → diff/rewrite│       │
   └─────────────────────┘            └──────┬───────┘        │
                                             │                │
                                             ▼                │
                                       new program ───────────┘
```

CONTROLLER orchestrates: spawns N persistent worker processes, each loops on
the cycle above, checkpoints the DB every M iterations.

---

## The five critical components

### 1. Database — `openevolve/database.py`

The heart. Not a list of programs, but a **MAP-Elites grid with islands**.

- **MAP-Elites:** keeps the best program *per behavior cell*, not just the best
  N. Cells are defined by `feature_dimensions` (we use `avg_proxy` and
  `runtime_s`). A fast-but-decent program and a slow-but-excellent program
  both survive — they occupy different runtime cells.
- **Islands:** N independent sub-populations (we use 4). Each island evolves
  separately; periodic migration shares top individuals. Prevents one
  approach (e.g. SA variants) from dominating before others (e.g. analytical
  methods) get a chance.

**Why this matters for us:** we don't need to hand-seed three different
starting programs — the island system already maintains lineage diversity, as
long as temperature and mutation noise are non-zero.

### 2. Sampler — `openevolve/prompt/sampler.py`

When a worker is ready to generate the next candidate:

1. Pick **one parent** from the DB (usually a high-scorer or a MAP-Elites
   champion).
2. Pick a few **inspirations**: `num_top_programs: 3` top performers +
   `num_diverse_programs: 2` structurally different ones.
3. Build prompt: system message + inspirations (with their metrics) + parent +
   "propose a mutation."

**Trick:** showing inspirations *next to* the parent lets the LLM combine
ideas across lineages. This is how a Qwen mutation can fuse "Island 1's SA
schedule" with "Island 3's gradient step" without us writing crossover code.

### 3. LLM Ensemble — `openevolve/llm/ensemble.py`

Each iteration samples one model from a weighted pool. With our weights, ~85%
Qwen, ~15% Opus. Output is one of:

- **Diff** (`SEARCH/REPLACE` blocks) — small, targeted, default mode.
- **Full rewrite** of the EVOLVE block — bigger jump, lossier.

`diff_based_evolution: true` keeps us in diff mode by default. Toggleable.

### 4. Evaluator — `openevolve/evaluator.py`

Takes a program file path, returns a metrics dict. **Two facts that change
our design:**

- **NOT subprocessed by OpenEvolve itself** ([evaluator.py:349-354](/fsx/yassi/openevolve/openevolve/evaluator.py#L349-L354)): timeout
  bounds wall-time, not memory or segfaults. → **Our `evaluator.py` must
  subprocess the candidate** so crashes are contained.
- **Cascade stages**: define `evaluate_stage1/2/3` and OpenEvolve runs them
  in order, killing programs that fail thresholds. ~70% killed at stage 1
  with our settings → avg eval ~15s vs full ~50s.

**Must return `combined_score`** — the single scalar guiding evolution. We
set `combined_score = -avg_proxy` so higher = better.

### 5. Controller — `openevolve/controller.py`

Wraps it all. Spawns a `ProcessPoolExecutor` of persistent workers
([process_parallel.py](/fsx/yassi/openevolve/openevolve/process_parallel.py)). Each worker loads a snapshot of the DB, runs
`run_iteration_with_shared_db()`, commits the result back. Checkpoints save
the whole DB every N iterations → kill and resume anytime.

---

## Critical design points (the non-obvious ones that bite people)

### A. `combined_score` is the only metric that drives evolution

Everything else is diagnostic. Forget it → OpenEvolve falls back to mean of
numeric metrics, which is noisy and often anti-correlated with what we want.

> **Our rule:** evaluator MUST return `combined_score = -avg_proxy`.

### B. EVOLVE-BLOCK markers are load-bearing

The LLM only mutates code inside the markers.

- **Too little inside** → nothing to optimize.
- **Too much inside** → LLM breaks file loading or netlist parsing.

> **Our rule:** SA refine method goes inside the block. PlacementCost edge
> extraction, imports, and class scaffolding stay outside.

### C. The initial program is the ceiling for early iterations

Edit distance limits how far the LLM can leap from the seed. A greedy shelf
packer cannot become DREAMPlace in one mutation.

> **Our rule:** start from will_seed (avg proxy 1.53), not greedy (2.21). A
> stronger seed shortens the search exponentially.

### D. Cascade thresholds prune cheaply (and dangerously)

Stage-1 kill at `avg_proxy > 2.0` on ibm01 discards programs worse than
greedy. Saves us a 50s sweep for garbage.

- **Too tight** → kills promising-but-slow-to-converge programs.
- **Too loose** → wastes compute on hopeless candidates.

> **Our rule:** retune cascade thresholds after the 3-iter smoke run, once we
> see the actual score distribution.

### E. Determinism + caching

The proxy evaluator is deterministic given fixed random seeds. OpenEvolve
has no built-in program cache, but we can hash file contents in our
`evaluator.py` and skip duplicate evals. For a 500-iter run this is minor;
longer runs save real wall-time.

> **Our rule:** add a simple SHA256-based cache in `evaluator.py`. Optional
> for v1, but cheap to add.

### F. Artifacts are the side channel back to the LLM

If our evaluator hits an error (crash, overlap violation, timeout), return
`EvaluationResult(metrics={...}, artifacts={'error': msg, 'traceback': ...})`.
OpenEvolve shows artifacts in the **next** mutation prompt, so the LLM gets
to see "your previous version crashed with IndexError on line 47."

> **Our rule:** populate `artifacts` for every failure mode. Closes the
> feedback loop.

### G. No guaranteed progress

Evolution plateaus, regresses, or gets stuck in a basin. MAP-Elites + islands
+ non-zero temperature mitigate this but don't eliminate it.

> **Our rule:** decision gates at iter 100 / 250 / 500 with explicit
> stop-criteria. We don't run blindly to 500 hoping for the best.

---

## The mental model (one paragraph)

Think of OpenEvolve as a **multi-armed bandit over Python programs**, where
each arm is a program in the population, the reward is "ask the LLM to mutate
this program and see if it scores higher," MAP-Elites ensures the bandit
considers many *flavors* of arms (not just the top scorer), and islands
ensure the bandit maintains multiple independent hypotheses about what
"good" looks like. We are not asking the LLM to solve macro placement.
We are asking the LLM to **take small steps uphill** from a program we seed,
while the framework maintains diversity so we don't collapse into one local
optimum.

---

## What changes from this for our run

- One process, four islands. ✓
- Will_seed as the seed. ✓
- Two LLMs: Qwen primary, Opus secondary, weighted. ✓
  - **(Reconsider for v1: start with Qwen-only. No router needed. Add Opus
    after we see whether Qwen plateaus.)**
- Cascade evaluator: ibm01 → 4-IBM subset → all 17. ✓
- 500 iters, checkpoint every 25. ✓
- Decision gates at 100 / 250 / 500. ✓
