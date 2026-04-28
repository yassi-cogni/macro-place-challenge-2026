# RESEARCH.md — ShinkaEvolve, distilled for the macro-placement task

This document captures only the parts of [ShinkaEvolve](https://github.com/SakanaAI/ShinkaEvolve)
that we'll actually use to drive search on this branch (`shinka_princess_mononoke`).
Anything not directly relevant to wiring up `search/<run>/` runs against our
`macro_place` evaluator is intentionally omitted.

Upstream commit pinned at install time: `67b74ba` (PyPI `shinka-evolve==0.0.5`).

---

## 1. What it is, in one paragraph

Shinka is an LLM-driven evolutionary code-search loop, conceptually the same
family as OpenEvolve / AlphaEvolve. A population of programs lives in a
database; each generation samples a parent + inspirations, asks an ensemble of
LLMs to propose a patch (`diff`, `full`, or `cross`), runs the candidate
through an evaluator, and updates the archive/islands. Compared to OpenEvolve,
the things that matter for us are:

1. **Stronger task contract.** The "task directory" is the unit of work:
   `evaluate.py` + `initial.<ext>` and that's it. `shinka_run --task-dir <dir>`
   launches an async run with no Hydra config required.
2. **Async runner with bandit model selection.** `ShinkaEvolveRunner` overlaps
   proposal generation and evaluation, and `llm_dynamic_selection: ucb` shifts
   sampling probability across multiple LLMs over time.
3. **Built-in `run_shinka_eval` harness.** Standard helper inside `evaluate.py`
   that runs `experiment_fn_name` N times, validates each output, aggregates
   metrics into the dict Shinka expects (`combined_score`, `public`, `private`,
   `text_feedback`).
4. **Prompt co-evolution + meta-recommendations** (optional, off by default).

---

## 2. The task contract — `evaluate.py` + `initial.py`

Two files. Same EVOLVE-BLOCK markers as OpenEvolve, so the seed program for
smoke_test_2 is reusable almost verbatim.

### 2.1 `initial.py`

```python
# EVOLVE-BLOCK-START
def my_algorithm(...):
    ...
# EVOLVE-BLOCK-END

def run_experiment(**kwargs):
    """Entry point called once per evaluation run. Name matches
    evaluate.py's experiment_fn_name."""
    return result_tuple
```

- Mutable region between `# EVOLVE-BLOCK-START` and `# EVOLVE-BLOCK-END`. The
  LLM only edits inside this block (with `patch_types=["diff","full","cross"]`).
- `run_experiment` is the entry point Shinka invokes. Returns whatever
  structure the evaluator's `validate_fn` and `aggregate_metrics_fn` expect.

### 2.2 `evaluate.py`

```python
from shinka.core import run_shinka_eval

def main(program_path: str, results_dir: str):
    metrics, correct, err = run_shinka_eval(
        program_path=program_path,
        results_dir=results_dir,
        experiment_fn_name="run_experiment",
        num_runs=3,                # repeat per candidate
        run_workers=1,             # in-process parallelism per candidate
        get_experiment_kwargs=get_kwargs,
        validate_fn=validate_fn,   # (output) -> (ok: bool, err: str|None)
        aggregate_metrics_fn=aggregate_fn,
    )

if __name__ == "__main__":
    # argparse --program_path, --results_dir, then call main(...)
```

- Returns dict shape:
  ```python
  {
    "combined_score": float,   # ONLY signal Shinka uses for selection (higher = better)
    "public":  {...},          # visible in WebUI / prompts
    "private": {...},          # internal-only
    "extra_data": {...},       # pickled to disk
    "text_feedback": str,      # optional natural-language signal
  }
  ```
- `combined_score` is **maximized**. Our proxy_cost is minimized → return
  `-proxy_cost` (same convention as smoke_test_2).
- Failures become `correct=False`, but Shinka still records the run; populate
  `text_feedback` with the traceback so the next iteration can learn from it
  (the equivalent of OpenEvolve's `artifacts={'error_traceback': ...}`).
- `run_workers` repeats the experiment **inside one evaluation call**; it is
  separate from `--max-evaluation-jobs`, which controls how many candidates
  evaluate concurrently across the run.

Concretely, our `evaluate.py` will call our existing `runner.py` subprocess
under the hood (preserved for crash isolation — segfaults in C extensions
must not kill the Shinka worker), parse its JSON output, and return
`combined_score = -proxy_cost`.

---

## 3. The runner — `shinka_run`

```bash
shinka_run \
  --task-dir search/<run_name> \
  --results_dir search/<run_name>/results \
  --num_generations 3 \
  --max-evaluation-jobs 1 \
  --max-proposal-jobs 1 \
  --max-db-workers 2 \
  --set evo.llm_models='["local/Qwen/Qwen3.6-27B@http://ip-10-3-25-40:8000/v1"]' \
  --set evo.embedding_model='local/Qwen/Qwen3.6-27B@http://ip-10-3-25-40:8000/v1' \
  --set evo.task_sys_msg='...' \
  --set evo.patch_types='["diff","full"]' \
  --set evo.patch_type_probs='[0.7,0.3]' \
  --set db.num_islands=2 \
  --set job.activate_script=.venv/bin/activate
```

Key rules from `shinka_run --help` that we have to honor:

| Rule | Effect |
|------|--------|
| `--task-dir` must contain `evaluate.py` and `initial.<ext>` | Hard-fail otherwise. |
| Override grammar is `--set <ns>.<field>=<value>` with strict namespaces `evo` / `db` / `job` | Unknown names fail fast. |
| List/dict overrides must be valid JSON | Quote them. |
| `--results_dir` and `--num_generations` are authoritative | They overwrite anything from `--config-fname` or `--set`. |
| Precedence | `--config-fname` < `--set` < `--results_dir` / `--num_generations`. |

`shinka_launch` is the alternative Hydra-driven launcher with packaged
presets (`task=...`, `database=...`, `evolution=...`). We don't need it for
this work; `shinka_run` is the agent-friendly path.

`shinka_models` lists the LLM and embedding models bundled in the upstream
pricing CSV. Anything not in that list must be addressed via the `local/...@...`
or `openrouter/...` schemes (see §5) and is the documented exception to the
membership check.

---

## 4. Configuration knobs we'll actually touch

Only the fields that meaningfully change behavior for our task. Defaults come
from `shinka/core/config.py` (`EvolutionConfig`) and `shinka/database/dbase.py`
(`DatabaseConfig`).

### 4.1 `EvolutionConfig`

| Field | Default | What it does for us |
|---|---|---|
| `num_generations` | 50 | Set authoritatively via CLI `--num_generations`. |
| `init_program_path` | `initial.py` | Inferred from task-dir. |
| `task_sys_msg` | (generic) | Domain prompt. Same body we used in OpenEvolve smoke #2. |
| `patch_types` | `["diff","full","cross"]` | Keep `diff`-heavy for small mutations. `cross` mixes two parents — useful later, off for smoke. |
| `patch_type_probs` | `[0.6,0.3,0.1]` | Match patch_types length. |
| `max_patch_resamples` | 3 | Retries when LLM emits an unparseable patch. |
| `llm_models` | (paid models) | We override with the local Qwen URI. |
| `llm_dynamic_selection` | `ucb` | Bandit over models. With one local model, a no-op — safe to keep. |
| `embedding_model` | `text-embedding-3-small` | We override with a local endpoint OR set to `null` to disable code-similarity dedupe. |
| `code_embed_sim_threshold` | 0.99 | Near-duplicate filter. |
| `meta_rec_interval` | 10 | Periodic meta-LLM analysis of the run. **Disabled unless `meta_llm_models` is set** — that's an explicit current-runner rule, not a fallback to `llm_models`. Off for smoke. |
| `evolve_prompts` | False | Prompt co-evolution. Off for smoke; consider later. |
| `use_text_feedback` | False | Whether `text_feedback` from the evaluator gets passed back to the LLM. **Turn this ON** so Qwen sees the prior iteration's traceback. |
| `max_api_costs` | None | Hard $ cap; async runner stops new proposals at the cap. None for local-only. |

### 4.2 `DatabaseConfig`

| Field | Default | What it does for us |
|---|---|---|
| `num_islands` | 2 | Match smoke_test_2. |
| `archive_size` | 40 | Global archive. Trim for smoke if needed. |
| `parent_selection_strategy` | `weighted` | Sigmoid-weighted pick from population. |
| `exploitation_ratio` | 0.2 | Probability of picking parent from archive vs. island. |
| `migration_interval` / `migration_rate` | 10 / 0.0 | No cross-island migration by default. Smoke leaves at default. |
| `archive_criteria` | `{combined_score: 1.0}` | Add `loc: -0.3` if we want to penalize bloat (the `shinka_small.yaml` example does this). |

### 4.3 `JobConfig` (LocalJobConfig for us)

```python
LocalJobConfig(
    eval_program_path="evaluate.py",  # relative to --task-dir
    activate_script=".venv/bin/activate",  # source the worktree venv per job
)
```

`activate_script` is critical: each evaluation runs in a fresh subprocess and
needs to import our editable `macro_place` package and `torch`. Pointing it at
the worktree's `.venv/bin/activate` solves that without polluting the parent
shell.

`conda_env` is mutually exclusive with `activate_script`. We use the activate
form because that's how OpenEvolve smoke runs already work.

### 4.4 Concurrency

Three knobs at the runner level (not in `EvolutionConfig`):

- `--max-evaluation-jobs` — concurrent candidate evaluations.
- `--max-proposal-jobs` — concurrent LLM proposal calls.
- `--max-db-workers` — async DB writers.

For the Qwen vLLM endpoint we share with other workloads, **start at
`1/1/2`** for the smoke test — the endpoint isn't always free, and concurrent
proposals would mostly compete with each other. Scale up for production runs.

---

## 5. LLM and embedding wiring for our cluster

The cluster only has the local Qwen vLLM endpoint, no OpenAI/Anthropic
credentials. Shinka's three model name formats matter:

| Format | Example | Use |
|---|---|---|
| Known model | `gpt-5-mini`, `claude-sonnet-4-6` | Looked up in `pricing.csv`. Skip — we have no API keys. |
| OpenRouter | `openrouter/qwen/qwen3-coder` | Needs `OPENROUTER_API_KEY`. Skip. |
| Local OpenAI-compat | `local/<model>@<https-or-http-url>` | What we use. |

Concrete config for our endpoint (verified live: `curl /v1/models` returns
`Qwen/Qwen3.6-27B` at `http://ip-10-3-25-40:8000/v1`):

```yaml
evo:
  llm_models:
    - "local/Qwen/Qwen3.6-27B@http://ip-10-3-25-40:8000/v1"
  embedding_model: null   # safest — Qwen isn't an embedding model
```

`LOCAL_OPENAI_API_KEY=local` is the documented default token; no env var
needed for vLLM since it ignores the key. If we later need a different per-
model token, append `?api_key_env=ENV_VAR` to the URL — Shinka strips the
query before calling.

**Caveats from the docs:**

- Local LLMs go through chat-completions style calls only.
- Structured output is not supported for `local/...` models.
- If a model has no pricing entry and the provider returns no cost metadata,
  cost is recorded as `0.0` (fine for our budget tracking — the run is free).

**Embeddings:** the same `local/...@...` syntax works for `embedding_model`,
but Qwen doesn't expose `/v1/embeddings`. Set `embedding_model=null` to
disable the near-duplicate-code filter, or stand up a TEI/BGE server later.
For smoke #3 we leave it null.

**Existing GLM 5.1 lessons that DO NOT apply here (recorded for context):** the
GLM-via-OpenCode setup needs `enable_thinking: false` and a tool→user role
proxy. Qwen 3.6 via vLLM works fine without those workarounds — our smoke #1
already confirmed `--reasoning-parser qwen3` puts the answer in `content`.

---

## 6. The evolution loop, mechanically

Each generation:

1. **Sample parent.** Island and archive sampling per `DatabaseConfig`.
2. **Sample inspirations.** `num_archive_inspirations + num_top_k_inspirations`
   programs concatenated into the prompt context.
3. **Pick patch type and LLM.** Sampled from `patch_types` and via UCB across
   `llm_models`.
4. **Generate patch.** LLM emits diff/full/cross. Parsed and applied; on
   parse failure, retry up to `max_patch_resamples`.
5. **Embed-dedupe (optional).** If `embedding_model` is set, drop near-
   duplicates above `code_embed_sim_threshold`.
6. **Evaluate.** `JobConfig` runs `evaluate.py --program_path <patched> 
   --results_dir <subdir>`. We chain to our `runner.py` subprocess for crash
   isolation.
7. **Persist.** Programs DB + archive + islands updated.
8. **Optional meta-recommendation.** Every `meta_rec_interval` generations,
   if `meta_llm_models` is set.
9. **Optional prompt evolution.** Only if `evolve_prompts=True` and
   `prompt_evolution_interval` is set.

---

## 7. What changes vs. our existing OpenEvolve smoke tests

The macro-placement task code is reusable. The framework wrapper changes:

| Concern | OpenEvolve (smoke #1, #2) | Shinka (smoke #3, planned) |
|---|---|---|
| Entry point | `python /fsx/yassi/openevolve/openevolve-run.py initial.py evaluator.py --config config.yaml` | `shinka_run --task-dir <dir> --results_dir <dir> --num_generations N` |
| Evaluator function | `evaluate(program_path) -> dict` | `main(program_path, results_dir)` calling `run_shinka_eval(...)` |
| Score key | `combined_score` (already correct) | Same — `combined_score` (maximized). |
| Crash isolation | `subprocess.run(runner.py, ...)` | Same pattern. We can keep `runner.py` 1:1, just call it from inside `run_shinka_eval`'s aggregate path. |
| Diagnostic feedback | `artifacts={'error_traceback': ...}` | `text_feedback` field + `use_text_feedback=True`. |
| Cascade thresholds | Built-in (`cascade_thresholds`) | Not directly available; we'd implement it inside `aggregate_metrics_fn` if needed. |
| Checkpoints | `openevolve_output/checkpoints/checkpoint_N` | `results_dir/programs/...` (DB-driven). Resumable by re-passing the same `results_dir`. |
| Best program export | `openevolve_output/best/best_program.py` | Stored inside `results_dir`; `shinka-inspect` skill can extract top-K. |

Nothing about the underlying `macro_place` package, `runner.py`, or the seed
`initial_program.py` body needs to change. Only the OpenEvolve↔Shinka adapter
layer is new.

---

## 8. Useful commands during development

```bash
# Activate the worktree venv (shinka-evolve installed here, not in main worktree)
source /fsx/yassi/macro-place-challenge-2026.shinka/.venv/bin/activate

# Inspect what models Shinka knows about (pricing CSV)
shinka_models
shinka_models --verbose

# Sanity-check that local model URI resolves
curl -s http://ip-10-3-25-40:8000/v1/models | jq

# Resume a run (just point at the same --results_dir; total generations = original + extra)
shinka_run --task-dir search/<run> --results_dir search/<run>/results --num_generations 10
```

Source-of-truth references inside the cloned repo:

- `/fsx/yassi/ShinkaEvolve/docs/getting_started.md`
- `/fsx/yassi/ShinkaEvolve/docs/cli_usage.md`
- `/fsx/yassi/ShinkaEvolve/docs/configuration.md`
- `/fsx/yassi/ShinkaEvolve/docs/support_local_models.md`
- `/fsx/yassi/ShinkaEvolve/examples/circle_packing/{initial.py,evaluate.py,run_evo.py,shinka_small.yaml}`
- `/fsx/yassi/ShinkaEvolve/skills/shinka-run/SKILL.md`
