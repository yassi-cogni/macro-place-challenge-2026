# PLAN — OpenEvolve for Macro Placement

Branch: `princess_mononoke`. All work happens here.
Companion: [NOTES.md](NOTES.md) — verified findings and earlier decisions.

---

## 0. Decisions locked in before we code

| Question | Decision | Why |
|---|---|---|
| One OpenEvolve run, or many? | **One.** `num_islands=4` gives lineage diversity inside a single DB. | Easier to oversee. Multi-process is a later escalation. |
| Branch? | **`princess_mononoke` only.** | Already checked out. Never work from `main`. |
| Where does openevolve live? | **External, read-only at `/fsx/yassi/openevolve/`.** Not vendored into our repo. | Upstream still shipping fixes; we want `git pull` clean. |
| Install method? | **`uv pip install -e /fsx/yassi/openevolve` into this project's `.venv`.** | Editable install; `openevolve-run.py` lands on PATH; only one venv to juggle. |
| Does OpenEvolve need websearch? | **No.** | AlphaEvolve loop is LLM → diff → evaluator → score. No retrieval tool. Context goes into the system prompt and the initial program. |
| Do we give domain context? | **Yes, heavily.** See §4. | LLM mutators improve a lot when primed with the *language* of macro placement (HPWL, electrostatic density, legalization, SA). |
| Primary LLM? | **Qwen 3.6 via vLLM (weight 0.85).** | Free on our cluster, strong on code, long context. |
| Secondary LLM? | **Claude Opus 4.7 via Anthropic (weight 0.15).** | Structural rewrites on plateaued MAP-Elites cells. ~$5/run. |
| Run budget? | **500 iterations, checkpoint every 25, eval timeout 180s → ~3h wall-clock.** | Budget math in NOTES.md. |

---

## 1. Qwen 3.6 — endpoint and its quirks

**Before restart (what we probed):** `http://ip-10-3-105-142:30001/v1`, `Qwen/Qwen3.6-27B`, SLURM job 913, native context 262K. vLLM `vllm/vllm-openai:latest`.

**What we confirmed by probing the live server:**
1. **Thinking was default-on.** Response came back with `"content": null`, `"reasoning": "Here's a thinking process: ..."`. That field is non-standard; the `openai` SDK reads only `.message.content` and sees `None`. Blocker for OpenEvolve unless we either disable thinking per-request or strip+fold the `reasoning` field at a proxy.
2. **Tool calling was NOT enabled.** `tool_choice: "auto"` → 400: `"auto" tool choice requires --enable-auto-tool-choice and --tool-call-parser to be set`.

**Current state:** server is being restarted by the user with tool calling enabled and no max-token cap. Verify once it's back:

```bash
curl -sS http://ip-10-3-105-142:30001/v1/models
curl -sS -X POST http://ip-10-3-105-142:30001/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model":"Qwen/Qwen3.6-27B","messages":[{"role":"user","content":"What is 2+2? Reply with just the number."}],"max_tokens":50}'
# Then a tool-call probe with tool_choice: "auto".
```

**Per Qwen 3.6 HF card**, the recommended vLLM launch for tool calling is:
```
vllm serve Qwen/Qwen3.6-27B \
  --reasoning-parser qwen3 \
  --enable-auto-tool-choice \
  --tool-call-parser qwen3_coder
```
(`qwen3_coder` is the exact parser name per the card.)

### Do we actually use tool calls in the OpenEvolve mutator?

**No.** OpenEvolve's mutation loop reads `.message.content` as a diff or full rewrite — plain text. It does not issue tool calls. Enabling tool-calling on vLLM doesn't hurt us, but it isn't a *requirement* for the mutator role.

**Where tool calls matter:** if we later add a separate **oversight/analyst agent** (read-only: queries the MAP-Elites DB mid-run, flags anomalies, pings me if a stage regresses), that agent would use tool calls. Worth having the vLLM configured for it even if we don't write the oversight agent today.

### Thinking mode — do we keep it on?

The server restart removes the max-token cap, so **we can leave thinking on**. Still two considerations:
- The `reasoning` field is non-standard. OpenEvolve's `openai` SDK will ignore it and look at `content`. As long as the final answer (the diff) lands in `content`, we're fine. With `--reasoning-parser qwen3`, vLLM is supposed to separate reasoning from content; we verify with the post-restart probe.
- Keeping thinking on roughly doubles generation time and cost. On our cluster, cost = 0. Time is the real tradeoff. With 500 iterations and parallel eval, a 2× LLM latency hit is acceptable.

**Default stance:** leave thinking on. Re-evaluate if we see it producing content-empty responses.

---

## 2. Install plan (uv, mononoke branch)

```bash
cd /fsx/yassi/macro-place-challenge-2026
git branch --show-current          # → princess_mononoke
source .venv/bin/activate

# Editable install of openevolve into OUR venv
uv pip install -e /fsx/yassi/openevolve

# Sanity
python -c "import openevolve; print(openevolve.__file__)"
which openevolve-run.py
```

Add to `.gitignore`: `search/mononoke/output/` (checkpoints are large). Never commit the openevolve source into our repo.

---

## 3. Model routing — LiteLLM in front of both

OpenEvolve's config has a single `api_base`. To mix Qwen (vLLM) + Opus (Anthropic) we front both with **LiteLLM** on `localhost:4000`, routing by model name.

`search/mononoke/litellm.yaml` (shape, ~20 lines):
```yaml
model_list:
  - model_name: "Qwen/Qwen3.6-27B"
    litellm_params:
      model: "openai/Qwen/Qwen3.6-27B"
      api_base: "http://ip-10-3-105-142:30001/v1"
      api_key: "EMPTY"
  - model_name: "claude-opus-4-7"
    litellm_params:
      model: "anthropic/claude-opus-4-7"
      api_key: "os.environ/ANTHROPIC_API_KEY"
general_settings:
  master_key: "EMPTY"
```
Run: `litellm --config search/mononoke/litellm.yaml --port 4000`.

**Fallback if LiteLLM misbehaves:** one-model-at-a-time runs. Qwen-only first, then take the top 5 survivors and manually mutate each through Opus at the end.

**Sampling defaults per HF card:**
- Qwen (thinking on): `temperature=1.0, top_p=0.95, top_k=20`.
- Qwen (thinking off, if we disable): `temperature=0.7, top_p=0.8, top_k=20, presence_penalty=1.5`.
- Opus: only set `temperature` (Anthropic rejects `temperature`+`top_p` together).

OpenEvolve exposes `temperature` directly. `top_p`/`top_k`/`presence_penalty` we set in LiteLLM per-model defaults.

---

## 4. Domain context → `search/mononoke/system_prompt.md`

Prepended verbatim to every mutator call via OpenEvolve's `prompt.system_message`. Draft (commit this and iterate as we see LLM mistakes):

> You are a chip placement expert improving a Python macro placer. The benchmark is ISPD-2023-style.
>
> **Problem.** Given a netlist of hard macros (SRAMs/IPs) and soft macros (standard-cell clusters), place hard macros on a fixed canvas with zero overlaps to minimize
>
> ```
> proxy_cost = 1.0·wirelength + 0.5·density + 0.5·congestion
> ```
>
> computed by TILOS `PlacementCost`. Wirelength is normalized HPWL. Density is the top-10% densest grid cells. Congestion is the top-5% most congested routing tracks (H and V separate, with smoothing).
>
> **Constraints.**
> - Hard macros `[0, num_hard_macros)` must not overlap each other.
> - All macros inside the canvas `[0, canvas_width] × [0, canvas_height]` (positions are centers).
> - `benchmark.macro_fixed[i] == True` → that macro must not move.
> - Soft macros may overlap each other. Leaving them at initial positions is acceptable.
>
> **Known strong approaches** (pick and adapt, do not copy verbatim):
> - **Analytical / electrostatic** (DREAMPlace, ePlace, RePlAce): smooth weighted-average HPWL + Poisson-field density penalty, Nesterov/ADAM gradient descent, λ annealed over iterations; legalize by Tetris/abacus packing.
> - **Simulated annealing** with SHIFT / SWAP / MOVE-toward-neighbor moves and overlap rejection.
> - **B\*-tree / sequence-pair** representations (inherently overlap-free).
> - **Rip-up & reinsert** (ReFine): remove worst-k macros by wirelength contribution, re-solve, relegalize.
>
> **What to evolve.** Only code inside `# EVOLVE-BLOCK-START` … `# EVOLVE-BLOCK-END`. Do NOT change imports, function signatures, or helpers outside the block.
>
> **Scoring returned.** `combined_score` = `-avg_proxy_cost` (higher is better). Extras: `avg_proxy`, `runtime_s`, `overlaps` (must be 0), per-benchmark breakdowns. Invalid placements score `-1e6`.
>
> **Hard rules.**
> 1. No benchmark-specific code. No hardcoded coordinates for any `ibmNN`.
> 2. Keep per-candidate runtime < 180s on the evaluation subset.
> 3. No network calls. No filesystem writes outside `/tmp`.
> 4. Fixed macros never move; hard macros never overlap.
> 5. Use `benchmark.num_hard_macros` to slice the tensor.

Target length ~500 words. We do **not** paste full PlacementCost source, benchmark sizes, or baseline tables — OpenEvolve's `num_top_programs` + `num_diverse_programs` already inject prior programs with their metrics as quantitative context.

---

## 5. Cascade evaluation (speed)

`evaluator.cascade_evaluation: true`. Thresholds on `combined_score` (`-avg_proxy`):

| Stage | Benchmarks | Timeout | Kill if | Typical wall |
|---|---|---|---|---|
| 1 | `ibm01` only | 10 s | proxy > 2.0 | ~2 s |
| 2 | `ibm01, ibm03, ibm07, ibm10` | 60 s | avg proxy > 1.6 | ~20 s |
| 3 | all 17 | 300 s | — | ~50 s |

Expected: ~70% cut at stage 1, ~60% of survivors cut at stage 2. Stage 3 runs on ~12% of candidates. Avg ≈ 15 s per candidate. Hooks: `evaluate_stage1 / _stage2 / _stage3` in `evaluator.py`.

Retune thresholds after the 3-iter smoke run shows actual distribution.

---

## 6. Files we create (all under `search/mononoke/`)

| File | Role |
|---|---|
| `initial_program.py` | will_seed placer with EVOLVE-BLOCK around the SA refinement method. PlacementCost edge extraction stays outside the block so the LLM can't break netlist loading. |
| `runner.py` | Executed in a **subprocess** by `evaluator.py`. Imports the evolved module, calls `place()` on the stage's benchmark set, computes proxy via `macro_place.objective.compute_proxy_cost`, prints one JSON line, exits. Never propagates exceptions — always emits JSON. |
| `evaluator.py` | Defines `evaluate`, `evaluate_stage1/2/3`. Each shells out to `runner.py` with `subprocess.run(..., timeout=T, capture_output=True)`. Parses JSON. Returns `{'combined_score': -avg_proxy, 'avg_proxy': ..., 'runtime_s': ..., 'overlaps': ...}`. Subprocess isolates crashes from the OpenEvolve worker — **critical**, because OpenEvolve's timeout only bounds time, not memory or segfaults ([evaluator.py:349-354](/fsx/yassi/openevolve/openevolve/evaluator.py#L349-L354)). |
| `litellm.yaml` | Router config for Qwen + Opus. |
| `system_prompt.md` | §4. |
| `config.yaml` | §7. |
| `output/` | OpenEvolve checkpoints + logs. Gitignored. |

---

## 7. `config.yaml` skeleton

Field names to be verified against `/fsx/yassi/openevolve/openevolve/config.py` before first run.

```yaml
max_iterations: 500
checkpoint_interval: 25
diff_based_evolution: true
max_code_length: 30000

llm:
  api_base: "http://localhost:4000/v1"      # LiteLLM router
  api_key: "EMPTY"
  primary_model: "Qwen/Qwen3.6-27B"
  primary_model_weight: 0.85
  secondary_model: "claude-opus-4-7"
  secondary_model_weight: 0.15
  temperature: 0.7
  max_tokens: 8000
  timeout: 180
  retries: 3

prompt:
  system_message_file: "search/mononoke/system_prompt.md"   # or inline the contents
  num_top_programs: 3
  num_diverse_programs: 2

database:
  population_size: 100
  archive_size: 30
  num_islands: 4
  feature_dimensions: ["avg_proxy", "runtime_s"]
  feature_bins: 10
  migration_interval: 50
  migration_rate: 0.1
  elite_selection_ratio: 0.15
  exploration_ratio: 0.20
  exploitation_ratio: 0.65

evaluator:
  timeout: 180
  parallel_evaluations: 8
  cascade_evaluation: true
  cascade_thresholds: [-2.0, -1.6]

log_level: "INFO"
log_dir: "search/mononoke/output/logs"
```

---

## 8. How we oversee the run

Discipline: **don't watch every iteration.** Check in every ~25 iters (~30 min).

**Live (cheap, for first hour):**
- `tail -f search/mononoke/output/logs/openevolve.log`
- `grep combined_score .../openevolve.log | tail -20`

**At each checkpoint (every 25 iters):**
- `python /fsx/yassi/openevolve/scripts/visualizer.py --path search/mononoke/output/checkpoints/checkpoint_N/` — renders evolution tree.
- Audit top 3 programs' source: are edits structural or cosmetic?
- Check island activity: are all 4 still producing novel programs, or has one collapsed to a clone?
- Error rate in log: if >30% invalid (overlaps), prompt has a bug.

**Decision gates:**
- **Iter 100:** best should beat greedy (`avg_proxy < 2.2`). If not → prompt bug or cascade too strict. Stop, fix, restart.
- **Iter 250:** best should beat will_seed (`< 1.53`). If not → reseed with a stronger initial program.
- **Iter 500:** best should approach / beat RePlAce (`< 1.46`). If yes → promote to `submissions/mononoke_v1/` and full 17-benchmark confirm. If no → post-mortem, consider DREAMPlace port.

**Resume:** `openevolve-run.py ... --checkpoint <path> --iterations <remaining>`. Use this whenever the vLLM job (SLURM 913) gets requeued or we stop overnight.

---

## 9. What OpenEvolve does NOT do

Explicit so we don't wait for it:

- **No websearch / RAG.** Context = system prompt + DB-resident prior programs.
- **No tool calling loop in the mutator.** One LLM call per iteration; emits a diff or full rewrite as plain text.
- **No automatic multi-machine eval.** Everything runs in our subprocess pool.
- **No Tier-2 OpenROAD.** Separate pipeline (NOTES.md §Tier-2). Runs only on final ~3 candidates.
- **No auto prompt-tuning.** We hand-edit `system_prompt.md` between runs.
- **No guaranteed island diversity.** Islands can collapse; we watch for it in checkpoints.

---

## 10. Task order

- [ ] Confirm Qwen 3.6 endpoint is back up after restart; probe with basic + tool-call requests.
- [ ] `uv pip install -e /fsx/yassi/openevolve` into this project's `.venv`.
- [ ] Stand up LiteLLM router with Qwen + Opus; smoke-test each route.
- [ ] Write `runner.py` (subprocess child).
- [ ] Write `evaluator.py` with 3 cascade stages.
- [ ] Write `initial_program.py` (will_seed + EVOLVE-BLOCK).
- [ ] Write `system_prompt.md`.
- [ ] Write `config.yaml`; validate every field against `openevolve/config.py`.
- [ ] Smoke run: `openevolve-run.py ... --iterations 3`. Confirm one full cycle and checkpoint shape.
- [ ] Full run: 500 iters, monitor per §8.
- [ ] Promote best candidate → `submissions/mononoke_v1/placer.py` → full 17-benchmark confirm.
- [ ] (If Tier-1 winner) Tier-2 validation via jrunner (NOTES.md).

---

## 11. Open questions we revisit as we go

- **LiteLLM vs a thin hand-written proxy** (GLM-template style). LiteLLM first; if `chat_template_kwargs` passthrough or Anthropic routing is flaky, replace with a small proxy.
- **Oversight agent** with tool calls (read-only DB queries, alerting). We have the vLLM capability post-restart; writing the agent itself is a decision we make *after* the first successful run.
- **DREAMPlace port as an alternate seed** if 500 iters don't beat RePlAce. Plan B.
- **Cascade thresholds `[-2.0, -1.6]`** are guesses until the smoke run gives us the actual distribution.
