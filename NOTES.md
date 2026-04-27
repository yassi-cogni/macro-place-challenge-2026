# Princess Mononoke — Macro Placement Challenge Notes

Working log for branch `princess_mononoke`. Everything we've verified, decided, and ruled out.

---

## Challenge in one paragraph

Place hard macros (SRAMs/IPs) on a chip canvas to minimize
**proxy cost = 1.0·wirelength + 0.5·density + 0.5·congestion** (TILOS `PlacementCost` evaluator).
Hard constraints: zero hard-macro overlaps, in-bounds, fixed macros don't move.
**Time budget: ≤1 hour per benchmark** ([README.md:70](README.md#L70), ideal <5 min per [README.md:204](README.md#L204)).

- **Tier 1** (open, ranks everyone): average proxy over 17 IBM ICCAD04 benchmarks.
- **Tier 2** (top 7 only): OpenROAD flow on NG45 designs → WNS / TNS / Area,
  weighted geo-mean (3:2:1), must not regress below both SA + RePlAce baselines.
- **Grand Prize = win Tier 2.**

Submission is one Python file exposing `place(benchmark: Benchmark) -> Tensor[N,2]`.
See [submissions/examples/greedy_row_placer.py](submissions/examples/greedy_row_placer.py) for the contract.

---

## Known numbers (Tier 1, avg proxy over 17 IBMs; lower is better)

| Placer | Avg proxy | Notes |
|---|---|---|
| Greedy row (shelf pack) | 2.2109 | Demo only, no optimization |
| SA baseline | 2.1251 | Simulated annealing reference |
| **will_seed** (in repo) | **1.5338** | Legalize + SA polish; **our starting seed** |
| RePlAce baseline | **1.4578** | Strongest published baseline — **the bar** |
| RoRa (RipPlace) | 1.3241 | #3 public leaderboard |
| MTK (DreamPlace++) | 1.2818 | #2, verified |
| Cezar (ReFine) | 1.2224 | #1, beats RePlAce 16.2% |

Evaluator is deterministic, ~0.5–5s per benchmark. Full 17-benchmark sweep of will_seed runs in ~50s.

---

## Environment verified

- Host: `/fsx/yassi/macro-place-challenge-2026`, 192 cores, Linux x86_64.
- `uv sync` succeeded — torch 2.10, numpy 2.4, matplotlib 3.10. Python 3.14 wound up OK.
- Submodule `external/MacroPlacement` checked out at `45a721d`. 17 IBM testcases present under `external/MacroPlacement/Testcases/ICCAD04/`.
- NG45 designs (`ariane133`, `ariane136`, `nvdla`, `mempool_tile`) present under `external/MacroPlacement/Flows/NanGate45/`.
- `opencos-eda` **0.5.1** installed in `.venv` (required version).

**Command that reproduces Tier-1 baselines:**
```
cd /fsx/yassi/macro-place-challenge-2026
source .venv/bin/activate
uv run evaluate submissions/will_seed/placer.py --all
```
Our run: avg proxy **1.5338**, −5.2% vs RePlAce, 0 overlaps on all 17 — matches repo's published claim exactly.
Log: [logs/will_seed_all.log](logs/will_seed_all.log).

---

## Key files, for memory

| Purpose | File |
|---|---|
| Submission API (`Benchmark` dataclass) | [macro_place/benchmark.py](macro_place/benchmark.py) |
| Proxy cost function (the evaluator) | [macro_place/objective.py](macro_place/objective.py) |
| CLI harness `uv run evaluate ...` | [macro_place/evaluate.py](macro_place/evaluate.py) |
| Placement loader / PlacementCost wrapper | [macro_place/loader.py](macro_place/loader.py), [macro_place/_plc.py](macro_place/_plc.py) |
| Greedy demo | [submissions/examples/greedy_row_placer.py](submissions/examples/greedy_row_placer.py) |
| Our seed (legalize+SA) | [submissions/will_seed/placer.py](submissions/will_seed/placer.py) |
| Tier-2 ORFS reference (judges' path) | [scripts/evaluate_with_orfs.py](scripts/evaluate_with_orfs.py) |
| NG45 published baselines | [baselines/ng45_baselines.csv](baselines/ng45_baselines.csv) |

---

## Submission contract (minimal)

```python
from macro_place.benchmark import Benchmark
import torch

class MyPlacer:
    def place(self, benchmark: Benchmark) -> torch.Tensor:
        # benchmark has: macro_positions[N,2], macro_sizes[N,2],
        #   macro_fixed[N], canvas_width/_height, num_hard_macros, net_nodes, ...
        # return: [num_macros, 2] float32 tensor of (x, y) centers.
        # Rules: hard macros [0, num_hard) must not overlap; all inside canvas;
        #        fixed macros unchanged.
        placement = benchmark.macro_positions.clone()
        # your algorithm
        return placement
```

Proxy cost details in [macro_place/objective.py:115](macro_place/objective.py#L115); `compute_proxy_cost()` returns a dict with `proxy_cost`, `wirelength_cost`, `density_cost`, `congestion_cost`, and overlap metrics. Monkey-patch at top of that file fixes a boundary bug in `PlacementCost.__get_grid_cell_location` — don't revert.

---

## Tier-2 OpenROAD: decision and how

**Decision: use jrunner HTTP API on `ai1.edalab.internal:5008`, not SSH, not local Docker.**

What we verified:
- jrunner 1.6.2 exposes `POST /test_runner_api` (the **only** route we need; all others 404).
- Remote host has `eda` 0.5.1 and openroad `2026-03-18.master.19180340f` via `ghcr.io/cognichip/openroad-flow:latest`. Docker 29.4.0 present.
- Direct `ssh yassi@ai1.edalab.internal` → `Permission denied (publickey)`. So `eda --ssh=...` won't work without a pubkey added to the edalab host.
- jrunner test: payload with `DEPS.yml` containing `{shell: "eda pnr --tool=openroad --help"}` → `pass=True`, `return_code=0`, openroad detected. **Pipe works.**

**Gotchas discovered:**
- In `DEPS.yml` under `commands:`, the key is `shell:` not `exec:` (SUPPORTED_COMMAND_KEYS = `{tee, peakrdl, var-subst-args, work-dir-add-sources, run-after-tool, shell, ...}`).
- Payload shape reused from `/fsx/yassi/Spec2RTL/src/verify_api.py` — set `sim_tool: "shell"`, `eda: "shell"`, `compile_only: false`, target in `tb_name`.

**Tier-2 invocation template** (use when we have a Tier-1 winner worth validating):
```json
{
  "tests": [{
    "index": 0, "name": "pnr_<design>", "variant": 0,
    "dut":  [/* RTL + LEF/LIB/DEF bundle */],
    "tb":   [{"name": "DEPS.yml", "content":
              "pnr:\n  commands:\n    - {shell: \"eda pnr --tool=openroad --top <design> --threads 16\"}\n"}],
    "tb_name": "pnr"
  }],
  "sim_tool": "shell", "eda": "shell",
  "compile_only": false, "copy_all_fields": true,
  "pass_string": "", "timeout": 36000
}
```
A full ariane133 flow is 3–8 hours ([SETUP.md:288](SETUP.md#L288)); set timeout generously.

---

## OpenEvolve — what it is, how we use it

**Repo:** `/fsx/yassi/openevolve` — faithful AlphaEvolve/FunSearch clone. MAP-Elites + islands + LLM diff mutations + checkpoints. Python 3.10+, OpenAI-compatible LLM backends (works for OpenAI, Gemini, Anthropic, Qwen vLLM — point `api_base` + `api_key`).

**Core loop** (one worker): sample parent program from island → LLM emits a diff (or full rewrite) → `evaluator.py` runs → metrics dict returned → DB stores program+metrics on parent's island. Workers are persistent processes each holding a DB snapshot ([openevolve/controller.py](/fsx/yassi/openevolve/openevolve/controller.py), [openevolve/iteration.py](/fsx/yassi/openevolve/openevolve/iteration.py)).

**Task contract — what we create:**
| File | Purpose |
|---|---|
| `initial_program.py` | Seed `.py` with `# EVOLVE-BLOCK-START` / `# EVOLVE-BLOCK-END` markers around the region to mutate. Only **one** file; everything else fixed. |
| `evaluator.py` | Defines `def evaluate(program_path: str) -> dict` (or `EvaluationResult`). Must return `combined_score` for guidance; extra keys are fine. |
| `config.yaml` | LLM, iters, islands, evaluator timeout, cascade thresholds, etc. See [configs/default_config.yaml](/fsx/yassi/openevolve/configs/default_config.yaml). |

Invocation: `python /fsx/yassi/openevolve/openevolve-run.py initial_program.py evaluator.py --config config.yaml --iterations 1000 --output <dir>`. Resume via `--checkpoint <dir>/checkpoints/checkpoint_N`.

**Two critical facts we verified by reading source (affect our design):**

1. **The evaluator is NOT subprocessed by OpenEvolve itself.** [evaluator.py:349-354](/fsx/yassi/openevolve/openevolve/evaluator.py#L349-L354): `run_in_executor(None, self.evaluate_function, program_path)` wrapped in `asyncio.wait_for(...)`. Timeout fires an `asyncio.TimeoutError`, but a segfault/OOM/infinite-C-loop inside the evolved placer **takes the worker with it**. → **We must subprocess the evolved placer inside our `evaluator.py`.** Thin shape: `subprocess.run([sys.executable, '-m', 'our_runner', program_path], timeout=..., capture_output=True)`, parse JSON from stdout. Crashes contained. Bonus: easy to pin CPU time / memory via `resource.setrlimit` in the child.

2. **Only one `initial_program.py`.** OpenEvolve loads one file and `database.add(initial_program)` ([controller.py:304](/fsx/yassi/openevolve/openevolve/controller.py#L304)) — that single program gets the first slot in `current_island=0`. It then migrates/diversifies via LLM mutation, not by us pre-seeding islands with different source files. So our "three seed lineages" plan (greedy, will_seed, DREAMPlace) needs a workaround: **either** run three separate OpenEvolve processes with separate output dirs (simplest), **or** write a small script that injects extra `Program` records into the DB post-init before resuming.

**Our wiring plan:**
- `initial_program.py` = will_seed, with EVOLVE-BLOCK around the SA refinement + legalization (keep PlacementCost edge extraction fixed outside the block).
- `evaluator.py` = thin wrapper that subprocesses `python -m our_runner <path>`, which imports the evolved module, runs `place()` on a **subset of IBMs** (e.g. ibm01, ibm03, ibm07, ibm10 — cheapest 4 per our run), computes proxy, returns JSON. Eval budget: 60–120s soft / 180s hard.
- `config.yaml`: 4 islands, MAP-Elites bins on (avg proxy, avg runtime), Qwen 3.6 at weight 0.9 + Opus at weight 0.1, `max_iterations: 500`, `checkpoint_interval: 25`, `parallel_evaluations: 8`, `evaluator.timeout: 180`. Cascade evaluation ON: stage1 = ibm01 only (fast gate ~5s), stage2 = 4-benchmark subset, stage3 = full 17 (only for top-fraction).
- **Multi-seed:** launch 3 parallel OpenEvolve runs with different `initial_program.py` files (will_seed / greedy / cached-RePlAce wrapper). Take the best from each at the end.

**Known gotchas from their CLAUDE.md + commits:**
- Anthropic models: don't set both `temperature` and `top_p` (framework omits `top_p` if it detects Anthropic — still, keep `top_p` unset in YAML).
- Artifacts ≤10KB go in DB, larger on disk. Don't flood with big blobs.
- Combined score is the guidance signal — if we forget `combined_score`, OpenEvolve warns and falls back to mean of numeric metrics, which is noisy.
- Cascade stages only fire if we define `evaluate_stage1`/`_stage2`/`_stage3` in `evaluator.py`.

**Per-candidate budget math:**
- Stage 1 (ibm01 only, ~5s) × gate ratio 0.3 → avg 5s/cand.
- Stage 2 (4 IBMs, ~20s) × gate ratio 0.3 → avg 6s/cand.
- Stage 3 (17 IBMs, ~50s) × gate ratio 0.1 → avg 5s/cand.
- ≈ 16s average evaluation time per candidate, plus LLM call (~5–15s for Qwen).
- On 192 cores with `parallel_evaluations: 8` we can sustain ~200 cand/hour → 500-iter run finishes in ~3h.

---

## Rules / constraints to not forget

- **1-hour hard timeout per benchmark** on our `place()` ([README.md:87](README.md#L87)).
- Must be **open source** (Apache 2.0 / GPL). We may ship third-party placers as our submission.
- Cannot modify `macro_place/objective.py` or hardcode benchmark-specific positions.
- Hard macros: indices `[0, num_hard_macros)`. Soft macros (std-cell clusters) *may* overlap each other but not hard macros; leaving them unchanged is fine (what will_seed does).
- Fixed macros (`benchmark.macro_fixed[i]`) must never move.
- Zero overlaps among hard macros — hard constraint, disqualifies otherwise.

---

## Status / next steps

- [x] Tier A: env set up, baselines reproduce.
- [x] Tier-2 (OpenROAD) reachability confirmed via jrunner.
- [x] OpenEvolve explored — wiring plan drafted, evaluator must subprocess (see above).
- [ ] Implement `evaluator.py` (subprocess wrapper + 3-stage cascade) and `initial_program.py` (will_seed with EVOLVE-BLOCK).
- [ ] Pick LLM endpoint: Qwen 3.6 vLLM (check proxy setup from prior project) vs Anthropic API for Opus.
- [ ] Stronger seed: DREAMPlace port (Tier B, target <1.40 avg proxy).
- [ ] Launch 3 parallel OpenEvolve runs (one per seed lineage), merge finalists.
- [ ] Tier-2 validation of finalists via jrunner `eda pnr --tool=openroad`.
