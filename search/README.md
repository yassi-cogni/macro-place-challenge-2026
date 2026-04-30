# `search/` — evolutionary runs

One subdirectory per run. Same conventions apply whether the run uses
OpenEvolve, ShinkaEvolve, or anything else we add later.

## Layout

```
search/<run_name>/
├── README.md              # what this run is for, key results (committed)
├── run.sh                 # the exact command we used (committed, executable)
├── config.yaml            # config used (committed)
├── initial_program.py     # seed program (committed)
├── evaluator.py           # evaluator (committed)
├── runner.py              # subprocess child, if any (committed)
├── system_prompt.md       # domain context (committed)
├── run.log                # full stdout/stderr from run.sh (gitignored)
├── cost_log.jsonl         # per-LLM-call accounting (gitignored)
└── openevolve_output/     # checkpoints, internal logs (gitignored)
    └── best/best_program.py
```

After every run:
1. `cp openevolve_output/best/best_program.py ../../submissions/<run_name>_v<n>/placer.py`
2. Validate: `uv run evaluate submissions/<run_name>_v<n>/placer.py --all`
3. Update `<run_name>/README.md` outcome section with the verified avg proxy.

## Three rules

1. **Every run gets its own `<run_name>/`.** No mixing.
2. **`run.sh` is the authoritative command.** If `./run.sh` doesn't reproduce
   the run from a fresh checkout, the run isn't reproducible. Pin the
   `--checkpoint` flag if resuming.
3. **`README.md` documents intent + outcome.** Write intent before the run,
   update outcome after. Required fields:
   - **Goal** (one sentence)
   - **Branch + commit** at run time (`git rev-parse HEAD`)
   - **OpenEvolve commit** (`git -C /fsx/yassi/openevolve rev-parse HEAD`)
   - **Model(s) used** + endpoint
   - **Iterations / wall-clock**
   - **Best avg_proxy achieved** + verified separately on all 17 IBMs
   - **Notable issues** (rate of `No valid diffs`, OOMs, timeouts)

## Naming

- `smoke_test_1`, `smoke_test_2` — initial plumbing checks.
- `mononoke_v1`, `mononoke_v2`, … — production runs on `princess_mononoke`.
- `shinka_v1`, … — runs on `shinka_princess_mononoke` once we wire up Shinka.

## Seed lineage (track when changing the basin, not just tweaking knobs)

| run | seed algorithm | standalone score |
|---|---|---|
| `mononoke_v1` | legalize-only | ~1.5062 |
| `mononoke_v2`–`v4` | v1 iter-98 winner: legalize + net-centroid descent + SA | ~1.5011 |
| `mononoke_v5` | **DREAMPlace-style analytical (smoothed-WA HPWL + density + Nesterov + Tetris)** | TBD |
| `shinka_v1`–`v3` | legalize-only (LLM evolves SA refinement) | ~1.225 ibm01 / ~1.50 avg |
| `shinka_v4` | **DREAMPlace-style analytical (shared with `mononoke_v5`)** | TBD |

When you change the SEED, bump to a new major version. When you change
search knobs (exploration_ratio, num_islands, temperature, prompt) but
keep the same seed, that's a knob iteration — note it in the run README,
not a new directory.
