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
