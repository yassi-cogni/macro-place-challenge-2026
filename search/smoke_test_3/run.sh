#!/usr/bin/env bash
# Smoke test #3 — Shinka task-contract version of smoke_test_2.
# 3 iterations, ibm01 only. Validates Shinka plumbing + our evaluator/runner
# end-to-end on the real macro-placement task.
set -euo pipefail
cd "$(dirname "$0")"

REPO_ROOT="$(git rev-parse --show-toplevel)"
source "$REPO_ROOT/.venv/bin/activate"

# Run from repo root so any relative paths in the evaluator subprocess
# (notably runner.py's external/MacroPlacement/... join) resolve cleanly.
cd "$REPO_ROOT"

# Local model endpoint; vLLM ignores the key but Shinka still wants one set.
export LOCAL_OPENAI_API_KEY="${LOCAL_OPENAI_API_KEY:-local}"

# Tell our evaluate.py where to find runner.py. Shinka copies evaluate.py into
# the per-run results dir, so we can't use __file__ to locate runner.py at
# eval time — see the comment in evaluate.py:_resolve_runner().
export SMOKE3_TASK_DIR="$REPO_ROOT/search/smoke_test_3"

shinka_run \
  --task-dir search/smoke_test_3 \
  --config-fname config.yaml \
  --results_dir search/smoke_test_3/results \
  --num_generations 3 \
  --max-evaluation-jobs 1 \
  --max-proposal-jobs 1 \
  --max-db-workers 2 \
  2>&1 | tee search/smoke_test_3/run.log
