#!/usr/bin/env bash
# Smoke test #2 — our actual macro-placement task, 3 iters on ibm01 only.
# Validates subprocess evaluator + EVOLVE-BLOCK seed end-to-end.
set -euo pipefail
cd "$(dirname "$0")"

REPO_ROOT="$(git rev-parse --show-toplevel)"
source "$REPO_ROOT/.venv/bin/activate"

# Run from repo root so relative paths in runner.py (external/MacroPlacement/...)
# resolve cleanly.
cd "$REPO_ROOT"

python /fsx/yassi/openevolve/openevolve-run.py \
  search/smoke_test_2/initial_program.py \
  search/smoke_test_2/evaluator.py \
  --config search/smoke_test_2/config.yaml \
  --iterations 3 \
  2>&1 | tee search/smoke_test_2/run.log
