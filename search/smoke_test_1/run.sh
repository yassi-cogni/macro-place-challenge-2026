#!/usr/bin/env bash
# Smoke test #1 — bundled function_minimization example via OpenEvolve + Qwen.
# Goal: validate plumbing end-to-end, NOT model quality.
set -euo pipefail
cd "$(dirname "$0")"

REPO_ROOT="$(git rev-parse --show-toplevel)"
source "$REPO_ROOT/.venv/bin/activate"

python /fsx/yassi/openevolve/openevolve-run.py \
  initial_program.py \
  evaluator.py \
  --config config.yaml \
  --iterations 5 \
  2>&1 | tee run.log
