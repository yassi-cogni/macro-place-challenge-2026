#!/usr/bin/env bash
# shinka_v5 — production Shinka run.
# 50 generations, full 17-benchmark IBM suite per candidate, 600s wall per
# evaluation. Mutation models: Opus 4.6 (85%) + Qwen 3.6 (15%) via FixedSampler.
set -euo pipefail
cd "$(dirname "$0")"

REPO_ROOT="$(git rev-parse --show-toplevel)"
source "$REPO_ROOT/.venv/bin/activate"

# Load Anthropic / etc credentials from the gitignored .env. Shinka requires
# ANTHROPIC_API_KEY to call claude-opus-4-6.
set -a
source "$REPO_ROOT/.env"
set +a

# vLLM ignores its key but Shinka's local-model client still wants one.
export LOCAL_OPENAI_API_KEY="${LOCAL_OPENAI_API_KEY:-local}"

# Tell evaluate.py where to find runner.py. Shinka copies evaluate.py into the
# per-run results dir, so __file__ would resolve to the wrong place.
export SHINKA_V5_TASK_DIR="$REPO_ROOT/search/shinka_v5"

cd "$REPO_ROOT"

shinka_run \
  --task-dir search/shinka_v5 \
  --config-fname config.yaml \
  --results_dir search/shinka_v5/results \
  --num_generations 50 \
  --max-evaluation-jobs 1 \
  --max-proposal-jobs 1 \
  --max-db-workers 2 \
  2>&1 | tee search/shinka_v5/run.log
