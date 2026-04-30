#!/usr/bin/env bash
# mononoke_v6: run OpenEvolve directly on the host (NO Docker).
# Use this for fast iteration during development. For production runs you
# want run_in_docker.sh which adds host isolation.
#
# Usage:
#   ./run.sh                      # 100 iters (default)
#   ./run.sh --iterations 3       # smoke test
#   ./run.sh --resume             # resume from latest checkpoint
set -euo pipefail
cd "$(dirname "$0")"

REPO_ROOT="$(git rev-parse --show-toplevel)"
source "$REPO_ROOT/.venv/bin/activate"

# Load secrets (ANTHROPIC_API_KEY etc) from repo-root .env. Gitignored.
if [[ -f "$REPO_ROOT/.env" ]]; then
    set -a
    # shellcheck disable=SC1091
    source "$REPO_ROOT/.env"
    set +a
fi
[[ -z "${ANTHROPIC_API_KEY:-}" ]] && {
    echo "WARNING: ANTHROPIC_API_KEY not set; Opus calls will fail." >&2
}

ITERATIONS=100
RESUME=""
EXTRA_ARGS=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --iterations) ITERATIONS="$2"; shift 2;;
        --resume) RESUME="--checkpoint openevolve_output/checkpoints/latest"; shift;;
        --checkpoint) RESUME="--checkpoint $2"; shift 2;;
        *) EXTRA_ARGS+=("$1"); shift;;
    esac
done

# Run from repo root so relative paths in runner.py resolve correctly.
cd "$REPO_ROOT"

# Cost log lives in the run dir.
export MONONOKE_COST_LOG="search/mononoke_v6/cost_log.jsonl"
# Persist extended-thinking traces (one file per LLM call). Captures both
# Anthropic's `reasoning_content` (Opus, when thinking_budget is set) and
# vLLM's `reasoning` field (Qwen, on by default).
export OPENEVOLVE_THINKING_DIR="search/mononoke_v6/openevolve_output/thinking"

CMD=(python /fsx/yassi/openevolve/openevolve-run.py
    search/mononoke_v6/initial_program.py
    search/mononoke_v6/evaluator.py
    --config search/mononoke_v6/config.yaml
    --iterations "${ITERATIONS}")
[[ -n "$RESUME" ]] && CMD+=($RESUME)
[[ ${#EXTRA_ARGS[@]} -gt 0 ]] && CMD+=("${EXTRA_ARGS[@]}")

"${CMD[@]}" 2>&1 | tee search/mononoke_v6/run.log
