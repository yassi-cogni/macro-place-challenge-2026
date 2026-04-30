#!/usr/bin/env bash
# mononoke_v6: run OpenEvolve inside Docker for host isolation (scope b).
#
# The container has network access (we need to reach the Qwen endpoint) but
# is otherwise sandboxed from the host filesystem outside the mounted dirs.
#
# Usage:
#   ./run_in_docker.sh                      # 100 iters (default)
#   ./run_in_docker.sh --iterations 3       # smoke test
#   ./run_in_docker.sh --resume             # resume from latest checkpoint
set -euo pipefail
cd "$(dirname "$0")"

REPO_ROOT="$(git rev-parse --show-toplevel)"
RUN_DIR="$(pwd)"
RUN_NAME="$(basename "$RUN_DIR")"
IMAGE_NAME="mononoke-v1"

# ─── Build image if missing ───────────────────────────────────────────────
if ! docker image inspect "$IMAGE_NAME" >/dev/null 2>&1; then
    echo "=== Building $IMAGE_NAME ==="
    docker build -t "$IMAGE_NAME" -f "$RUN_DIR/Dockerfile" "$REPO_ROOT"
fi

# ─── Argument parsing ─────────────────────────────────────────────────────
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

mkdir -p "$RUN_DIR/openevolve_output/logs"

# ─── Run inside container ─────────────────────────────────────────────────
# Mounts:
#   $REPO_ROOT       -> /work               (repo, includes search/, macro_place/, external/)
#   /fsx/yassi/openevolve -> /openevolve    (editable openevolve source)
#
# Network: bridge (default) — needed to reach http://ip-10-3-25-40:8000/v1.
# Memory:  64g cap.
# CPUs:    16 cap. (Plenty: per-candidate runner.py is single-threaded.)
echo "=== Running mononoke_v6 ($ITERATIONS iters) ==="
echo "    Image:  $IMAGE_NAME"
echo "    Repo:   $REPO_ROOT (mounted /work)"
echo "    Logs:   $RUN_DIR/run.log"
echo ""

# Use --user to avoid root-owned files in the mounted repo dir.
HOST_UID="$(id -u)"
HOST_GID="$(id -g)"

docker run --rm \
    --memory 64g \
    --cpus 16 \
    -e MONONOKE_COST_LOG=/work/search/${RUN_NAME}/cost_log.jsonl \
    -e OPENEVOLVE_THINKING_DIR=/work/search/${RUN_NAME}/openevolve_output/thinking \
    -e PYTHONPATH=/openevolve:/work \
    -v "$REPO_ROOT:/work" \
    -v /fsx/yassi/openevolve:/openevolve:ro \
    -w /work \
    --user "${HOST_UID}:${HOST_GID}" \
    "$IMAGE_NAME" \
    bash -c "
        pip install -q --user -e /openevolve --no-deps && \
        export PATH=\$HOME/.local/bin:\$PATH && \
        python /openevolve/openevolve-run.py \
            search/${RUN_NAME}/initial_program.py \
            search/${RUN_NAME}/evaluator.py \
            --config search/${RUN_NAME}/config.yaml \
            --iterations ${ITERATIONS} \
            ${RESUME} \
            ${EXTRA_ARGS[*]:-}
    " 2>&1 | tee "$RUN_DIR/run.log"
