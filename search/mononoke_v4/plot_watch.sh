#!/usr/bin/env bash
# Continuously refresh search/mononoke_v1/openevolve_output/progress.{html,png}.
#
# Default: re-runs plot.py every 60 seconds. With checkpoint_interval=10 in
# config.yaml, this means the plot is at most 60s + 10-iter wall behind reality.
#
# Usage:
#   ./plot_watch.sh             # refresh every 60s
#   ./plot_watch.sh 30          # refresh every 30s
#
# Stop with Ctrl-C. Safe to leave running in a separate terminal during a
# long evolution run.
set -euo pipefail

INTERVAL="${1:-60}"
cd "$(dirname "$0")"
REPO_ROOT="$(git rev-parse --show-toplevel)"
source "$REPO_ROOT/.venv/bin/activate"

echo "Refreshing plot every ${INTERVAL}s. Ctrl-C to stop."
echo "HTML: $(pwd)/openevolve_output/progress.html"
echo ""

while true; do
    python plot.py 2>&1 | sed 's/^/  /'
    sleep "$INTERVAL"
done
