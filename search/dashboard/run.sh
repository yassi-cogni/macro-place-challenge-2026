#!/usr/bin/env bash
# Launch the experiment dashboard.
#
#   ./run.sh                                    # serves on 0.0.0.0:8080, scans this repo
#   ./run.sh --port 8081                        # custom port
#   ./run.sh --root /path/to/other/search       # scan a different repo
#
# Designed so this dashboard dir can be symlinked into another repo's
# search/ — when invoked through the symlink, it uses *that* repo's .venv
# and scans *that* repo's search dir.
set -euo pipefail

# Real on-disk location of server.py (follows symlinks).
REAL_SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

# Invocation paths (do NOT follow symlinks — these reflect which repo we were
# launched from).
INVOKED_SEARCH_DIR="$(cd "$(dirname "$0")/.." && pwd)"
INVOKED_REPO_ROOT="$(cd "$INVOKED_SEARCH_DIR/.." && pwd)"

VENV_PY="$INVOKED_REPO_ROOT/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "error: no venv found at $VENV_PY" >&2
  exit 1
fi

cd "$INVOKED_REPO_ROOT"
exec "$VENV_PY" "$REAL_SCRIPT_DIR/server.py" --root "$INVOKED_SEARCH_DIR" "$@"
