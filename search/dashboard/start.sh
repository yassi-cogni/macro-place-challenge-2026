#!/usr/bin/env bash
# Reliable start/restart of the dashboard server.
#
#   ./start.sh                 # restart on port 8080
#   ./start.sh --port 9090     # custom port
#   ./start.sh --status        # show server status, don't touch it
#   ./start.sh --stop          # kill running server and exit
#
# Designed so it can be symlinked into another repo's search/dashboard/ —
# uses the *invocation* path to find that repo's .venv and search/ root.
set -euo pipefail

# Real on-disk location of server.py (follows symlinks).
REAL_SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"

# Invocation paths (do NOT follow symlinks — these reflect which repo we were
# launched from).
INVOKED_SEARCH_DIR="$(cd "$(dirname "$0")/.." && pwd)"
INVOKED_REPO_ROOT="$(cd "$INVOKED_SEARCH_DIR/.." && pwd)"
LOG_FILE="/tmp/dashboard-${USER:-$(id -un)}.log"
PORT=8080
ACTION="restart"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --port) PORT="$2"; shift 2 ;;
    --status) ACTION="status"; shift ;;
    --stop)   ACTION="stop";   shift ;;
    --help|-h)
      grep '^# ' "$0" | sed 's/^# //'; exit 0 ;;
    *) break ;;
  esac
done

VENV_PY="$INVOKED_REPO_ROOT/.venv/bin/python"
if [[ ! -x "$VENV_PY" ]]; then
  echo "error: no venv found at $VENV_PY" >&2
  exit 1
fi

find_pids() {
  pgrep -f "search/dashboard/server\.py" || true
}

case "$ACTION" in
  status)
    PIDS="$(find_pids)"
    if [[ -z "$PIDS" ]]; then
      echo "dashboard: not running"
      exit 0
    fi
    for p in $PIDS; do
      lstart="$(ps -o lstart= -p "$p" 2>/dev/null || true)"
      cmd="$(ps -o args= -p "$p" 2>/dev/null || true)"
      printf "pid %s  started %s\n  %s\n" "$p" "$lstart" "$cmd"
    done
    if curl -sf "http://127.0.0.1:$PORT/healthz" > /dev/null 2>&1; then
      echo "health: ok at http://127.0.0.1:$PORT/"
    else
      echo "health: NOT responding on $PORT"
    fi
    exit 0
    ;;
  stop)
    PIDS="$(find_pids)"
    if [[ -z "$PIDS" ]]; then
      echo "dashboard: nothing to stop"
      exit 0
    fi
    echo "stopping pids: $PIDS"
    kill $PIDS 2>/dev/null || true
    sleep 1
    LEFT="$(find_pids)"
    if [[ -n "$LEFT" ]]; then
      echo "force-killing: $LEFT"
      kill -9 $LEFT 2>/dev/null || true
    fi
    exit 0
    ;;
  restart)
    PIDS="$(find_pids)"
    if [[ -n "$PIDS" ]]; then
      echo "stopping existing dashboard (pids: $PIDS)"
      kill $PIDS 2>/dev/null || true
      # Wait up to 3 seconds for clean exit.
      for _ in 1 2 3 4 5 6; do
        sleep 0.5
        [[ -z "$(find_pids)" ]] && break
      done
      LEFT="$(find_pids)"
      [[ -n "$LEFT" ]] && { echo "force-killing: $LEFT"; kill -9 $LEFT 2>/dev/null || true; sleep 0.5; }
    fi

    # Launch fully detached.
    cd "$INVOKED_REPO_ROOT"
    setsid nohup "$VENV_PY" "$REAL_SCRIPT_DIR/server.py" --port "$PORT" \
        < /dev/null > "$LOG_FILE" 2>&1 &
    NEW_PID=$!
    disown $NEW_PID 2>/dev/null || true

    # Wait for healthz to come up.
    for _ in 1 2 3 4 5 6 7 8 9 10; do
      sleep 0.4
      if curl -sf "http://127.0.0.1:$PORT/healthz" > /dev/null 2>&1; then
        echo "dashboard up: pid=$NEW_PID  port=$PORT  log=$LOG_FILE"
        echo "  url: http://127.0.0.1:$PORT/"
        echo "  experiments:"
        DUMP_PY=$(mktemp)
        cat > "$DUMP_PY" <<'PYEOF'
import sys, json
d = json.load(sys.stdin)
print(f"    {len(d['experiments'])} found, best={d['best_tab_id']}")
for e in d['experiments']:
    print(f"    - {e['tab_id']}  status={e['status']}  best={e['best_proxy']!r}")
PYEOF
        curl -sf "http://127.0.0.1:$PORT/api/experiments" | "$VENV_PY" "$DUMP_PY"
        rm -f "$DUMP_PY"
        exit 0
      fi
    done
    echo "dashboard failed to come up. log:"
    tail -30 "$LOG_FILE"
    exit 1
    ;;
esac
