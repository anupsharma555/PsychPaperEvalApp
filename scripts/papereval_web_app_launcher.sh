#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -d "$SCRIPT_DIR/../../../backend" ]]; then
  ROOT="$(cd "$SCRIPT_DIR/../../.." && pwd)"
else
  ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
fi
API_BASE="${PAPEREVAL_API_BASE:-http://127.0.0.1:8000/api}"
WEB_URL="${PAPEREVAL_WEB_URL:-http://127.0.0.1:8000/web/}"
PYTHON_BIN="${PAPEREVAL_PYTHON:-$ROOT/.venv/bin/python}"
BACKEND_LOG="$ROOT/.run/papereval-web-app.log"
BACKEND_PID=""

alert() {
  osascript -e "display alert \"PaperEval Web\" message \"$1\"" >/dev/null 2>&1 || true
}

backend_ready() {
  local response
  response="$(curl -q --noproxy '*' -s --max-time 4 --write-out $'\n%{http_code}' "$API_BASE/status")" || return 1
  case "$response" in
    *$'\n503') return 1 ;;
    *$'\n200') ;;
    *) return 2 ;;
  esac
  "$PYTHON_BIN" -I -c '
import json, os, sys
status = json.load(sys.stdin)
verified = (
    status.get("backend_ready") is True
    and status.get("provider") in ("openai", "local")
    and isinstance(status.get("processing"), dict)
    and status["runtime_build"]["source_root"] == os.path.realpath(sys.argv[1])
)
sys.exit(0 if verified else 2)
' "$ROOT" <<< "${response%$'\n200'}" 2>/dev/null || return 2
}

launcher_running() {
  # Check the shell's active jobs, not just a potentially reused PID.
  [[ -n "$BACKEND_PID" ]] && jobs -pr | grep -Fxq "$BACKEND_PID"
}

wait_for_backend() {
  local deadline=$((SECONDS + 180))
  while [[ $SECONDS -lt $deadline ]]; do
    if backend_ready; then
      return 0
    elif [[ $? == 2 ]]; then
      return 1
    fi
    if [[ -n "$BACKEND_PID" ]] && ! launcher_running; then
      # A competing launch can win the lock before its HTTP service is ready.
      wait "$BACKEND_PID" || return 1
      BACKEND_PID=""
    fi
    sleep 1
  done
  return 1
}

stop_owned_backend() {
  # run_app.py handles shutdown of its own child processes on SIGTERM.
  # The server currently listening may belong to another app.
  if launcher_running; then
    kill -TERM "$BACKEND_PID" >/dev/null 2>&1 || true
    wait "$BACKEND_PID" || true
  fi
}

trap stop_owned_backend EXIT
trap 'exit 130' INT TERM

if [[ ! -x "$PYTHON_BIN" ]]; then
  alert "PaperEval Python environment was not found at $PYTHON_BIN."
  exit 1
fi

if backend_ready; then
  : # Attach without assuming ownership.
elif [[ $? == 2 ]]; then
  alert "The existing server is not a ready PaperEval backend for this checkout."
  exit 1
else
  mkdir -p "$ROOT/.run"
  PAPER_EVAL_MANAGE_GROBID="${PAPER_EVAL_MANAGE_GROBID:-true}" \
  PAPER_EVAL_STOP_GROBID_ON_EXIT="${PAPER_EVAL_STOP_GROBID_ON_EXIT:-true}" \
  "$PYTHON_BIN" "$ROOT/scripts/run_app.py" \
    --api-only \
    --backend-port 8000 \
    --llm-provider auto \
    --log-file "$BACKEND_LOG" >/dev/null 2>&1 &
  BACKEND_PID=$!
  if ! wait_for_backend; then
    alert "PaperEval backend did not become ready. See $BACKEND_LOG."
    exit 1
  fi
fi

CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
if [[ -x "$CHROME" ]]; then
  CHROME_PROFILE="$ROOT/.run/chrome-webapp-profile"
  mkdir -p "$CHROME_PROFILE"
  "$CHROME" \
    --user-data-dir="$CHROME_PROFILE" \
    --no-first-run \
    --app="$WEB_URL" >/dev/null 2>&1 || true
else
  open "$WEB_URL"
  if launcher_running; then
    alert "PaperEval Web opened in the default browser. This browser cannot be monitored for close, so the backend will remain available until stopped from the app or desktop shell."
    BACKEND_PID=""
  fi
fi
