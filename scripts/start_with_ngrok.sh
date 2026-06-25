#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
HOST="${FACEGUARD_HOST:-127.0.0.1}"
PORT="${FACEGUARD_PORT:-7860}"
NGROK_BIN="${NGROK_BIN:-ngrok}"
NGROK_LOG="${NGROK_LOG:-/tmp/faceguard-ngrok.log}"
BACKEND_LOG="${BACKEND_LOG:-/tmp/faceguard-backend.log}"

extract_ngrok_url() {
  local logfile="$1"
  [[ -f "$logfile" ]] || return 0
  grep -Eo 'url=https://[^[:space:]]+' "$logfile" 2>/dev/null | head -n 1 | sed 's/^url=//' || true
}

cleanup() {
  if [[ -n "${BACKEND_PID:-}" ]] && kill -0 "$BACKEND_PID" 2>/dev/null; then
    kill "$BACKEND_PID" 2>/dev/null || true
  fi
  if [[ -n "${NGROK_PID:-}" ]] && kill -0 "$NGROK_PID" 2>/dev/null; then
    kill "$NGROK_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT INT TERM

if ! command -v "$NGROK_BIN" >/dev/null 2>&1; then
  echo "[faceguard] ngrok not found. Install it first, then rerun this script."
  echo "[faceguard] docs: https://ngrok.com/download"
  exit 1
fi

if [[ ! -x "$ROOT_DIR/cpp_backend/build/faceguard_cpp" ]]; then
  echo "[faceguard] backend binary not found, building..."
  cmake -S "$ROOT_DIR/cpp_backend" -B "$ROOT_DIR/cpp_backend/build"
  cmake --build "$ROOT_DIR/cpp_backend/build"
fi

: >"$BACKEND_LOG"
: >"$NGROK_LOG"

"$ROOT_DIR/cpp_backend/build/faceguard_cpp" \
  --root "$ROOT_DIR" \
  --host "$HOST" \
  --port "$PORT" >"$BACKEND_LOG" 2>&1 &
BACKEND_PID=$!

for _ in $(seq 1 40); do
  if grep -q "FaceGuard C++ backend running" "$BACKEND_LOG" 2>/dev/null; then
    break
  fi
  sleep 0.25
done

"$NGROK_BIN" http "$PORT" --log "$NGROK_LOG" --log-format logfmt --log-level info >/dev/null 2>&1 &
NGROK_PID=$!

PUBLIC_URL=""
for _ in $(seq 1 40); do
  PUBLIC_URL="$(extract_ngrok_url "$NGROK_LOG")"
  if [[ -n "$PUBLIC_URL" ]]; then
    break
  fi
  sleep 0.25
done

echo
echo "Press Ctrl+C to stop backend and ngrok."
echo "Local URL : http://${HOST}:${PORT}"
if [[ -n "$PUBLIC_URL" ]]; then
  echo "Public URL: $PUBLIC_URL"
else
  echo "Public URL: pending, check $NGROK_LOG"
  echo "Tip: grep url= $NGROK_LOG"
fi
echo "Backend log: $BACKEND_LOG"
echo "Ngrok log  : $NGROK_LOG"
echo "Ngrok UI   : http://127.0.0.1:4040 (inspect requests)"

wait "$BACKEND_PID"
