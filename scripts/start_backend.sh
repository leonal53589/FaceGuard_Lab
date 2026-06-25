#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="$ROOT_DIR/cpp_backend/build"
BINARY="$BUILD_DIR/faceguard_cpp"
HOST="${FACEGUARD_HOST:-127.0.0.1}"
PORT="${FACEGUARD_PORT:-7860}"

if [[ ! -x "$BINARY" ]]; then
  echo "[faceguard] backend binary not found, building..."
  cmake -S "$ROOT_DIR/cpp_backend" -B "$BUILD_DIR"
  cmake --build "$BUILD_DIR"
fi

echo "[faceguard] starting backend at http://${HOST}:${PORT}"
echo "[faceguard] project root: $ROOT_DIR"
exec "$BINARY" --root "$ROOT_DIR" --host "$HOST" --port "$PORT"
