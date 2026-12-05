#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="python3"
if [ -x "/opt/anaconda3/envs/dart-ontology/bin/python" ]; then
  PYTHON_BIN="/opt/anaconda3/envs/dart-ontology/bin/python"
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8765}"

echo "============================================================"
echo "  공시 인사이트 Pro — DART 기업관계 온톨로지 투자 플랫폼"
echo "  URL : http://${HOST}:${PORT}"
echo "  Py  : ${PYTHON_BIN}"
echo "============================================================"

exec "$PYTHON_BIN" -m src.cli web --host "$HOST" --port "$PORT"
