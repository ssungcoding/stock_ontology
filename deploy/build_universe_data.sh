#!/usr/bin/env bash
set -euo pipefail

# 사용법:
#   ./deploy/build_universe_data.sh config/universe_kospi50.yaml
#   ./deploy/build_universe_data.sh config/universe_kospi100.yaml

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

UNIVERSE="${1:-config/universe_kospi50.yaml}"
PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/envs/dart-ontology/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

echo "=== [1/5] 5개년 기본 백필 (주가·공시·지분·임원): $UNIVERSE ==="
"$PYTHON_BIN" -m src.cli backfill --mode live --universe "$UNIVERSE" --start-year 2021 --end-year 2026

echo "=== [2/5] 채무보증·금전대여 원문 XML + 업종(induty_code) ==="
"$PYTHON_BIN" -m src.cli enrich-contracts --max-docs 1500

echo "=== [3/5] 공급망 계약 원문 XML ==="
"$PYTHON_BIN" -m src.cli enrich-supply

echo "=== [4/5] 담보제공 계약 원문 XML ==="
"$PYTHON_BIN" -m src.cli enrich-collateral

echo "=== [5/5] 분기·연간 재무제표 (제출일 기준 Point-in-Time) ==="
"$PYTHON_BIN" -m src.cli enrich-financials --universe "$UNIVERSE" --start-year 2021 --end-year 2026

echo "=== 전체 온톨로지 + 재무제표 구축 완료 ==="
