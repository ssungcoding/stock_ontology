#!/usr/bin/env bash
set -euo pipefail

# 사용법:
#   ./deploy/run_kospi50_sim.sh                    # .env의 OPENAI_MODEL로 실제 시뮬레이션 실행
#   ./deploy/run_kospi50_sim.sh --mock             # API 호출 없이 체결·누수 사전 점검
#   ./deploy/run_kospi50_sim.sh --config 다른.yaml  # 커스텀 YAML 지정

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

PYTHON_BIN="${PYTHON_BIN:-/opt/anaconda3/envs/dart-ontology/bin/python}"
if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3 || command -v python)"
fi

echo "============================================================"
echo " 일반 GPT와 온톨로지 GPT의 과거 매매 비교 (현재 웹 검색, 탐색용)"
echo " Python: $PYTHON_BIN"
echo " 설정 파일: config/simulation.yaml (기본값)"
echo " 모델(.env): $(grep -E '^OPENAI_MODEL=' .env 2>/dev/null | cut -d= -f2- || echo '미설정')"
echo "============================================================"

exec "$PYTHON_BIN" -m src.cli simulate-config --config config/simulation.yaml "$@"
