#!/usr/bin/env bash
set -euo pipefail

# .env 작성 후 로컬 환경을 한 번에 초기화하는 부트스트랩 스크립트
cd "$(dirname "$0")/.."

if [ ! -f ".env" ]; then
  echo "[ERROR] .env 파일이 없습니다. 먼저 'cp .env.example .env' 후 API 키 3종을 입력해 주세요."
  exit 1
fi

echo "[1/4] Python 의존성 설치 (psycopg, neo4j, langgraph, mcp 포함)..."
python3 -m pip install -e ".[dev]"

echo "[2/4] PERSON_HMAC_SALT 자동 생성 및 .env 키 점검..."
python3 -m src.cli init-env

echo "[3/4] Docker Compose 기동 (PostgreSQL + Neo4j Community)..."
if ! docker info >/dev/null 2>&1; then
  echo "[ERROR] Docker Desktop이 실행 중이 아닙니다. Docker Desktop을 켠 뒤 다시 실행해 주세요."
  exit 1
fi
docker compose up -d

echo "PostgreSQL 기동 대기 중..."
for i in $(seq 1 20); do
  if docker exec dart_postgres pg_isready -U "${POSTGRES_USER:-dart_user}" -d "${POSTGRES_DB:-dart_ontology}" >/dev/null 2>&1; then
    break
  fi
  sleep 2
done

echo "[4/4] 종합 상태 진단 (doctor)..."
python3 -m src.cli doctor
echo ""
echo "준비 완료! 실데이터 백테스트를 시작하려면 아래 명령을 실행하세요:"
echo "  python3 -m src.cli backfill --mode live --start-year 2021 --end-year 2025"
