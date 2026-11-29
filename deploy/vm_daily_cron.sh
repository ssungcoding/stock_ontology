#!/usr/bin/env bash
set -euo pipefail

# GCP VM 평일 18:30 KST 자동 배치 (Instance Schedule 18:20 기동 → 20:00 자동 중지)
PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "${PROJECT_DIR}"

if [ -f ".env" ]; then
  set -a
  # shellcheck disable=SC1091
  source ".env"
  set +a
fi

TODAY="$(TZ=Asia/Seoul date +%Y-%m-%d)"
echo "[${TODAY}] 1. Docker 컨테이너 기동 확인..."
docker compose up -d
sleep 5

echo "[${TODAY}] 2. 일일 배치 실행 (Telegram 폴링 수거 → 증분 수집 → 종가 정산 → 6노드 에이전트)..."
python3 -m src.cli daily-batch --date "${TODAY}" --mode live

if [ -n "${GCS_BRONZE_BUCKET:-}" ]; then
  echo "[${TODAY}] 3. Bronze 원본 & PostgreSQL 덤프 비공개 GCS 백업..."
  mkdir -p data/backups
  docker exec dart_postgres pg_dump -U "${POSTGRES_USER:-dart_user}" "${POSTGRES_DB:-dart_ontology}" \
    | gzip > "data/backups/pg_${TODAY}.sql.gz"
  gcloud storage rsync -r data/bronze "gs://${GCS_BRONZE_BUCKET}/bronze"
  gcloud storage cp "data/backups/pg_${TODAY}.sql.gz" "gs://${GCS_BRONZE_BUCKET}/pg_dumps/"
fi

echo "[${TODAY}] 배치 완료."
