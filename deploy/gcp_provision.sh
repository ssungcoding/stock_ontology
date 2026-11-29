#!/usr/bin/env bash
set -euo pipefail

# GCP 단일 VM(e2-standard-2, 8GB RAM) + 비공개 GCS 버킷 + 평일 Instance Schedule 프로비저닝
# 실행 전: gcloud auth login && gcloud config set project <YOUR_PROJECT_ID>

PROJECT_ID="${GCP_PROJECT_ID:?GCP_PROJECT_ID 환경변수를 지정하세요}"
REGION="asia-northeast3"
ZONE="asia-northeast3-a"
VM_NAME="dart-ontology-vm"
BUCKET_NAME="${GCS_BRONZE_BUCKET:-${PROJECT_ID}-dart-bronze-private}"
SCHEDULE_NAME="dart-weekday-batch-schedule"

echo "[1/3] 비공개 GCS 버킷 생성 (공공누리 4유형 원본 보호: Public Access Prevention 강제)..."
gcloud storage buckets create "gs://${BUCKET_NAME}" \
  --project="${PROJECT_ID}" \
  --location="${REGION}" \
  --uniform-bucket-level-access \
  --public-access-prevention || true

echo "[2/3] 평일 장 마감 후 18:20~20:00 KST 자동 기동/중지 스케줄 생성 (월 수 달러 절감)..."
gcloud compute resource-policies create instance-schedule "${SCHEDULE_NAME}" \
  --project="${PROJECT_ID}" \
  --region="${REGION}" \
  --vm-start-schedule="20 18 * * 1-5" \
  --vm-stop-schedule="0 20 * * 1-5" \
  --timezone="Asia/Seoul" || true

echo "[3/3] Compute Engine e2-standard-2 단일 VM 생성 및 스케줄 부착..."
gcloud compute instances create "${VM_NAME}" \
  --project="${PROJECT_ID}" \
  --zone="${ZONE}" \
  --machine-type="e2-standard-2" \
  --image-family="ubuntu-2404-lts-amd64" \
  --image-project="ubuntu-os-cloud" \
  --boot-disk-size="30GB" \
  --boot-disk-type="pd-balanced" \
  --resource-policies="${SCHEDULE_NAME}" \
  --scopes="storage-rw"

echo ""
echo "VM 생성 완료! 접속 후 repo 클론 → .env 배치 → crontab 등록:"
echo "  30 18 * * 1-5 /home/\$USER/stock_selling_ontology_agent/deploy/vm_daily_cron.sh >> /var/log/dart_batch.log 2>&1"
