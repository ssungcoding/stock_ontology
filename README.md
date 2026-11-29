# 공시 관계 온톨로지 에이전트 & 일일 가상투자 실증

OpenDART 정형 공시와 금융위 일별 시세로 기업 간 지분·임원 가계도(온톨로지)를 구축하고, 생존 편향을 제거한 5개년 백테스트 후 **하루 1회 체결 가능일 종가 기준 % 손익 및 매도 방어율(%p)**을 추적하는 파이프라인입니다.

> 상세 설계: [2026-11-29-dart-ontology-agent-opensource-design.md](2026-11-29-dart-ontology-agent-opensource-design.md)

## 1. 빠른 시작 (`.env`만 채우면 즉시 실행)

```bash
# 1) .env 생성 후 필수 API 키 3개(OPENAI_API_KEY, OPENDART_API_KEY, DATA_GO_KR_API_KEY) 입력
cp .env.example .env

# 2) Docker Desktop 실행 후 원클릭 부트스트랩 (패키지 설치 + Salt 자동생성 + DB 기동 + doctor 진단)
bash deploy/bootstrap_local.sh

# 3) 실데이터 5개년 적재 및 백테스트 → Go/No-Go 규칙 확정
python3 -m src.cli backfill --mode live --start-year 2021 --end-year 2025

# 4) 평일 장 마감 후 1회 배치 실행 (승인 수거 → 종가 정산 → 6노드 에이전트 경보)
python3 -m src.cli daily-batch --mode live
```

### 로컬 오프라인 검증 명령 (API 키 / Docker 없이 즉시 실행 가능)
```bash
python3 -m pytest -v
python3 -m src.cli demo-e2e
python3 -m src.cli backfill --mode fixture
python3 -m src.cli eval-all
```

### 공급망 관계

`python3 -m src.cli enrich-supply`로 Bronze의 단일판매·공급계약 후보에서 원문을 수집합니다. 저장된 원문만 다시 처리할 때는 `--cached-only`를 붙입니다. 웹 대시보드의 **기업 관계 → 공급망**에서 계약명·기간·DART 원문을 확인할 수 있습니다. 관계는 공급자에서 구매자로 표시됩니다.

### 담보제공 관계

`python3 -m src.cli enrich-collateral`로 타인 및 특수관계인 담보제공 공시 원문을 수집합니다. 저장된 원문만 처리할 때는 `--cached-only`를 붙입니다. **기업 관계 → 담보제공**에서 담보 제공자에서 채무자로 이어지는 관계와 공시 금액·기간·원문을 확인할 수 있습니다.

## 2. 핵심 구현 요약
- **정형 수집 & Data Lake** (`src/ingestion/`, `src/lake/`): OpenDART 정형 API(`corpCode`, `list`, `hyslrSttus`, `otrCprInvstmntSttus`, `exctvSttus`, `majorstock`, `elestock`)와 금융위 시세(`getStockPriceInfo`, `getStockMarketIndex`)를 Bronze Parquet에 멱등 저장합니다.
- **개체 연결 & 비식별화** (`src/lake/entity_linking.py`): 4단계 법인 ER(`EXACT → NORMALIZED → CROSS_ALIAS → MANUAL_REVIEW`) 후 미매칭 비상장 SPC/투자조합은 `UnlistedEntity` 노드로 보존해 2~3홉 우회 지배경로 단절을 막습니다. 임원은 `HMAC-SHA256` 해시 키(`person_key`)만 남기고 생년월 평문은 즉시 폐기합니다.
- **시점 무결성 & 체결 현실화** (`src/lake/silver_to_gold.py`, `src/backtest/engine.py`): `bas_prc` 및 금융위 공식 등락률(`fltRt`)로 액면분할·권리락 수정주가를 역산 보정하고, 거래정지(`volume=0`)·점하한가 잠김일에는 `T+1` 체결을 최초 거래 가능일로 유예(`deferral_days`)합니다.
- **단일 온톨로지 & 6노드 에이전트** (`ontology/`, `src/agent/`): `ontology/schema.yaml` 단일 명세에서 Pydantic 검증·Neo4j 제약조건·에이전트 프롬프트를 생성하며, 읽기 전용 Cypher 자동 수리(최대 2회)와 5중 코드 팩트체크 게이트(실존 공시번호·지분율·시점 누수·표본 15건·과장표현 차단)를 통과한 신호만 HITL 큐로 보냅니다.
- **일일 가상투자 & GCP 무인 운영** (`src/paper_trader/`, `deploy/`): CLI 및 Telegram `getUpdates` 큐 폴링(24시간 미응답 시 `OBSERVE`)을 지원해 평일 1~2시간만 켜지는 GCP VM(`deploy/gcp_provision.sh`, `deploy/vm_daily_cron.sh`)에서도 승인 응답이 유실되지 않습니다.

## 3. 정량 평가 리포트
- [reports/v1_eval_summary.md](reports/v1_eval_summary.md): 300쌍 개체 연결 F1 · 60문항 온톨로지 4조건 Ablation · 200건 팩트체크 게이트 ON/OFF 비교.
- [reports/backtest_summary.md](reports/backtest_summary.md): 5개년 백테스트 및 Go/No-Go 규칙 판정 표.
