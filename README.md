# 공시 인사이트 Pro — DART 기업관계 온톨로지 투자 에이전트 (`v5.3`)

OpenDART 정형·XML 공시와 금융위 수정주가로 **기업관계 온톨로지(지분 · 상근임원 겸직 · 채무보증 · 금전대여 · 공급망 수주 · 담보제공 · CB/BW·유상증자 원문 조건)**를 구축하고, 시점 무결성(Point-in-Time) 기반 **순수 Overlay 연결 공시 검토 백테스트**, **실전 종목 스크리너·추천**, **인터랙티브 웹 플랫폼**을 제공하는 엔드투엔드 시스템입니다.

- **현재 버전**: `v5.3` (순수 Overlay 리플레이 · CB/유증 XML 파서 · 사전구간 검증 시그널 · 레거시 정리 완료)
- **자동화 테스트**: `pytest -q` **66 passed** (온톨로지 정제 · PIT 누수 차단 · Overlay 검토 · 웹/API 통합)
- **주의**: 본 프로젝트는 가설 검증 및 연구용 가상투자 시스템이며 실제 주문 연동이나 투자 권유를 하지 않습니다.

---

## 1. 구축 데이터 & 온톨로지 규모 (실데이터 기준)

| 계층 / 항목 | 건수 | 핵심 처리 |
|---|---:|---|
| 기업·비상장 엔티티 (`gold_entities`) | **3,604개** | KOSPI 50 매매 대상 + 외부 연결 상장사·비상장사·SPC (`UnlistedEntity` 격리) |
| 지분 관계 (`gold_holdings`) | **12,655건** | 5단계 법인 개체 연결(ER) + `MANUAL_REVIEW` 오병합 차단 + `valid_from/to` 시점 관리 |
| 임원·겸직 (`gold_persons` / `gold_tenures`) | **4,306명 / 4,576건** | `HMAC-SHA256` 비식별화 + 사외이사 노이즈 차단 |
| 채무보증·금전대여 (`gold_contracts`) | **689건** | 외부·PF 보증(`external_credit_eq_pct`) vs 50%+ 종속·해외법인 보증(`subsidiary_credit_eq_pct`) 분리 |
| 공급계약·수주 (`gold_supply_contracts` / `orders`) | **1,486건 / 2,681건** | 자회사 원공시 파싱 + 정정공시 증감 분리 + 연매출 대비 수주 비중(`orders_to_annual_rev_pct`) |
| 담보제공 (`gold_collateral_contracts`) | **45건** | 담보 제공자·채무자·정정 체인 복원 |
| CB·BW·유상증자 원문 조건 (`gold_financing_terms`) | **33건** | OpenDART XML 원문에서 발행금액·희석비율·자금용도·배정방식 추출 (`src/lake/parsers/financing.py`) |
| 주요 공시 이벤트 (`gold_events`) | **1,716건** | 9대 핵심 이벤트 분류 (`잠정실적`·절차공시 오분류 제거) |
| PIT 공식 재무제표 (`gold_financials`) | **1,050건** | 제출일(`disclosed_date`) 기준 분기·연간 재무 + 수정주가 PIT 시총·PER·PBR |

---

## 2. 핵심 아키텍처 (`v5.3` 순수 Overlay 연결 공시 검토)

기존 병렬 실행 백테스트는 한 회차만 매매가 달라져도 다음 회차부터 기본 포트폴리오 자체가 갈라져(**경로 분기 노이즈**) 온톨로지의 순수 기여를 측정하기 어려웠고, 연결 공시 필터가 지나치게 좁아 실제 검토까지 전달되지 않는 한계가 있었습니다. `v5.3`에서는 아래 4가지로 구조를 고정했습니다.

1. **순수 Overlay 리플레이 (`diverged_base_rounds = 0`)**: 매 회차 `No-Ontology` 기준안(시장위험 판단 + 기본 주문)을 100% 그대로 재현하고, 온톨로지 근거가 규칙을 통과한 경우에만 추가·수정 주문을 덧씌웁니다.
2. **연결 공시 경로 개방 + 자금조달 XML 구조화**: 1홉·2홉·보증거래처 악재(`CROSS_COMPANY_RISK`)와 자회사 수주·소각·배당(`CROSS_COMPANY_POSITIVE`)이 주문 검토까지 전달되도록 개방하고, CB·BW·유상증자 원문 조건(`financing_terms`)을 함께 제공합니다.
3. **사전구간(`2024.02~2026.05`) 검증 시그널만 채택**: 백테스트 구간 밖(Out-of-Sample 전 구간) 검증([`src/strategy/signal_gate.py`](src/strategy/signal_gate.py))에서 역알파였던 자사 수주 추격(`SELF_SUPPLY_ORDER`)을 제거하고, 유효했던 **그룹 선도주(`ONTOLOGY_GROUP_LEADER`: 업종 상대강도 + 연결 계열사 동반 강세 + 외부보증 0%)**와 **연결 악재 회피**로 교체했습니다.
4. **편입 종목 라이프사이클 관리 (`overlay_positions`)**: 온톨로지로 편입한 종목은 이후 회차마다 추세 훼손 손절·급등 고변동 익절을 자동 검토하며, `current_weight_pct` 명시로 비중 오기(`SELL` no-op)를 차단합니다.

---

## 3. 실전 워크포워드 검증 결과 (`v5.3`, KOSPI 50 · 5,000만 원)

공통 조건: `gpt-6-luna`, 초기 자본 **5,000만 원**, 편도 수수료 **0.25%**(왕복 0.50%), 단일 종목 상한 **20%**, 거래정지 체결 유예, 100% Point-in-Time 누수 차단, **경로 분기 `0회`**.

### A. 하락장 6개월 (`2026-06-01 ~ 2026-12-01`, 월 3회 · 18회 결정)

| 전략 | 최종 자산 | 누적 수익률 | MDD | 비고 (`경로분기 0/18`) |
|---|---:|---:|---:|---|
| **Ontology GPT (구조화)** | **46,518,996원** | **-6.96%** | **-9.73%** | **전 비교군 1위** · No-Ontology 대비 **+1.09%p** · 직접 수정 최종효과 **+203.7만 원** |
| 관계 사실 평문 GPT | 46,459,744원 | -7.08% | -9.85% | 직접 수정 최종효과 +172.4만 원 |
| No-Ontology GPT (기준안) | 45,974,836원 | -8.05% | -10.81% | 기준 포트폴리오 |
| KOSPI 50 균등 보유 | 37,413,313원 | -25.17% | -33.21% | 50종목 1/N 분수주 기준 |
| KOSPI 단순 보유 | 29,991,250원 | -40.02% | -48.46% | 지수 단순 보유 |

- **작동한 온톨로지 매매**: 6월 연결 악재(`CROSS_COMPANY_RISK`) 검토가 작동해 **현대자동차 전량 청산(`3% → 0%`)** 및 **기아 선제 축소·전량 청산(`8.64% → 5% → 0%`)**으로 폭락 구간 낙폭을 방어.

### B. 1년 풀사이클 — 상승장 + 하락장 (`2025-11-01 ~ 2026-12-01`, 월 1회 · 13회 결정)

| 전략 | 최종 자산 | 누적 수익률 | MDD | 비고 (`경로분기 0/13`) |
|---|---:|---:|---:|---|
| **Ontology GPT (구조화)** | **65,564,592원** | **+31.13%** | -15.96% | No-Ontology 대비 **+0.51%p** · 직접 수정 1회차 합계 **+273.2만 원** |
| 관계 사실 평문 GPT | 66,032,799원 | +32.07% | -16.11% | 직접 수정 1회차 합계 +272.4만 원 |
| No-Ontology GPT (기준안) | 65,310,315원 | +30.62% | -15.45% | 기준 포트폴리오 |
| KOSPI 단순 보유 | 62,429,111원 | +24.86% | -48.46% | 지수 단순 보유 |
| KOSPI 50 균등 보유 | 60,948,892원 | +21.90% | -40.54% | 50종목 1/N 분수주 기준 |

- **작동한 온톨로지 매매**: 상승장에서 `ONTOLOGY_GROUP_LEADER` 편입 후 `overlay_positions` 익절·정리(**HD한국조선해양 · 현대모비스 · 현대자동차**), 12월 연결 희석 악재로 **케이티앤지 신규 매수(`8% → HOLD 0%`) 차단**.

### C. 파이프라인 정량 평가 (합성 고정셋 벤치마크 · `python -m src.cli eval-all`)

- **법인 개체 연결(ER, 300쌍)**: Precision `1.0000` / Recall `1.0000` / F1 **`1.0000`**, 비상장 SPC 오매칭 방지율 `100.0%`
- **온톨로지 Ablation (60문항)**: 스키마만 `25.0%` → 자연어 `36.7%` → 온톨로지+자동수리 **`100.0%`**
- **자동 팩트체크 게이트 (200건)**: 위반 통과율(환각 노출) `100.0% → 0.0%`, 정상 신호 보존율 `100.0%`

### D. 현재 확인된 한계
- 1년 풀사이클 최종 수익률은 `관계 사실 평문(+32.07%)`이 `구조화 온톨로지(+31.13%)`보다 `+0.94%p` 소폭 높았습니다(동일 종목 축소·청산 비중의 미세 차이 때문이며 1회차 직접 수정 효과는 `+273.2만 원` vs `+272.4만 원`으로 대등).
- 정보 원천이 저장된 OpenDART 공시와 일별 수정주가로 한정되어 있어 언론 기사·실시간 속보는 반영되지 않으며, 단일 LLM(`gpt-6-luna`) 및 2개 구간 표본이므로 추가 장세·모델 반복 검증이 필요합니다.

---

## 4. 원클릭 실행 & 주요 명령

```bash
# 1) 인터랙티브 웹 플랫폼 실행 (http://127.0.0.1:8765)
bash deploy/start_app.sh
# 또는: python -m src.cli web --host 127.0.0.1 --port 8765

# 2) 최신 기준일 2단계 AI 종목 추천 브리프 (즉시 정량 모드 / 실시간 GPT 모드)
python -m src.cli recommend --deterministic --capital 50000000 --pick-count 5
python -m src.cli recommend --capital 50000000 --pick-count 5 --output-md reports/latest_brief.md

# 3) YAML 설정 기반 자유 운용 백테스트
python -m src.cli simulate-config --config config/simulation.yaml

# 4) v5.3 순수 Overlay 연결 공시 검토 백테스트 (하락장 6M / 1년 풀사이클)
python -m src.strategy.overlay_review --output-prefix kospi50_202606_202612_50m_v53_free_linked_final --live
python -m src.strategy.overlay_review --reference data/state/kospi50_202511_202612_1y_v4_free.json --output-prefix kospi50_202511_202612_1y_v53_free_linked_final --live

# 5) 사전구간(2024.02~2026.05) 관계 시그널 유효성 검증 & 전체 단위·통합 테스트
python -m src.strategy.signal_gate
python -m pytest -q
```

---

## 5. 웹 플랫폼 핵심 기능 (`src/web/`)

1. **AI 투자 추천 & KOSPI 50 스크리너 (`POST /api/recommend`, `GET /api/screener`)**: 기준일 이하 확정 데이터로 50종목 추세·PIT 재무·업종/계열사 상대강도·신선 수주·외부/종속 보증·연결 이벤트를 통합 점수화하고 2단계 추천 브리프를 생성합니다.
2. **실전 백테스트 비교기 (`GET /api/simulations`)**: 저장된 시뮬레이션 JSON을 캐싱 탐색(`~1ms`)해 일별 누적 수익률 차트, 회차별 교체 감사, 전량매도(`0주`) 포함 총손익표(`summarize_traded_pnl` 단일 계산으로 리포트와 `±1원` 일치), 엑셀 호환 CSV 다운로드를 제공합니다.
3. **4열 기업관계 지식그래프 탐색기 (`GET /api/graph`, `GET /api/company/{id}/dossier`)**: 지분·임원·보증·대여·공급망·담보 관계를 1~3홉으로 시각화하고 DART 공시 원문 링크를 제공합니다.
4. **공시 경보 · 보증/대여 · 규칙/평가 · 데이터 품질**: HITL 승인 큐, 원자적 JSON 저장, 비로컬 바인딩 시 `X-Admin-Token` 관리자 보호를 지원합니다.

---

## 6. 단계·레이어별 디렉터리 구성

```text
├── config/                     # 설정 일원화 (universe, aliases, simulation, signal_rules)
├── ontology/                   # [Layer 0] 단일 온톨로지 스키마(schema.yaml) & Pydantic 검증(validator.py)
├── sql/                        # [Layer 0] PostgreSQL DDL(01_init_schemas.sql) & Semantic View(02_semantic_views.sql)
├── src/
│   ├── core/                   # [공통 기반] config, db, repository(JSON/PG 원자 저장), fixtures
│   ├── ingestion/              # [Stage 1 · Bronze] OpenDART·금융위 주가 수집 (opendart, fsc_prices)
│   ├── lake/                   # [Stage 2 · Silver→Gold] entity_linking, silver_to_gold, financials
│   │   └── parsers/            #   XML·공시 파서 (disclosures, credit, credit_enrichment, supply, collateral, financing)
│   ├── graph/                  # [Stage 3 · Ontology Graph] Neo4j/인메모리 동기화 & 멀티홉 탐색 (neo4j_sync)
│   ├── strategy/               # [Stage 4 · PIT 피처·백테스트·추천]
│   │   ├── market_data.py      #   PIT 시세·재무 로더 & 지표 계산
│   │   ├── ontology_context.py #   온톨로지 도시에 · 연결 이벤트 · 근거 검증(known_evidence)
│   │   ├── portfolio_sim.py    #   자유 운용 체결 시뮬레이터 & LLM 플래너
│   │   ├── reporting.py        #   마크다운 리포트 · CSV · 손익 집계(summarize_traded_pnl)
│   │   ├── overlay_review.py   #   v5.3 순수 Overlay 연결 공시 검토 엔진
│   │   ├── opportunity_audit.py#   회차별 직접 기여 감사
│   │   ├── signal_gate.py      #   사전구간 관계 시그널 통계 검증
│   │   ├── event_backtest.py   #   5개년 이벤트 백테스트 & Go/No-Go 게이트
│   │   ├── screener.py         #   KOSPI 50 스크리너 & 2단계 AI 종목 추천
│   │   └── sim_analytics.py    #   저장된 백테스트 카탈로그·분석 엔진
│   ├── agent/                  # [Stage 5 · AI 에이전트 & HITL] workflow, factcheck, mcp_client, hitl, paper_trader
│   ├── pipelines/              # [Stage 6 · 배치 오케스트레이션] backfill, daily_batch, ops
│   ├── web/                    # [Stage 7 · 웹 플랫폼]
│   │   ├── app.py, state.py    #   FastAPI 진입점 · 캐시 · 관리자 인증 가드
│   │   ├── routes/             #   기능별 라우터 (advisor, graph, ops)
│   │   └── static/             #   분리된 프론트엔드 정적 자산 (index.html, styles.css, app.js)
│   └── cli.py                  # 단일 CLI 진입점 (python -m src.cli)
├── eval/                       # 순수 정량 벤치마크 전용 (er_benchmark, ontology_ablation, factcheck_eval, run_all_evals)
├── deploy/                     # 로컬·GCP 실행 스크립트
└── tests/                      # 기능·레이어별 자동화 테스트 스위트 (66 passed)
```
