# 공시 인사이트 Pro — DART 기업관계 온톨로지 투자 에이전트

OpenDART 정형·XML 공시와 금융위 수정주가로 **6대 기업관계 온톨로지(지분 · 상근임원 겸직 · 채무보증 · 금전대여 · 공급망 수주 · 담보제공)**를 구축하고, 시점 무결성(Point-in-Time) 기반 **2단계 AI 그래프 리랭킹(`Base Top-10 → 12KB 후보 온톨로지 감사 → Final Top-5`)**과 **인터랙티브 웹 투자 플랫폼**을 제공하는 엔드투엔드 시스템입니다.

---

## 1. 원클릭 실행 & 주요 명령

```bash
# 1) 인터랙티브 웹 대시보드 실행 (http://127.0.0.1:8765)
bash deploy/start_app.sh
# 또는: python -m src.cli web --host 127.0.0.1 --port 8765

# 2) 오늘 기준 2단계 AI 종목 추천 브리프 (즉시 규칙 모드 / 실시간 GPT 모드)
python -m src.cli recommend --deterministic --capital 50000000 --pick-count 5
python -m src.cli recommend --capital 50000000 --pick-count 5 --output-md reports/latest_brief.md

# 3) YAML 설정 기반 자유 운용 워크포워드 백테스트 및 순수 Overlay 온톨로지 검토
python -m src.cli simulate-config --config config/simulation.yaml
python -m eval.linked_opportunity_review --output-prefix kospi50_202606_202612_50m_v53_free_linked_final --live

# 4) 전체 자동화 테스트 (온톨로지 정제 · PIT 누수 방지 · 리랭커 · FastAPI API)
python -m pytest -q
```

---

## 2. 플랫폼 핵심 기능

1. **AI 투자 추천 & KOSPI 50 온톨로지 스크리너 (`AI 투자 추천` 탭 / `POST /api/recommend`, `GET /api/screener`)**
   - 기준일(`as_of`) 이하 확정 데이터만으로 전 50종목의 **추세(1M/3M · MA20/MA60 · 3M 고점낙폭 · KOSPI 대비)**, **PIT 재무(PER · PBR · ROE · 영업이익률 · 시총)**, **업종·계열사 상대강도**, **연매출 대비 90일 수주(`orders_to_annual_rev_pct`, 30일 신선 수주)**, **외부/PF 보증 vs 종속·해외생산법인 보증 분리**, **계열사 연결 이벤트(`RISK`/`POSITIVE`)**를 통합 스크리닝합니다.
   - **2단계 아키텍처**: 1단계에서 추세·재무만으로 Base Top-10을 뽑아 컨텍스트 과부하(Lost-in-the-Middle)와 수주주 편향을 원천 차단한 뒤, 2단계에서 10개 후보 전용 12KB 온톨로지 그래프 도시에로 **자본희석·외부보증 지뢰 제거 및 신선 수주·자회사 호재 승격**을 수행합니다.
2. **실전 워크포워드 백테스트 비교기 (`실전 백테스트` 탭 / `GET /api/simulations`)**
   - 저장된 실전 LLM 시뮬레이션 결과를 자동 탐색해 **4전략 일별 누적 수익률 SVG 차트(Ontology · No-Ontology · KOSPI · 50종목 균등)**, **2단계 월별 교체 인과 감사표**, **전량매도(`0주`) 포함 전체 거래 종목 손익표**, **엑셀 호환 UTF-8 BOM CSV 다운로드**를 제공합니다.
3. **4열 기업관계 지식그래프 탐색기 (`기업 관계` 탭 / `GET /api/graph`, `GET /api/company/{id}/dossier`)**
   - 기준일 시점의 지분·임원·채무보증·금전대여·공급망·담보제공 관계를 1~3홉으로 시각화하고, 클릭한 기업의 PIT 재무·온톨로지 진단 도시에와 DART 공시 원문 링크를 즉시 제공합니다.
4. **Data Lake & 팩트체크 파이프라인 (`공시 경보` · `보증·대여` · `규칙·평가` · `데이터 품질` 탭)**
   - Bronze(OpenDART/FSC Parquet) → Silver(5단계 법인 ER · `MANUAL_REVIEW` 오병합 격리 · 임원 `HMAC-SHA256` 비식별화 · 정정공시 체인 100% 복원) → Gold(PIT 수정주가·거래정지 체결유예 · 1,050건 공식 재무) → Semantic/Ontology 검증까지 전 과정을 추적합니다.

---

## 3. 실전 KOSPI 50 1년 풀사이클 검증 요약 (`2025-11 ~ 2026-12`, 5,000만 원)

상승장(`KOSPI +107.6%`)과 폭락장(`-39.9%`)을 모두 포함한 13개월 워크포워드 실전 검증 결과(`gpt-6-luna`, 왕복 수수료 0.50%, 100% PIT 무결성):

| 실험 설정 (13회 결정) | Ontology GPT | No-Ontology GPT | KOSPI 단순 보유 | 50종목 균등 | 주요 관찰 |
|---|---:|---:|---:|---:|---|
| **v4.1 2단계 그래프 리랭커 (현금 20%)** | **+95.79% (MDD -20.07%)** | +131.81% (MDD -22.89%) | +24.86% (-48.46%) | +21.90% (-40.54%) | **전 전략 최저 MDD(-20.07%)**, `Ret/\|MDD\|` **4.77** (KOSPI 0.51) |
| **v4 단일프롬프트 현금통제 (현금 20%)** | **+33.78% (MDD -25.09%)** | +45.67% (MDD -22.88%) | +24.86% (-48.46%) | +21.90% (-40.54%) | Top-5 원안 **100% 체결**, Ontology 월승률 **8/13(61.5%)** |
| **v4 자유현금 운용 (종목 상한 20%)** | **+22.77% (MDD -16.01%)** | +30.62% (MDD -15.45%) | +24.86% (-48.46%) | +21.90% (-40.54%) | 시장 대비 **MDD 1/3 방어**, `Ret/\|MDD\|` 1.42 |
| **v3 6개월 폭락장 월 3회 자유운용** | **-9.54% (MDD -18.47%)** | -9.00% (MDD -12.62%) | -40.02% (-48.46%) | -25.17% (-33.21%) | 50균등 대비 **+15.6%p**, 온톨로지 인용률 **90.5%** |

- **확인된 온톨로지 알파**: 연매출 대비 신선 대형 수주 승격(10월 `삼성E&A +33.6%`), 자회사 배당·수주 호재 승격(`삼성생명 ← 삼성카드`, `삼성에스디에스 ← 엠로`), 자회사 희석 악재 회피(`케이티앤지 ← 영진약품 CB`), 일관된 MDD 방어.
- **발견 후 즉시 보완한 도메인 정밀화**: v4.1 감사에서 해외 생산법인 정상 운영보증(`삼성전기 베트남 법인`)이 외부 우발채무로 오탐되던 문제를 확인해, 현재 버전에서는 **50% 이상 종속·해외법인 보증(`subsidiary_credit_eq_pct`)**과 **외부·PF·비지배 보증(`external_credit_eq_pct`)**을 엄격히 분리합니다.

---

## 4. 디렉터리 구성

- `src/ingestion/`, `src/lake/`: OpenDART·FSC 수집, XML 보증/대여/공급망/담보/자금조달(`financing_terms.py`) 파서, 5단계 법인 ER, PIT 재무·수정주가
- `src/backtest/`: `monthly_data.py`(PIT 피처·온톨로지 도시에), `monthly_sim.py`(자유현금 시뮬레이터), `advisor.py`(실시간 스크리너·추천·시뮬레이션 분석 엔진)
- `eval/`: `linked_opportunity_review.py`(v5.3 순수 Overlay 연결 공시 검토), `opportunity_audit.py`, `relationship_signal_gate.py`, ER·Ablation·Factcheck 평가
- `src/web/`: FastAPI 백엔드(`app.py`) + 무의존성 인터랙티브 웹 UI(`index.html`)
- `ontology/`, `src/agent/`, `src/paper_trader/`: 단일 스키마(`schema.yaml`), Cypher 자동수리·팩트체크 게이트, HITL 가상투자
- `config/`: `simulation.yaml`, `universe_kospi50.yaml`, `aliases.yaml`
- `tests/`: 전체 단위·통합·API 테스트 스위트 (`pytest`)
