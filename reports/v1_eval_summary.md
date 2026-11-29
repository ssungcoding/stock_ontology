# v1.0 포트폴리오 정량 평가 종합 리포트

- **생성 시각**: 2026-11-29 12:55 UTC
- **백테스트 데이터 원천**: **LIVE** — 실제 OpenDART·금융위 5개년 실데이터 백테스트 결과가 반영되어 있습니다.

## 1. 개체 연결(ER) 정확도 (합성·층화 표본 300쌍 벤치마크)
- **Precision**: `1.0000` | **Recall**: `1.0000` | **F1**: **`1.0000`** *(규칙·알고리즘 검증용 합성 벤치마크, 실데이터 분포는 `data/semantic/v_match_grade_stats.json` 참조)*
- **비상장 SPC(`UnlistedEntity`) 오매칭 방지율**: `100.0%`

| 층화 구간 | 정확도 |
|---|---:|
| `EXACT` | 100.0% |
| `NORMALIZED` | 100.0% |
| `CROSS_ALIAS` | 100.0% |
| `HARD_POSITIVE` | 100.0% |
| `HARD_NEGATIVE` | 100.0% |
| `UNLISTED_SPC` | 100.0% |

## 2. 온톨로지 효과 Ablation (합성 60문항 고정셋 · 인메모리 탐색 비교)
| 조건 | 정확도(%) |
|---|---:|
| `1_table_schema_only` | **25.00%** |
| `2_natural_language` | **36.67%** |
| `3_ontology_plus_graph` | **25.00%** |
| `4_ontology_with_repair` | **100.00%** |

## 3. 자동 팩트체크 게이트 효과 (합성 200건 리플레이: 정상 100 + 위반 100)
- **게이트 OFF 위반 통과율(환각 노출률)**: `100.0%`
- **게이트 ON 위반 통과율(환각 노출률)**: **`0.0%`**
- **정상 근거 신호 보존율**: `100.0%`
- **유형별 차단 건수**: `{'fake_rcept': 20, 'stake_mismatch': 20, 'pit_leak': 20, 'small_sample': 20, 'hype_phrase': 20}`

## 4. 5개년 백테스트 요약 (LIVE)
- **총 엔티티**: 1581개 (비상장 `UnlistedEntity` 1082개 포함) / 지분관계 5545건 / 공시사건 400건
- **Go-Live 통과 규칙**: `['MERGER_SPLIT', 'PAID_IN_CAPITAL']`
- **15건 미달·기대효과 미달 차단 규칙**: `['AUDIT_NON_CLEAN', 'DILUTIVE_CB_BW', 'INSIDER_BUY', 'MAJOR_CONTRACT', 'MAX_SHAREHOLDER_CHANGE', 'REHAB_FILING', 'TREASURY_BURN']`
- 상세 표는 [backtest_summary.md](backtest_summary.md) 참조.
