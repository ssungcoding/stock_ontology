# 5개년 Point-in-Time 백테스트 리포트 (LIVE 모드)

- **생성 시각**: 2026-11-29 12:54 UTC
- **총 이벤트-종목 노출 행**: 3087행 (독립 원공시 `rcept_no` 단위 동일가중 집계, `[기재정정]` 중복 제외)
- **적용 규칙**: 수정주가 보정 · 거래정지/점하한가 `T+1` 체결 유예 · 왕복 비용 `0.50%` 차감 · 유효 독립 사건 `15건` 관문 · 규칙 확정(In-Sample: ~2024-06-30) / 성과 검증(Out-of-Sample: 2024-06-30 이후) 기간 분리

| 이벤트 코드 | 방향 | 학습 독립 사건(노출쌍) | 학습 20일 CAR(%) | 학습 순효과(% / %p) | 검증(OOS) 사건 | 검증(OOS) 순효과 | Go/No-Go |
|---|---|---:|---:|---:|---:|---:|---|
| `AUDIT_NON_CLEAN` | SELL_AVOID | 1건 (1쌍) | N/A (<15) | N/A (<15) | 2건 | N/A (<5) | **NO-GO (차단)** |
| `DILUTIVE_CB_BW` | SELL_AVOID | 5건 (16쌍) | N/A (<15) | N/A (<15) | 9건 | -5.97 | **NO-GO (차단)** |
| `INSIDER_BUY` | BUY_CANDIDATE | 0건 (0쌍) | N/A (<15) | N/A (<15) | 37건 | +3.00 | **NO-GO (차단)** |
| `MAJOR_CONTRACT` | BUY_CANDIDATE | 35건 (121쌍) | -4.07 | -5.08 | 75건 | +0.50 | **NO-GO (차단)** |
| `MAX_SHAREHOLDER_CHANGE` | SELL_AVOID | 3건 (6쌍) | N/A (<15) | N/A (<15) | 3건 | N/A (<5) | **NO-GO (차단)** |
| `MERGER_SPLIT` | SELL_AVOID | 15건 (47쌍) | -5.23 | +5.27 | 31건 | +5.68 | **GO (활성화)** |
| `PAID_IN_CAPITAL` | SELL_AVOID | 23건 (98쌍) | -3.03 | +1.63 | 46건 | -2.01 | **GO (활성화)** |
| `REHAB_FILING` | SELL_AVOID | 10건 (19쌍) | N/A (<15) | N/A (<15) | 4건 | N/A (<5) | **NO-GO (차단)** |
| `TREASURY_BURN` | BUY_CANDIDATE | 7건 (36쌍) | N/A (<15) | N/A (<15) | 35건 | -2.68 | **NO-GO (차단)** |
