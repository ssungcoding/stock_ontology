# 5개년 Point-in-Time 백테스트 리포트 (LIVE 모드)

- **생성 시각**: 2026-11-29 16:20 UTC
- **총 이벤트-종목 노출 행**: 21135행 (독립 원공시 `rcept_no` 단위 동일가중 집계, `[기재정정]` 중복 제외)
- **적용 규칙**: 수정주가 보정 · 거래정지/점하한가 `T+1` 체결 유예 · 왕복 비용 `0.50%` 차감 · 유효 독립 사건 `15건` 관문 · 규칙 확정(In-Sample: ~2024-06-30) / 성과 검증(Out-of-Sample: 2024-06-30 이후) 기간 분리

| 이벤트 코드 | 방향 | 학습 독립 사건(노출쌍) | 학습 20일 CAR(%) | 학습 순효과(% / %p) | 검증(OOS) 사건 | 검증(OOS) 순효과 | Go/No-Go |
|---|---|---:|---:|---:|---:|---:|---|
| `AUDIT_NON_CLEAN` | SELL_AVOID | 1건 (18쌍) | N/A (<15) | N/A (<15) | 0건 | - | **NO-GO (차단)** |
| `DILUTIVE_CB_BW` | SELL_AVOID | 4건 (61쌍) | N/A (<15) | N/A (<15) | 17건 | -8.48 | **NO-GO (차단)** |
| `INSIDER_BUY` | BUY_CANDIDATE | 0건 (0쌍) | N/A (<15) | N/A (<15) | 90건 | +3.37 | **NO-GO (차단)** |
| `MAJOR_CONTRACT` | BUY_CANDIDATE | 111건 (1171쌍) | +0.63 | +0.62 | 240건 | +0.69 | **GO (활성화)** |
| `MAX_SHAREHOLDER_CHANGE` | SELL_AVOID | 4건 (31쌍) | N/A (<15) | N/A (<15) | 8건 | -2.64 | **NO-GO (차단)** |
| `MERGER_SPLIT` | SELL_AVOID | 5건 (57쌍) | N/A (<15) | N/A (<15) | 31건 | -3.13 | **NO-GO (차단)** |
| `PAID_IN_CAPITAL` | SELL_AVOID | 25건 (390쌍) | -0.70 | -1.19 | 46건 | -5.66 | **NO-GO (차단)** |
| `TREASURY_BURN` | BUY_CANDIDATE | 12건 (173쌍) | N/A (<15) | N/A (<15) | 92건 | -0.82 | **NO-GO (차단)** |
