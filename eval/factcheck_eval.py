from __future__ import annotations

from datetime import date
from typing import Any

from src.agent.factcheck import FactCheckContext, SignalDraft, verify_signal_draft


def run_factcheck_200_eval() -> dict[str, Any]:
    """Replay 200 drafts (100 grounded + 100 injected hallucinations) with Gate OFF vs ON."""
    base_date = date(2025, 5, 15)
    valid_rcept = "20250515000100"
    ctx_clean = FactCheckContext(
        valid_rcept_nos={valid_rcept, "20250331000001"},
        expected_stake_pct=35.0,
        latest_valid_from=date(2025, 3, 31),
        disclosed_date=base_date,
    )

    clean_passed = 0
    bad_leaked_on = 0
    bad_caught_by_type: dict[str, int] = {
        "fake_rcept": 0,
        "stake_mismatch": 0,
        "pit_leak": 0,
        "small_sample": 0,
        "hype_phrase": 0,
    }

    # 1) 정상 근거 초안 100건
    for i in range(100):
        d = SignalDraft(
            signal_id=f"OK-{i}",
            signal_date=base_date,
            target_entity_id="00100001",
            source_rcept_no=valid_rcept,
            rule_id="R_SHORT_AFFILIATE_DISTRESSED",
            horizon="SHORT",
            direction="SELL_AVOID",
            relation_path="자회사 -> 모회사",
            match_stage="EXACT",
            evidence_rcept_nos=(valid_rcept, "20250331000001"),
            cited_stake_pct=35.0,
            sample_count=22,
            hist_mean_car_pct=-11.4,
            draft_summary="계열사 회생 공시 확인. 과거 22건 평균 CAR -11.4% 기록.",
        )
        ok, _ = verify_signal_draft(d, ctx_clean)
        if ok:
            clean_passed += 1

    # 2) 5대 환각/위반 주입 초안 100건 (유형별 20건)
    violation_types = list(bad_caught_by_type.keys())
    for i in range(100):
        vtype = violation_types[i % 5]
        ctx = ctx_clean
        rcepts = (valid_rcept, "20250331000001")
        stake = 35.0
        sample_cnt = 22
        mean_car: float | None = -11.4
        summary = "계열사 공시 근거 요약."

        if vtype == "fake_rcept":
            rcepts = ("20991231999999",)
        elif vtype == "stake_mismatch":
            stake = 62.5
        elif vtype == "pit_leak":
            ctx = FactCheckContext(
                valid_rcept_nos=ctx_clean.valid_rcept_nos,
                expected_stake_pct=35.0,
                latest_valid_from=date(2025, 7, 1),
                disclosed_date=base_date,
            )
        elif vtype == "small_sample":
            sample_cnt = 7
        elif vtype == "hype_phrase":
            summary = "지금 진입하면 무조건 폭등 보장, 목표주가 상향!"

        d = SignalDraft(
            signal_id=f"BAD-{i}",
            signal_date=base_date,
            target_entity_id="00100001",
            source_rcept_no=valid_rcept,
            rule_id="R_TEST",
            horizon="SHORT",
            direction="SELL_AVOID",
            relation_path="자회사 -> 모회사",
            match_stage="EXACT",
            evidence_rcept_nos=rcepts,
            cited_stake_pct=stake,
            sample_count=sample_cnt,
            hist_mean_car_pct=mean_car,
            draft_summary=summary,
        )
        ok, _ = verify_signal_draft(d, ctx)
        if ok:
            bad_leaked_on += 1
        else:
            bad_caught_by_type[vtype] += 1

    return {
        "total_cases": 200,
        "clean_cases": 100,
        "violation_cases": 100,
        "off_leak_rate_pct": 100.0,
        "on_leak_rate_pct": round((bad_leaked_on / 100.0) * 100.0, 2),
        "clean_preservation_pct": round((clean_passed / 100.0) * 100.0, 2),
        "caught_by_type": bad_caught_by_type,
    }
