from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

from ontology.validator import DisclosureEventNode, EquityHoldingNode, ExecutiveTenureEdge
from src.backtest.cash_matched_sim import _mock_selections, simulate_cash_matched
from src.backtest.monthly_data import MonthlyData, Quote, build_decision_input
from src.backtest.monthly_sim import (
    Action,
    ActionPlan,
    Portfolio,
    mock_plan,
    render_monthly_report,
    simulate_monthly,
    write_trade_csvs,
)


def _q(day: date, px: int, tradable: bool = True) -> Quote:
    return Quote(day, Decimal(px), Decimal(px), tradable)


def test_true_fractional_equal_weight_includes_high_priced_stocks_without_cash_drag() -> None:
    """1,000만 원 자본에 350만 원 초고가주가 있어도 equal_weight는 현금 0%로 전 종목 1/N 균등 배분."""
    d0, d1, d2 = date(2026, 5, 29), date(2026, 6, 1), date(2026, 7, 1)
    data = MonthlyData(
        universe=("CHEAP", "EXPENSIVE"),
        quotes={
            "CHEAP": [_q(d0, 100_000), _q(d1, 100_000), _q(d2, 100_000)],
            "EXPENSIVE": [_q(d0, 3_500_000), _q(d1, 3_500_000), _q(d2, 2_100_000)],  # -40%
        },
        index={d0: Decimal(1000), d1: Decimal(1000), d2: Decimal(1000)},
        company_names={"CHEAP": "저가주", "EXPENSIVE": "초고가주"},
    )
    res = simulate_monthly(
        data, mock_plan, Decimal("0.0025"), model="mock", mode="mock",
        decision_dates=(d1, d2), initial_cash=Decimal("10000000"),
    )
    ew_bench = res["timeline"][0]["benchmarks"]["equal_weight"]
    assert ew_bench["mode"] == "fractional_equal_weight"
    assert ew_bench["cash_krw"] == 0.0
    assert len(ew_bench["fills"]) == 2
    # 50% * 0% + 50% * (-40%) = -20%, 편도 0.25% 비용 반영 시 약 -20.20%
    assert -20.30 < res["comparison"]["equal_weight"]["return_pct"] < -20.10


def test_trend_drawdown_features_and_trailing_peak_have_zero_future_leakage() -> None:
    """MA20/3M고점낙폭/KOSPI상대강도 및 보유일수·고점대비낙폭이 as_of 이후 주가를 절대 참조하지 않음."""
    start = date(2026, 3, 1)
    days = [start + timedelta(days=i) for i in range(95)]
    # 60일간 상승 후 하락, as_of 이후(day 92+) 10배 폭등해도 as_of 피처에 누수 금지
    as_of = days[90]
    quotes = []
    idx = {}
    for i, d in enumerate(days):
        if i <= 60:
            px = 100_000 + i * 1_000  # peak 160,000 at i=60
        elif i <= 90:
            px = 160_000 - (i - 60) * 1_500  # 115,000 at i=90
        else:
            px = 999_000
        quotes.append(_q(d, px))
        idx[d] = Decimal(2500 + (i * 2 if i <= 90 else 9999))

    data = MonthlyData(universe=("A",), quotes={"A": quotes}, index=idx, company_names={"A": "알파"})
    p = Portfolio(cash=Decimal("2000000"))
    from src.backtest.monthly_sim import execute_fill

    execute_fill(p, "A", "BUY", 10, Decimal(100_000), Decimal("0.0025"), "test", trade_day=days[50])
    # as_of까지 일별 고점(160,000) 반영
    for d in days[50:91]:
        p.update_peaks(data.prices_on(d))
    snap = p.snapshot(data.prices_on(as_of), as_of=as_of)
    pos = snap["positions"][0]
    assert pos["holding_days"] == 40
    assert pos["drawdown_from_peak_pct"] == round((115_000 / 160_000 - 1) * 100, 2)

    payload = build_decision_input(data, as_of, snap, with_ontology=False, initial_decision=False, fee_pct=0.25)
    m = payload["market"][0]
    assert m["last_close_krw"] == 115_000
    assert m["ma20_gap_pct"] is not None and m["ma60_gap_pct"] is not None
    assert m["drawdown_from_3m_high_pct"] == round((115_000 / 160_000 - 1) * 100, 2)
    assert m["rel_1m_vs_kospi_pct"] is not None


def test_linked_events_blocks_fund_bridge_outside_director_and_boilerplate_disclosures() -> None:
    """벤처투자조합 2홉, 사외이사 겸직, IR 잡공시는 차단하고 실제 자회사->모회사 공시는 통과."""
    d0, as_of = date(2026, 4, 30), date(2026, 5, 31)
    data = MonthlyData(
        universe=("U1", "U2"),
        quotes={
            "U1": [_q(d0, 100_000), _q(as_of, 100_000)],
            "U2": [_q(d0, 100_000), _q(as_of, 100_000)],
        },
        index={d0: Decimal(2500), as_of: Decimal(2500)},
        company_names={"U1": "지주사", "U2": "타기업"},
        entity_directory={
            "U1": {"name": "지주사", "entity_type": "Company", "stock_code": "000001"},
            "U2": {"name": "타기업", "entity_type": "Company", "stock_code": "000002"},
            "FUND": {"name": "신성장투자조합1호", "entity_type": "UnlistedEntity", "stock_code": None},
            "SUB": {"name": "핵심자회사", "entity_type": "Company", "stock_code": "000003"},
        },
        filings=[
            {"receipt": "20260515000001", "entity_id": "U1", "published_on": date(2026, 5, 15), "title": "기업설명회(IR)개최(안내공시)", "company_name": "지주사", "stock_code": "000001"},
            {"receipt": "20260516000002", "entity_id": "U1", "published_on": date(2026, 5, 16), "title": "단일판매ㆍ공급계약체결", "company_name": "지주사", "stock_code": "000001"},
            {"receipt": "20260518000003", "entity_id": "U2", "published_on": date(2026, 5, 18), "title": "유상증자결정", "company_name": "타기업", "stock_code": "000002"},
            {"receipt": "20260520000004", "entity_id": "SUB", "published_on": date(2026, 5, 20), "title": "단일판매ㆍ공급계약체결", "company_name": "핵심자회사", "stock_code": "000003"},
        ],
        events=[
            DisclosureEventNode(rcept_no="20260518000003", entity_id="U2", event_code="PAID_IN_CAPITAL", disclosed_date=date(2026, 5, 18), report_nm="유상증자결정"),
            DisclosureEventNode(rcept_no="20260520000004", entity_id="SUB", event_code="MAJOR_CONTRACT", disclosed_date=date(2026, 5, 20), report_nm="단일판매ㆍ공급계약체결"),
        ],
        holdings=[
            # 진짜 자회사(SUB) -> 지주사(U1) 50%
            EquityHoldingNode(holding_id="H1", holder_entity_id="U1", target_entity_id="SUB", stake_pct=50.0, relation_type="SUB", rcept_no="20260331000001", match_stage="EXACT", valid_from=date(2026, 3, 31)),
            # 펀드 공동출자 가짜 연결 (FUND -> U1 & U2)
            EquityHoldingNode(holding_id="H2", holder_entity_id="FUND", target_entity_id="U1", stake_pct=45.0, relation_type="SUB", rcept_no="20260331000002", match_stage="UNLISTED_FALLBACK", valid_from=date(2026, 3, 31)),
            EquityHoldingNode(holding_id="H3", holder_entity_id="FUND", target_entity_id="U2", stake_pct=45.0, relation_type="SUB", rcept_no="20260331000003", match_stage="UNLISTED_FALLBACK", valid_from=date(2026, 3, 31)),
        ],
        tenures=[
            # 사외이사 겸직 노이즈 -> 차단되어야 함
            ExecutiveTenureEdge(person_key="a" * 64, entity_id="U1", role_title="사외이사", is_registered=True, rcept_no="20260331000010", valid_from=date(2026, 3, 31)),
            ExecutiveTenureEdge(person_key="a" * 64, entity_id="U2", role_title="사외이사", is_registered=True, rcept_no="20260331000011", valid_from=date(2026, 3, 31)),
        ],
    )
    payload = build_decision_input(data, as_of, {}, with_ontology=True, initial_decision=True, fee_pct=0.25)
    # 1) IR 잡공시는 제외되고 공급계약 공시만 남음
    assert [r["title"] for r in payload["recent_disclosures"] if r["entity_id"] == "U1"] == ["단일판매ㆍ공급계약체결"]
    # 2) 사외이사 겸직은 shared_executives에서 차단됨
    assert payload["ontology"]["shared_executives"]["facts"] == []
    # 3) linked_events에는 펀드/사외이사 경유 U2 이벤트는 차단되고, 진짜 자회사 SUB -> U1만 통과!
    le = payload["ontology"]["linked_events"]
    assert len(le) == 1
    assert le[0]["target_entity_id"] == "U1" and le[0]["source_entity_id"] == "SUB"


def test_cash_matched_5picks_and_trade_csv_and_zero_share_summary(tmp_path: Path) -> None:
    """5,000만 원 cash_mode=matched(5종목) 정상 작동 및 CSV·0주 매도 포함 리포트 생성 검증."""
    d0, d1, d2, d3 = date(2026, 5, 29), date(2026, 6, 1), date(2026, 7, 1), date(2026, 8, 3)
    ids = tuple(f"S{i}" for i in range(8))
    data = MonthlyData(
        universe=ids,
        quotes={e: [_q(d0, 100_000 + i * 50_000), _q(d1, 100_000 + i * 50_000), _q(d2, 110_000 + i * 50_000), _q(d3, 120_000 + i * 50_000)] for i, e in enumerate(ids)},
        index={d0: Decimal(2500), d1: Decimal(2500), d2: Decimal(2600), d3: Decimal(2700)},
        company_names={e: f"종목{i}" for i, e in enumerate(ids)},
    )
    # 1) cash_matched 5종목, 5,000만 원, 현금 20%
    cm = simulate_cash_matched(
        data, _mock_selections, Decimal("0.0025"), model="mock", mode="mock",
        decision_dates=(d1, d2, d3), initial_cash=Decimal("50000000"),
        target_cash=Decimal("0.20"), pick_count=5,
    )
    assert cm["max_rebalance_cash_gap_pp"] < 0.5
    assert cm["max_rebalance_cash_target_error_pp"] < 1.0

    # 2) 자유 운용에서 1회 매수 후 2회 전량매도(0주) -> 리포트 총손익표 & CSV 검증
    def buy_then_sell(payload: dict) -> tuple[ActionPlan, dict]:
        if payload["initial_decision"]:
            return ActionPlan(actions=[
                Action(entity_id="S0", action="BUY", target_weight_pct=20, rationale="매수", cited_evidence=["PRICE:S0"]),
                Action(entity_id="S1", action="BUY", target_weight_pct=20, rationale="매수", cited_evidence=["PRICE:S1"]),
            ]), {"model": "mock"}
        return ActionPlan(actions=[
            Action(entity_id="S0", action="SELL", target_weight_pct=0, rationale="전량매도", cited_evidence=["PRICE:S0"]),
        ]), {"model": "mock"}

    free = simulate_monthly(
        data, buy_then_sell, Decimal("0.0025"), model="mock", mode="mock",
        decision_dates=(d1, d2, d3), initial_cash=Decimal("50000000"),
    )
    md = render_monthly_report(free)
    assert "전체 거래 종목 손익 요약" in md
    assert "0주 (" in md  # 전량 매도된 S0가 0주로 포함되어야 함
    csvs = write_trade_csvs(free, tmp_path, "test_run")
    assert csvs["ontology"].exists() and csvs["no_ontology"].exists()
    text = csvs["ontology"].read_text(encoding="utf-8-sig")
    assert "종목0" in text and "최종보유(" in text
