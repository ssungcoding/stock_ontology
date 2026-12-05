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
            EquityHoldingNode(holding_id="H4", holder_entity_id="U1", target_entity_id="U2", stake_pct=55.0, relation_type="SUB", rcept_no="20260331000004", match_stage="MANUAL_REVIEW", valid_from=date(2026, 3, 31)),
            EquityHoldingNode(holding_id="H5", holder_entity_id="SUB", target_entity_id="U2", stake_pct=55.0, relation_type="SUB", rcept_no="20260331000005", match_stage="MANUAL_REVIEW", valid_from=date(2026, 3, 31)),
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
    assert {ref for fact in payload["ontology"]["equity"]["facts"] for ref in fact["evidence"]}.isdisjoint(
        {"20260331000004", "20260331000005"}
    )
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


def test_v4_balanced_summaries_order_materiality_affiliate_momentum_and_top5_fidelity() -> None:
    """v4: 전 종목 균형 요약, 연매출 대비 수주 필터, 계열사 모멘텀, linked_events 시그널, K=5 Top-5 순위 보존 검증."""
    d0, as_of, d1, d2 = date(2026, 4, 30), date(2026, 5, 31), date(2026, 6, 1), date(2026, 7, 1)
    ids = ("FIN1", "ORD_BIG", "ORD_TINY", "AFF1", "DEF1", "EXTRA1")
    pxs = {"FIN1": 100_000, "ORD_BIG": 50_000, "ORD_TINY": 80_000, "AFF1": 120_000, "DEF1": 2_000_000, "EXTRA1": 30_000}
    data = MonthlyData(
        universe=ids,
        quotes={
            e: [
                _q(d0, int(px * (0.9 if e == "AFF1" else 1.0))),
                _q(as_of, px),
                _q(d1, px),
                _q(d2, int(px * 1.05)),
            ]
            for e, px in pxs.items()
        },
        index={d0: Decimal(2500), as_of: Decimal(2500), d1: Decimal(2500), d2: Decimal(2600)},
        company_names={e: e for e in ids},
        holdings=[
            EquityHoldingNode(holding_id="H1", holder_entity_id="FIN1", target_entity_id="AFF1", stake_pct=35.0, relation_type="SUB", rcept_no="20260331000001", match_stage="EXACT", valid_from=date(2026, 3, 31)),
        ],
        filings=[
            {"receipt": "20260515000001", "entity_id": "AFF1", "published_on": date(2026, 5, 15), "title": "주요사항보고서(전환사채권발행결정)", "company_name": "AFF1", "stock_code": "000004"},
            {"receipt": "20260520000002", "entity_id": "AFF1", "published_on": date(2026, 5, 20), "title": "[기재정정]주요사항보고서(전환사채권발행결정)", "company_name": "AFF1", "stock_code": "000004"},
        ],
        industries=[{"entity_id": e, "observed_on": None, "induty_code": "64100", "industry_name": "금융"} for e in ids],
        financials=[
            {"entity_id": "ORD_BIG", "bsns_year": 2025, "reprt_code": "11011", "period_label": "2025-연간(4Q)", "fs_div": "CFS", "rcept_no": "20260320000001", "disclosed_date": "2026-03-20", "revenue_krw": 1_000_000_000_000},
            {"entity_id": "ORD_TINY", "bsns_year": 2025, "reprt_code": "11011", "period_label": "2025-연간(4Q)", "fs_div": "CFS", "rcept_no": "20260320000002", "disclosed_date": "2026-03-20", "revenue_krw": 10_000_000_000_000},
        ],
        supply_orders=[
            {"contract_key": "BIG", "rcept_no": "20260520000010", "supplier_entity_id": "ORD_BIG", "supplier_name": "ORD_BIG", "buyer_name": "해외", "item": "플랜트", "amount_krw": 300_000_000_000, "disclosed_from": "2026-05-20", "disclosed_to": None},
            {"contract_key": "TINY", "rcept_no": "20260520000011", "supplier_entity_id": "ORD_TINY", "supplier_name": "ORD_TINY", "buyer_name": "국내", "item": "소액", "amount_krw": 200_000_000_000, "disclosed_from": "2026-05-20", "disclosed_to": None},
        ],
    )
    payload = build_decision_input(data, as_of, {}, with_ontology=True, initial_decision=True, fee_pct=0.25, include_financials=True)
    cs_map = {x["entity_id"]: x for x in payload["ontology"]["company_summaries"]}
    # 1) 전 종목(6/6) 포함 (비수주 금융주 FIN1 포함) + 계열사 모멘텀 + 업종 상대강도 존재
    assert set(cs_map) == set(ids)
    assert cs_map["FIN1"]["affiliate_peer_1m_ret_pct"] is not None
    assert cs_map["FIN1"]["rel_vs_sector_1m_pct"] is not None
    assert cs_map["FIN1"]["linked_risk_events"] == 1
    # 2) 연매출 30% 수주는 포함(비율·신규금액 기재), 연매출 2% 소규모 수주는 제외
    assert cs_map["ORD_BIG"]["recent_3m_supply_orders"]["orders_to_annual_rev_pct"] == 30.0
    assert cs_map["ORD_BIG"]["recent_3m_supply_orders"]["fresh_30d_eok"] == 3000.0
    assert "recent_3m_supply_orders" not in cs_map["ORD_TINY"]
    # 3) 기재정정 중복 제거(2건->1건) + RISK 태깅
    le = payload["ontology"]["linked_events"]
    assert len(le) == 1 and le[0]["signal"] == "RISK" and le[0]["receipt"] == "20260520000002"
    # 4) K=5 현금통제 시 200만 원 초고가주(DEF1)가 Top-5에 있어도 순위(rank_cost=10) 훼손 없이 체결
    from src.backtest.cash_matched_sim import Selection, SelectionPlan

    def top5_planner(p: dict) -> tuple[SelectionPlan, dict]:
        return SelectionPlan(selections=[
            Selection(entity_id=e, rationale="test", cited_evidence=[f"PRICE:{e}"]) for e in ids
        ]), {"model": "mock"}

    cm = simulate_cash_matched(
        data, top5_planner, Decimal("0.0025"), model="mock", mode="mock",
        decision_dates=(d1, d2), initial_cash=Decimal("50000000"),
        target_cash=Decimal("0.20"), pick_count=5,
    )
    assert cm["exact_topk_rounds"] == {"ontology": 1, "no_ontology": 1}
    assert cm["max_rebalance_cash_gap_pp"] <= 0.5
    assert "kospi" in cm["comparison"] and "equal_weight" in cm["comparison"]

    # 5) 2단계 온톨로지 리랭커: RISK 연결 악재가 있는 FIN1을 1위에서 강등하고 무결한 EXTRA1을 승격
    from src.backtest.cash_matched_sim import _mock_rerank

    cm_rr = simulate_cash_matched(
        data, top5_planner, Decimal("0.0025"), model="mock", mode="mock",
        decision_dates=(d1, d2), initial_cash=Decimal("50000000"),
        target_cash=Decimal("0.20"), pick_count=5, rerank_planner=_mock_rerank,
    )
    assert cm_rr["ontology_rerank"] is True
    ont_held = {p["entity_id"] for p in cm_rr["timeline"][0]["agents"]["ontology"]["portfolio"]["positions"]}
    no_held = {p["entity_id"] for p in cm_rr["timeline"][0]["agents"]["no_ontology"]["portfolio"]["positions"]}
    assert "FIN1" in no_held and "FIN1" not in ont_held and "EXTRA1" in ont_held
