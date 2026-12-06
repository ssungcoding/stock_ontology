from datetime import date
from decimal import Decimal

from ontology.validator import CreditContractNode, EquityHoldingNode
from src.strategy.market_data import MonthlyData, Quote
from src.strategy.ontology_context import build_decision_input
from src.strategy.portfolio_sim import (
    Action,
    ActionPlan,
    MarketRiskPlan,
    Portfolio,
    Position,
    _audit_evidence,
    mock_plan,
    rebalance,
    simulate_monthly,
    render_relation_facts,
)


def _quote(day, price=100_000, tradable=True):
    return Quote(day, Decimal(price), Decimal(price), tradable)


def _action(entity, side, weight):
    return Action(entity_id=entity, action=side, target_weight_pct=weight, rationale="검증", cited_evidence=[])


def _filing(receipt, published_on, title):
    return {
        "receipt": receipt, "published_on": published_on, "entity_id": "a",
        "title": title, "company_name": "회사 A", "stock_code": "000001",
    }


def test_order_evidence_must_belong_to_the_stock_or_its_linked_event():
    payload = {
        "market": [{"evidence": "PRICE:a"}, {"evidence": "PRICE:b"}, {"evidence": "PRICE:c"}],
        "recent_disclosures": [{"entity_id": "c", "receipt": "issuer_filing"}],
        "ontology": {"linked_events": [{"target_entity_id": "b", "receipt": "issuer_filing", "edge_evidence": ["edge"]}]},
    }
    actions = [
        _action("a", "BUY", 5).model_copy(update={"cited_evidence": ["issuer_filing", "PRICE:b"]}),
        _action("b", "BUY", 5).model_copy(update={"cited_evidence": ["issuer_filing", "edge", "PRICE:c"]}),
    ]
    accepted, flags = _audit_evidence(ActionPlan(actions=actions), payload)
    assert [(a.entity_id, a.cited_evidence) for a in accepted] == [("b", ["issuer_filing", "edge"])]
    assert {(f["entity_id"], f["reason"]) for f in flags} == {
        ("a", "unrelated_evidence"), ("a", "no_verified_evidence"), ("b", "unrelated_evidence"),
    }


def test_cutoff_excludes_future_prices_filings_relations_and_industry():
    old, as_of, next_day = date(2026, 4, 30), date(2026, 5, 31), date(2026, 6, 1)
    generated_later = "20260601000001"
    holding = EquityHoldingNode(
        holding_id="a", holder_entity_id="a", target_entity_id="b", stake_pct=10, relation_type="STAKE",
        rcept_no=generated_later, match_stage="EXACT", valid_from=old,
    )
    guarantee = CreditContractNode(
        contract_id="c", contract_key="c", contract_type="DEBT_GUARANTEE",
        provider_entity_id="b", counterparty_entity_id="a", amount_krw=80_000_000,
        valid_from=old, disclosed_from=next_day, rcept_no=generated_later, filing_corp_id="b", match_stage="EXACT",
    )
    data = MonthlyData(
        universe=("a",), quotes={"a": [_quote(old, 100), _quote(as_of, 120), _quote(next_day, 999)]},
        index={old: Decimal(100), as_of: Decimal(110), next_day: Decimal(200)}, company_names={},
        filings=[
            _filing("20260430000001", old, "지난달"),
            _filing("20260531000001", as_of, "공개된 공시"),
            _filing(generated_later, next_day, "미래 공시"),
        ],
        holdings=[holding], credit=[guarantee],
        industries=[{"entity_id": "a", "observed_on": next_day, "induty_code": "99999"}],
    )
    payload = build_decision_input(data, as_of, {}, with_ontology=True, initial_decision=True, fee_pct=.25)
    assert payload["market"][0]["last_close_krw"] == 120
    assert payload["market"][0]["return_1m_pct"] == 20
    assert [item["title"] for item in payload["recent_disclosures"]] == ["공개된 공시"]
    assert payload["ontology"]["equity"]["facts"] == []
    assert payload["ontology"]["debt_guarantees"]["facts"] == []
    assert payload["ontology"]["industry"] == [{"entity_id": "a", "induty_code": None}]
    simple = build_decision_input(data, as_of, {}, with_ontology=False, initial_decision=True, fee_pct=.25)
    assert simple == {key: value for key, value in payload.items() if key != "ontology"}


def test_initial_sell_forbidden_and_unknown_order_rejected():
    today = date(2026, 6, 1)
    portfolio = Portfolio()
    fills, flags = rebalance(
        portfolio, [_action("a", "SELL", 0), _action("outside", "BUY", 20)],
        {"a": _quote(today)}, today, {"a"}, Decimal(".0025"), initial=True,
    )
    assert fills == []
    assert {item["reason"] for item in flags} == {"initial_sell_forbidden", "unknown_entity"}
    assert portfolio.cash == Decimal(10_000_000)


def test_halt_or_missing_session_quote_blocks_buys_and_sells():
    today, yesterday = date(2026, 7, 1), date(2026, 6, 30)
    book = Portfolio(Decimal(1_000_000), {"a": Position(1, Decimal(100_000))})
    fills, flags = rebalance(
        book, [_action("a", "SELL", 0), _action("b", "BUY", 20), _action("c", "BUY", 10)],
        {"a": _quote(today, tradable=False), "b": _quote(today, tradable=False), "c": _quote(yesterday)},
        today, {"a", "b", "c"}, Decimal(".0025"),
    )
    assert fills == []
    assert [flag["reason"] for flag in flags] == ["sell_not_tradable", "buy_not_tradable", "buy_not_tradable"]
    assert book.positions["a"].quantity == 1


def test_cash_integer_quantity_weight_caps_and_both_fee_sides():
    today = date(2026, 6, 1)
    fee = Decimal(".0025")
    portfolio = Portfolio(Decimal(1_000_000))
    quotes = {entity: _quote(today, 60_000) for entity in "abcd"}
    fills, flags = rebalance(
        portfolio, [_action(entity, "BUY", 110 if entity == "a" else 30) for entity in "abcd"],
        quotes, today, set("abcd"), fee, initial=True,
    )
    assert {flag["reason"] for flag in flags} == {"target_weight_clamped"}
    assert [fill["quantity"] for fill in fills] == [4] * 4
    assert all(fill["fee_krw"] == 600 for fill in fills)
    assert portfolio.cash == Decimal(37_600)
    assert all(position.quantity * 60_000 <= portfolio.equity(quotes) * Decimal(".30")
               for position in portfolio.positions.values())
    next_day = date(2026, 7, 1)
    quotes = {entity: _quote(next_day, 70_000 if entity == "a" else 60_000) for entity in "abcd"}
    fills, _ = rebalance(portfolio, [_action("a", "SELL", 0)], quotes, next_day, set("abcd"), fee)
    assert fills[0]["quantity"] == 4 and fills[0]["fee_krw"] == 700
    assert fills[0]["realized_pnl_krw"] == 38_700
    assert portfolio.cash == Decimal(316_900)


def test_cash_rations_buys_and_final_step_has_no_calls():
    prior = date(2026, 5, 29)
    sessions = [date(2026, 6, 1), date(2026, 7, 1), date(2026, 8, 3),
                date(2026, 9, 1), date(2026, 10, 1), date(2026, 11, 2)]
    ids = tuple("abcde")
    book = Portfolio()
    quotes = {entity: _quote(sessions[0]) for entity in ids}
    fills, flags = rebalance(book, [_action(entity, "BUY", 30) for entity in ids], quotes, sessions[0],
                             set(ids), Decimal(".0025"), initial=True)
    assert sum(fill["quantity"] for fill in fills) == 95
    assert book.cash >= 0 and all(flag["reason"] == "cash_limited" for flag in flags)

    data = MonthlyData(
        universe=ids, quotes={entity: [_quote(prior), *[_quote(day) for day in sessions]] for entity in ids},
        index={prior: Decimal(1000), **{day: Decimal(1000) for day in sessions}}, company_names={},
    )
    result = simulate_monthly(data, mock_plan, Decimal(".0025"), model="mock", mode="mock")
    assert sum(len(step["agents"]) for step in result["timeline"]) == 10
    assert result["timeline"][-1]["agents"] == {}
    assert result["timeline"][2]["as_of"] == "2026-07-31"
    assert result["timeline"][2]["execution_date"] == "2026-08-03"
    assert result["final_valuation_date"] == "2026-11-02"


def test_free_cash_checks_market_budget_before_company_selection_and_at_fill():
    prior, start, second, final = (date(2026, 6, day) for day in (1, 2, 4, 5))
    data = MonthlyData(
        universe=("a", "b"), company_names={},
        quotes={
            "a": [_quote(prior), _quote(start), _quote(second, 200_000), _quote(final, 200_000)],
            "b": [_quote(day) for day in (prior, start, second, final)],
        },
        index={day: Decimal(1000) for day in (prior, start, second, final)},
    )

    market_dates = []

    def market_risk(payload):
        assert set(payload) == {"as_of", "next_decision_date", "benchmark_context"}
        assert payload["benchmark_context"]["kospi_date"] <= payload["as_of"]
        assert payload["next_decision_date"] > payload["as_of"]
        market_dates.append(payload["as_of"])
        return MarketRiskPlan(max_stock_weight_pct=25, rationale="시장 위험"), {"response_id": payload["as_of"]}

    def decide(payload):
        assert payload["market_risk"]["max_stock_weight_pct"] == 25
        entities = ("a", "b") if payload["initial_decision"] else ("b",)
        weight = 20
        if payload["initial_decision"] and "relation_facts" in payload:
            entities = ("a",)
            weight = 17
        actions = [Action(entity_id=e, action="BUY", target_weight_pct=weight,
                          rationale="종목 호재", cited_evidence=[f"PRICE:{e}"]) for e in entities]
        return ActionPlan(actions=actions), {"model": "mock"}

    result = simulate_monthly(data, decide, Decimal(".0025"), model="mock", mode="mock",
                              decision_dates=(start, second, final), market_risk_planner=market_risk,
                              include_relation_text=True)
    assert result["shared_market_risk"]
    assert market_dates == ["2026-06-01", "2026-06-03"]
    for step in result["timeline"][:-1]:
        agents = step["agents"]
        assert {a["market_risk_call"]["response_id"] for a in agents.values()} == {step["as_of"]}
        assert "ontology" not in agents["relation_text"]["input"]
        assert "relation_facts" not in agents["no_ontology"]["input"]
        assert agents["relation_text"]["input"]["relation_facts"] == render_relation_facts(agents["ontology"]["input"]["ontology"])
    for arm in ("ontology", "no_ontology", "relation_text"):
        entry, drift = (s["agents"][arm] for s in result["timeline"][:-1])
        book = entry["portfolio_after_trade"]
        assert 0 < sum(p["market_value_krw"] for p in book["positions"]) <= .25 * book["asset_krw"]
        expected = set() if arm == "relation_text" else {"market_exposure_limited"}
        assert {a["reason"] for a in entry["adjustments"]} == expected
        assert drift["fills"] == []
        assert [a["reason"] for a in drift["adjustments"]] == ["market_exposure_limited"]
    assert result["timeline"][-1]["agents"] == {}
    first_agents = result["timeline"][0]["agents"]
    assert first_agents["relation_text"]["portfolio_after_trade"]["cash_krw"] > first_agents["ontology"]["portfolio_after_trade"]["cash_krw"]


def test_config_schedule_dates_and_financials_pit_cutoff() -> None:
    """YAML 리밸런싱 주기(월 1·2·3회) 생성 및 제출일 기준 재무제표 미래 누수 차단 검증."""
    from src.strategy.portfolio_sim import generate_decision_dates
    from src.strategy.ontology_context import known_evidence

    d1 = generate_decision_dates(date(2025, 11, 1), date(2026, 11, 1), [1])
    d2 = generate_decision_dates(date(2025, 11, 1), date(2026, 11, 1), [1, 15])
    d3 = generate_decision_dates(date(2025, 11, 1), date(2026, 11, 1), [1, 11, 21])
    assert len(d1) == 13 and d1[0] == date(2025, 11, 1) and d1[-1] == date(2026, 11, 1)
    assert len(d2) == 25 and d2[1] == date(2025, 11, 15) and d2[-1] == date(2026, 11, 1)
    assert len(d3) == 37 and d3[2] == date(2025, 11, 21) and d3[-1] == date(2026, 11, 1)

    data = MonthlyData(
        universe=("A",),
        quotes={"A": [Quote(date(2025, 10, 31), Decimal("10000"), Decimal("10000"), True)]},
        index={date(2025, 10, 31): Decimal("2500")},
        company_names={"A": "알파"},
        financials=[
            {
                "entity_id": "A", "bsns_year": 2025, "reprt_code": "11012", "period_label": "2025-2Q(반기)",
                "fs_div": "CFS", "rcept_no": "20250814000001", "disclosed_date": "2025-08-14",
                "revenue_krw": 1_000_000_000_000, "operating_income_krw": 100_000_000_000,
                "net_income_krw": 80_000_000_000, "equity_krw": 500_000_000_000,
                "debt_ratio_pct": 50.0, "op_margin_pct": 10.0,
            },
            {
                "entity_id": "A", "bsns_year": 2025, "reprt_code": "11014", "period_label": "2025-3Q",
                "fs_div": "CFS", "rcept_no": "20251114000002", "disclosed_date": "2025-11-14",
                "revenue_krw": 1_500_000_000_000, "operating_income_krw": 200_000_000_000,
                "net_income_krw": 150_000_000_000, "equity_krw": 550_000_000_000,
                "debt_ratio_pct": 45.0, "op_margin_pct": 13.33,
            },
        ],
    )
    payload = build_decision_input(
        data, date(2025, 10, 31), {}, with_ontology=False, initial_decision=True, fee_pct=0.25, include_financials=True,
    )
    # 2025-11-14 제출된 3Q 보고서는 2025-10-31 컷오프에서 절대 보이면 안 됨!
    assert len(payload["financials"]) == 1
    assert payload["financials"][0]["receipt"] == "20250814000001"
    assert "20250814000001" in known_evidence(payload)
    assert "20251114000002" not in known_evidence(payload)

