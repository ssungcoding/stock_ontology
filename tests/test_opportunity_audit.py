from datetime import date
from decimal import Decimal

from src.strategy.opportunity_audit import audit_opportunities, compare_at_cutoff
from src.strategy.market_data import MonthlyData, Quote


def test_weekend_cutoff_uses_previous_close_and_excludes_later_returns() -> None:
    result = {"initial_cash_krw": 100, "daily_nav": [
        {"trade_date": day, "asset_krw": {"ontology": nav}}
        for day, nav in [("2026-11-19", 97), ("2026-11-20", 95), ("2026-11-23", 110)]
    ]}
    snapshot = compare_at_cutoff(result, date(2026, 11, 21))
    assert snapshot["valuation_date"] == "2026-11-20"
    assert round(snapshot["comparison"]["ontology"]["return_pct"], 2) == -5
    assert round(snapshot["comparison"]["ontology"]["mdd_pct"], 2) == -5


def test_review_audit_values_both_orders_on_same_book_with_fees() -> None:
    execution, following = date(2026, 6, 1), date(2026, 6, 11)
    data = MonthlyData(
        universe=("a",), quotes={"a": [Quote(day, Decimal(price), Decimal(price), True)
                                      for day, price in ((execution, 10), (following, 13))]},
        company_names={"a": "A"}, index={},
    )
    order = {"entity_id": "a", "action": "BUY", "target_weight_pct": 50.0,
             "rationale": "검증용 주문", "cited_evidence": ["PRICE:a"]}
    result = {"fee_per_side_pct": 1, "position_cap_pct": 100, "universe": ["a"], "timeline": [{
        "execution_date": str(execution), "decision_date": str(execution), "pre_trade_asset_krw": {"ontology": 100},
        "agents": {"ontology": {
            "input": {"portfolio": {"cash_krw": 100, "positions": []}, "initial_decision": True,
                      "market_risk": {"max_stock_weight_pct": 100},
                      "market": [{"evidence": "PRICE:a"}], "recent_disclosures": []},
            "call": {"review_input": {"baseline_actions": []}, "accepted_edits": [order]},
            "evidence_validated_actions": [order],
            "fills": [{"entity_id": "a", "action": "BUY", "quantity": 5}],
        }},
    }, {"execution_date": str(following), "pre_trade_asset_krw": {"ontology": 114.5}, "agents": {}}]}
    audit = audit_opportunities(result, data)
    assert len(audit) == 1
    assert audit[0]["net_effect_krw"] == 14.5
    assert audit[0]["baseline_fills"] == []
    assert audit[0]["actual_fills"] == [("a", "BUY", 5)]
