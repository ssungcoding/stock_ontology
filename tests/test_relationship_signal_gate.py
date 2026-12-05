from datetime import date
from decimal import Decimal

from eval import relationship_signal_gate as gate
from src.backtest.monthly_data import MonthlyData, Quote


def test_matching_excludes_source_and_other_targets_and_counts_receipt_once(monkeypatch):
    entry, exit_day = date(2026, 6, 1), date(2026, 6, 11)
    prices = {"a": 12, "b": 11, "source": 20, "peer": 12}
    data = MonthlyData(
        universe=tuple(prices), company_names={}, index={entry: Decimal(100), exit_day: Decimal(100)},
        quotes={e: [Quote(day, Decimal(p), Decimal(p), True) for day, p in ((entry, 10), (exit_day, closing))]
                for e, closing in prices.items()},
    )
    monkeypatch.setattr(gate, "build_decision_input", lambda *args, **kwargs: {
        "market": [{"entity_id": e, "return_1m_pct": n} for n, e in enumerate(prices)],
        "ontology": {"industry": [{"entity_id": e, "induty_code": "1000"} for e in prices],
                     "linked_events": [], "company_summaries": []},
    })
    monkeypatch.setattr(gate, "_signals", lambda *args: [
        ("family", e, "source", "receipt", 1) for e in ("a", "b")
    ])
    outcome = gate.measure(data, (entry, exit_day), .25)
    assert outcome["families"]["family"] == {
        "events": 1, "mean_pct": -5.5, "median_pct": -5.5, "positive_events": 0,
    }


def test_gate_requires_both_historical_periods_to_pass():
    good = {"events": 10, "mean_pct": 2, "median_pct": 1}
    bad = {**good, "median_pct": -1}
    assert gate.select_families([{"families": {"sound": good, "fragile": good}},
                                 {"families": {"sound": good, "fragile": bad}}]) == ["sound"]


def test_source_receipt_does_not_cross_the_training_boundary():
    event = {"event_code": "DILUTIVE_CB_BW", "signal": "RISK", "relation": "모회사 지분 25%",
             "edge_evidence": ["edge"], "title": "전환사채권발행결정", "date": "2026-05-30",
             "receipt": "receipt", "source_entity_id": "parent", "target_entity_id": "target"}
    payload = {"ontology": {"linked_events": [event], "company_summaries": []}}
    assert gate._signals(payload, {}, date(2026, 6, 2), date(2026, 6, 1), date(2026, 6, 11)) == []


def test_contract_terms_are_evaluated_separately_from_the_full_notional():
    receipt = "contract"
    payload = {"ontology": {"linked_events": [], "company_summaries": [{
        "entity_id": "firm", "recent_3m_supply_orders": {
            "orders_to_annual_rev_pct": 45, "fresh_30d_eok": 3000, "total_eok": 3000, "evidence": [receipt],
        },
    }]}}
    contract = {"supplier_entity_id": "firm", "amount_krw": 300_000_000_000, "disclosed_from": "2026-06-02",
                "valid_from": "2026-06-04", "valid_to": "2036-06-04"}
    dates = (date(2026, 6, 3), date(2026, 6, 1), date(2026, 6, 11))
    assert [r[0] for r in gate._signals(payload, {receipt: contract}, *dates)] == ["MAJOR_CONTRACT:자체"]
    contract["valid_to"] = "2027-06-04"
    assert [r[0] for r in gate._signals(payload, {receipt: contract}, *dates)] == [
        "MAJOR_CONTRACT:자체", "MAJOR_CONTRACT:자체:개시·연환산충족",
    ]
