from datetime import date, timedelta
from decimal import Decimal
import json
from math import prod
from types import SimpleNamespace

import pandas as pd
import pytest

from eval.paired_holdings import Answer, cases, joint_edges, score
from ontology.validator import EntityNode, EquityHoldingNode
from src.agent.mcp_client import build_multihop_exposure_cypher
from src.graph.neo4j_sync import InMemoryGraphStore
from src.strategy.market_data import MonthlyData, Quote
from src.strategy.ontology_context import build_decision_input
from src.strategy.portfolio_sim import Action, ActionPlan, mock_plan, simulate_monthly
from src.strategy.reporting import render_monthly_report, write_trade_csvs
from src.strategy.sim_analytics import discover_simulations, export_simulation_csv_bytes, load_simulation_detail
from src.strategy.web_gpt import ask_web


def market():
    days = [date(2026, 5, 29) + timedelta(days=i) for i in range(5)]
    ids = ("a", "b", "c")
    data = MonthlyData(
        universe=ids, company_names={e: e.upper() for e in ids},
        quotes={e: [Quote(d, Decimal(100 + i), Decimal(100 + i), True) for i, d in enumerate(days)]
                for e in ids},
        index={d: Decimal(1000) for d in days},
        filings=[{"receipt": "20260529000001", "entity_id": "b", "title": "전환사채권발행결정",
                  "published_on": days[0], "company_name": "B", "stock_code": "000005"}],
        holdings=[EquityHoldingNode(holding_id="equity", holder_entity_id="a", target_entity_id="b",
                      stake_pct=25, relation_type="STAKE", rcept_no="20260501000001",
                      match_stage="EXACT", valid_from=date(2026, 5, 1))],
    )
    return data, days


def test_only_task_and_own_ledger_go_to_plain_gpt_and_costs_compound():
    data, days = market()

    def decide(payload):
        plan, meta = mock_plan(payload)
        if "ontology" in payload:
            plan.actions.clear()
        return plan, meta

    result = simulate_monthly(data, decide, Decimal("0.0025"), model="mock", mode="mock",
                              decision_dates=tuple(days[1:]))
    assert set(result["comparison"]) == {"ontology", "no_ontology"}
    assert all(set(r["asset_krw"]) == set(result["comparison"]) for r in result["daily_nav"])
    for i, step in enumerate(result["timeline"][:-1]):
        assert set(step["agents"]) == set(result["comparison"])
        plain = step["agents"]["no_ontology"]["input"]
        graph = step["agents"]["ontology"]["input"]
        assert set(plain) == {"as_of", "next_decision_date", "initial_decision", "fee_per_side_pct",
                              "single_stock_limit_pct", "universe", "portfolio"}
        assert all(set(stock) == {"entity_id", "name"} for stock in plain["universe"])
        assert set(plain["portfolio"]) == {"cash_krw", "positions"}
        assert all(set(p) == {"entity_id", "quantity"} for p in plain["portfolio"]["positions"])
        assert "전환사채" not in json.dumps(plain, ensure_ascii=False)
        assert graph["ontology"]["linked_events"][0]["receipt"] == "20260529000001"
        assert set(graph) == set(plain) | {"ontology"}
        assert "company_summaries" not in graph["ontology"]
        assert not graph["portfolio"]["positions"]
        assert bool(plain["portfolio"]["positions"]) == bool(i)
    for arm, row in result["comparison"].items():
        growth = prod(1 + t["period_return_pct"][arm] / 100 for t in result["timeline"][:-1])
        assert growth * row["initial_krw"] == pytest.approx(row["final_krw"])
    report = render_monthly_report(result)
    assert "일반 GPT" in report and "온톨로지 GPT" in report and "모의 체결" in report


def test_catalog_csv_and_details_reject_obsolete_or_mock_results(tmp_path):
    data, days = market()
    raw = simulate_monthly(data, mock_plan, Decimal(".0025"), model="mock", mode="mock",
                           decision_dates=tuple(days[1:]))
    runs = tmp_path / "simulations"
    runs.mkdir()
    for label, body in {
        "old": {**raw, "mode": "live", "protocol": "old"},
        "extra": {**raw, "mode": "live", "comparison": {**raw["comparison"], "extra": {}}},
        "mock": raw,
    }.items():
        (runs / f"{label}.json").write_text(json.dumps(body))
        assert load_simulation_detail(tmp_path, label) is None
        assert export_simulation_csv_bytes(tmp_path, label, "ontology") is None
    assert not discover_simulations(tmp_path)
    for t in raw["timeline"][:-1]:
        for arm, agent in t["agents"].items():
            agent["call"].update(response_id=t["as_of"] + arm, searches=[{"type": "search"}])
    raw["mode"] = "live"
    (runs / "current.json").write_text(json.dumps(raw))
    assert [r["sim_id"] for r in discover_simulations(tmp_path)] == ["current"]
    result = load_simulation_detail(tmp_path, "current")
    assert len(result["arm_cards"]) == 2
    assert set(result["daily_series"][0]) == {"date", "ontology", "no_ontology"}
    assert export_simulation_csv_bytes(tmp_path, "current", "extra") is None
    assert load_simulation_detail(tmp_path, "../current") is None
    for arm, path in write_trade_csvs(raw, tmp_path, "current").items():
        assert path.read_bytes() == export_simulation_csv_bytes(tmp_path, "current", arm)


def test_web_call_has_one_tool_no_other_context_and_requires_search_urls():
    seen = {}
    output = []
    def create(**kwargs):
        seen.update(kwargs)
        return SimpleNamespace(id="resp", model="same", created_at=123, status="completed", output=output,
                               output_text='{"actions":[]}', usage=None)
    client = SimpleNamespace(responses=SimpleNamespace(create=create))
    with pytest.raises(RuntimeError, match="웹 검색 검증 실패"):
        ask_web(client, "same", "instruction", {"question": "A"}, ActionPlan)
    output.append(SimpleNamespace(type="web_search_call", status="completed", action=SimpleNamespace(
        model_dump=lambda **kw: {"type": "search", "sources": [{"url": None}, {"url": "https://example.org"}]})))
    _, log = ask_web(client, "same", "instruction", {"question": "A"}, ActionPlan)
    assert log["urls"] == ["https://example.org"]
    assert seen["tools"] == [{"type": "web_search"}] and seen["tool_choice"] == "required"
    assert seen["max_tool_calls"] == 3 and not seen["store"]
    assert "previous_response_id" not in seen and "conversation" not in seen
    assert json.loads(seen["input"]) == {"question": "A"}


def test_reject_unseen_url_and_other_arms_receipt():
    data, days = market()

    def decide(payload):
        return ActionPlan(actions=[Action(entity_id="a", action="BUY", target_weight_pct=20,
                                 rationale="evidence", cited_evidence=["https://unknown", "20260501000001"])]), {
            "urls": ["https://example.org"]}
    result = simulate_monthly(data, decide, Decimal(".0025"), model="mock", mode="mock",
                              decision_dates=tuple(days[1:3]))
    agents = result["timeline"][0]["agents"]
    assert not agents["no_ontology"]["fills"]
    assert agents["ontology"]["fills"]
    assert agents["ontology"]["evidence_validated_actions"][0]["cited_evidence"] == ["20260501000001"]


@pytest.mark.parametrize("title", ["단일판매ㆍ공급계약해지", "[기재정정]단일판매ㆍ공급계약체결",
                                   "단일판매ㆍ공급계약철회", "단일판매ㆍ공급계약체결취소"])
def test_linked_termination_and_revision_are_not_new_positive_orders(title):
    data, days = market()
    data.filings[0]["title"] = title
    graph = build_decision_input(data, days[0])["ontology"]
    assert graph["linked_events"][0]["signal"] == "NEUTRAL"
    assert graph["linked_events"][0]["relation"] == "피출자사 지분 25%"
    assert not graph["company_summaries"][0].get("linked_positive_events")


def test_manual_relationship_not_a_live_path():
    data, days = market()
    data.holdings[0] = data.holdings[0].model_copy(update={"match_stage": "MANUAL_REVIEW"})
    graph = InMemoryGraphStore()
    graph.sync_all([EntityNode(entity_id=e, entity_name=e, entity_type="Company") for e in data.universe],
                   [], data.holdings, [], [])
    assert not graph.query_multihop_exposure("a", as_of_date=days[0])
    assert not build_decision_input(data, days[0])["ontology"]["linked_events"]
    query = build_multihop_exposure_cypher()
    assert "MATCH path =" in query and "MANUAL_REVIEW" in query


def test_sample_selection_and_incomplete_graph_do_not_depend_on_scores():
    rows = pd.DataFrame([dict(corp_code=issuer, corp_name=issuer, inv_prm=target,
                        stlm_dt="2025-12-31", trmend_blce_qota_rt=str(pct), rcept_no=issuer+"1")
                        for issuer, target, pct in [("a","X",7.14), ("b","X",6.58), ("b","X",6.58),
                                                    ("b","Y",18), ("c","Y",54)]])
    sample = cases(rows, ["a", "b", "c"], "2025-12-31")
    assert len(sample) == 1 and sample[0]["expected"] == [7.14, 6.58, 0.56]
    assert joint_edges([], {}, {"a": "a1", "b": "b1"}) == []
    good = {"answer": Answer(a_pct=7.14, b_pct=6.58, gap_pp=.56, sources=[]).model_dump()}
    bad = {"answer": Answer(a_pct=7.14, b_pct=6.58, gap_pp=None, sources=[]).model_dump()}
    win = {**sample[0], "no_ontology": bad, "ontology": good}
    lose = {**sample[0], "no_ontology": good, "ontology": bad}
    assert score([win, lose])["exact_two_sided_p"] == 1
    assert score([win] * 7)["exact_two_sided_p"] == .015625
    assert score([lose])["plain_only"] == 1


def test_web_citation_explanation_does_not_hide_or_expand_a_url():
    from src.strategy.portfolio_sim import _audit_evidence

    url = "https://e.test/stock/01"
    order = Action(entity_id="a", action="BUY", target_weight_pct=5, rationale="검증",
                   cited_evidence=[url + " — 자료 설명", url + "2"])
    allowed, flags = _audit_evidence(ActionPlan(actions=[order]), {}, (url,))
    assert allowed[0].cited_evidence == [url]
    assert flags == [{"entity_id": "a", "reason": "unavailable_evidence", "count": 1}]
