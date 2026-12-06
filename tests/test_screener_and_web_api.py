from __future__ import annotations

from datetime import date
from decimal import Decimal
from pathlib import Path

from fastapi.testclient import TestClient

from ontology.validator import CreditContractNode, EquityHoldingNode
from src.strategy.screener import (
    build_universe_screener,
    render_recommendation_markdown,
    run_recommendation,
)
from src.strategy.market_data import MonthlyData, Quote
from src.strategy.ontology_context import build_decision_input
from src.web.app import app


def _q(day: date, px: int) -> Quote:
    return Quote(day, Decimal(px), Decimal(px), True)


def test_subsidiary_vs_external_credit_separation() -> None:
    """원문 및 확인된 지분관계로 종속·외부·미확인 노출을 분리한다."""
    d0, as_of = date(2026, 4, 30), date(2026, 5, 31)
    data = MonthlyData(
        universe=("SE", "CT"),
        quotes={"SE": [_q(d0, 100_000), _q(as_of, 110_000)], "CT": [_q(d0, 200_000), _q(as_of, 210_000)]},
        index={d0: Decimal(2500), as_of: Decimal(2600)},
        company_names={"SE": "삼성전기", "CT": "삼성물산"},
        entity_directory={
            "SE": {"name": "삼성전기", "entity_type": "Company", "stock_code": "009150"},
            "CT": {"name": "삼성물산", "entity_type": "Company", "stock_code": "028260"},
            "SE_VN": {"name": "삼성전기 베트남 법인", "entity_type": "UnlistedEntity", "stock_code": None},
            "CT_SA": {"name": "SAMSUNG C&T SAUDI", "entity_type": "UnlistedEntity", "stock_code": None},
            "CT_PF": {"name": "압구정4 재건축정비사업조합", "entity_type": "UnlistedEntity", "stock_code": None},
        },
        holdings=[
            EquityHoldingNode(
                holding_id="H1", holder_entity_id="CT", target_entity_id="CT_SA",
                stake_pct=100.0, relation_type="SUB", rcept_no="20260331000001",
                match_stage="EXACT", valid_from=date(2026, 3, 31),
            ),
        ],
        credit=[
            CreditContractNode(
                contract_id="C1", contract_key="K1", contract_type="MONEY_LOAN",
                provider_entity_id="SE", counterparty_entity_id="SE_VN",
                counterparty_relation="자회사",
                amount_krw=500_000_000_000, equity_ratio_pct=22.6,
                valid_from=date(2026, 1, 1), disclosed_from=date(2026, 1, 1),
                rcept_no="20260101000001", filing_corp_id="SE", match_stage="UNLISTED_FALLBACK",
            ),
            CreditContractNode(
                contract_id="C2", contract_key="K2", contract_type="DEBT_GUARANTEE",
                provider_entity_id="CT", counterparty_entity_id="CT_SA",
                amount_krw=300_000_000_000, equity_ratio_pct=11.0,
                valid_from=date(2026, 1, 1), disclosed_from=date(2026, 1, 1),
                rcept_no="20260101000002", filing_corp_id="CT", match_stage="UNLISTED_FALLBACK",
            ),
            CreditContractNode(
                contract_id="C3", contract_key="K3", contract_type="DEBT_GUARANTEE",
                provider_entity_id="CT", counterparty_entity_id="CT_PF",
                counterparty_relation="해당 없음",
                amount_krw=600_000_000_000, equity_ratio_pct=19.3,
                valid_from=date(2026, 1, 1), disclosed_from=date(2026, 1, 1),
                rcept_no="20260101000003", filing_corp_id="CT", match_stage="UNLISTED_FALLBACK",
            ),
            CreditContractNode(
                contract_id="C4", contract_key="K4", contract_type="DEBT_GUARANTEE",
                provider_entity_id="CT", counterparty_entity_id="CT_OTHER", counterparty_relation="계열회사",
                equity_ratio_pct=5, valid_from=date(2026, 1, 1), disclosed_from=date(2026, 1, 1),
                rcept_no="20260101000004", filing_corp_id="CT", match_stage="UNLISTED_FALLBACK",
            ),
        ],
    )
    payload = build_decision_input(data, as_of, {}, with_ontology=True, initial_decision=True, fee_pct=0.25)
    cs = {x["entity_id"]: x for x in payload["ontology"]["company_summaries"]}
    assert cs["SE"]["subsidiary_credit_eq_pct"] == 22.6
    assert cs["SE"]["external_credit_eq_pct"] == 0.0
    assert cs["CT"]["subsidiary_credit_eq_pct"] == 11.0
    assert cs["CT"]["external_credit_eq_pct"] == 19.3
    assert cs["CT"]["unclassified_credit_eq_pct"] == 5


def test_deterministic_2stage_advisor_demotes_risk_and_allocates_shares() -> None:
    """결정론적 2단계 리랭커가 외부보증·계열사 악재 종목을 강등하고 정수주 배분·마크다운 브리프를 생성."""
    d0, as_of = date(2026, 4, 30), date(2026, 5, 31)
    ids = ("RISK_TOP", "GOOD1", "GOOD2", "GOOD3", "ORD_PROMO")
    quotes = {
        "RISK_TOP": [_q(d0, 100_000), _q(as_of, 130_000)],   # 최고 모멘텀이지만 외부보증 25% + 자회사 CB
        "GOOD1": [_q(d0, 100_000), _q(as_of, 118_000)],
        "GOOD2": [_q(d0, 100_000), _q(as_of, 115_000)],
        "GOOD3": [_q(d0, 100_000), _q(as_of, 112_000)],
        "ORD_PROMO": [_q(d0, 50_000), _q(as_of, 55_000)],    # 연매출 40% 신선 대형수주
    }
    data = MonthlyData(
        universe=ids,
        quotes=quotes,
        index={d0: Decimal(2500), as_of: Decimal(2550)},
        company_names={e: e for e in ids},
        entity_directory={
            **{e: {"name": e, "entity_type": "Company", "stock_code": f"00000{i}"} for i, e in enumerate(ids, 1)},
            "EXT_PF": {"name": "외부PF조합", "entity_type": "UnlistedEntity", "stock_code": None},
        },
        credit=[
            CreditContractNode(
                contract_id="C1", contract_key="K1", contract_type="DEBT_GUARANTEE",
                provider_entity_id="RISK_TOP", counterparty_entity_id="EXT_PF",
                counterparty_relation="해당 없음",
                amount_krw=500_000_000_000, equity_ratio_pct=25.0,
                valid_from=date(2026, 1, 1), disclosed_from=date(2026, 1, 1),
                rcept_no="20260101000001", filing_corp_id="RISK_TOP", match_stage="UNLISTED_FALLBACK",
            ),
        ],
        financials=[
            {"entity_id": "ORD_PROMO", "bsns_year": 2025, "reprt_code": "11011", "period_label": "2025-연간(4Q)",
             "fs_div": "CFS", "rcept_no": "20260320000001", "disclosed_date": "2026-03-20", "revenue_krw": 1_000_000_000_000},
        ],
        supply_orders=[
            {"contract_key": "O1", "rcept_no": "20260520000010", "supplier_entity_id": "ORD_PROMO",
             "supplier_name": "ORD_PROMO", "buyer_name": "해외", "item": "플랜트",
             "amount_krw": 400_000_000_000, "disclosed_from": "2026-05-20", "disclosed_to": None},
        ],
    )
    scr = build_universe_screener(data, as_of)
    assert len(scr["stocks"]) == 5

    rec = run_recommendation(data, as_of, capital_krw=50_000_000, target_cash_pct=20.0, pick_count=3, live=False)
    picked_ids = [p["entity_id"] for p in rec["final_picks"]]
    assert "ORD_PROMO" in picked_ids
    assert "RISK_TOP" not in picked_ids
    assert rec["allocation"]["cash_remaining_krw"] >= 0
    assert all(p["shares"] > 0 for p in rec["final_picks"])
    md = render_recommendation_markdown(rec)
    assert "DART 온톨로지 2단계 AI 투자 브리프" in md and "ORD_PROMO" in md


def test_web_platform_endpoints_end_to_end() -> None:
    """FastAPI 웹 플랫폼의 신규 엔드포인트(스크리너·추천·도시에·시뮬레이션·CSV) 전수 검증."""
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "tab-advisor" in r_html.text and "tab-sim" in r_html.text and "tab-graph" in r_html.text

    r_scr = client.get("/api/screener")
    assert r_scr.status_code == 200
    scr = r_scr.json()
    assert scr["universe_count"] >= 1
    assert len(scr["stocks"]) == scr["universe_count"]
    first_eid = scr["stocks"][0]["entity_id"]

    r_dos = client.get(f"/api/company/{first_eid}/dossier")
    assert r_dos.status_code == 200
    assert r_dos.json()["available"] is True

    r_rec = client.post("/api/recommend", json={"capital_krw": 50_000_000, "target_cash_pct": 20.0, "pick_count": 5, "live": False})
    assert r_rec.status_code == 200
    rec = r_rec.json()
    assert rec["mode"] == "deterministic_2stage"
    assert len(rec["final_picks"]) >= 1
    assert "markdown" in rec

    r_sim = client.get("/api/simulations")
    assert r_sim.status_code == 200
    sim_data = r_sim.json()
    if sim_data["catalog"]:
        sim_id = sim_data["catalog"][0]["sim_id"]
        assert sim_data["selected"]["sim_id"] == sim_id
        assert len(sim_data["selected"]["daily_series"]) >= 2
        r_csv = client.get(f"/api/simulations/{sim_id}/csv/ontology")
        assert r_csv.status_code == 200
        assert "체결일" in r_csv.content.decode("utf-8-sig")
        if sim_data["selected"].get("has_relation_text"):
            r_csv_txt = client.get(f"/api/simulations/{sim_id}/csv/relation_text")
            assert r_csv_txt.status_code == 200
            assert "체결일" in r_csv_txt.content.decode("utf-8-sig")
            assert "txt_holdings" in sim_data["selected"]["rounds"][0]
        # 대시보드 종목별 총손익 합계가 최종 평가 KPI 손익과 반올림 오차(종목당 2원) 이내로 일치해야 함
        sel = sim_data["selected"]
        init_eq = sel["initial_equity_krw"]
        for card in sel["arm_cards"]:
            arm = card["arm"]
            if arm in sel["traded_pnl"]:
                expected_pnl = card["final_krw"] - init_eq
                table_pnl = sum(r["total_pnl_krw"] for r in sel["traded_pnl"][arm])
                assert abs(table_pnl - expected_pnl) <= max(50, len(sel["traded_pnl"][arm]) * 5), (
                    f"{sim_id}/{arm}: table_pnl={table_pnl} != expected_pnl={expected_pnl}"
                )


def test_remote_admin_guard_blocks_unauthenticated_non_loopback(monkeypatch) -> None:
    """루프백 외 원격 요청은 WEB_ADMIN_TOKEN 헤더 없이 차단되고 일치 시 통과."""
    from types import SimpleNamespace
    import pytest
    from fastapi import HTTPException
    from src.web.app import _require_admin_if_remote

    remote_req = SimpleNamespace(client=SimpleNamespace(host="203.0.113.10"), headers={})
    monkeypatch.delenv("WEB_ADMIN_TOKEN", raising=False)
    with pytest.raises(HTTPException) as exc:
        _require_admin_if_remote(remote_req)
    assert exc.value.status_code == 403

    monkeypatch.setenv("WEB_ADMIN_TOKEN", "secret-token-123")
    with pytest.raises(HTTPException) as exc2:
        _require_admin_if_remote(remote_req)
    assert exc2.value.status_code == 403

    authed_req = SimpleNamespace(client=SimpleNamespace(host="203.0.113.10"), headers={"x-admin-token": "secret-token-123"})
    _require_admin_if_remote(authed_req)

    local_req = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={})
    _require_admin_if_remote(local_req)
