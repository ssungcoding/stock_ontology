from __future__ import annotations

from datetime import date

from eval.linked_opportunity_review import select_linked_review_evidence
from src.backtest.monthly_sim import Action, ActionPlan


def test_select_linked_review_evidence_passes_cross_company_positive_and_risk() -> None:
    """연결 자회사 대형 수주·자사주 소각과 직접 모·자회사 희석 악재가 주문 검토까지 통과하는지 검증."""
    payload = {
        "as_of": "2026-06-10",
        "portfolio": {
            "asset_krw": 50_000_000,
            "positions": [{"entity_id": "HOLD_CO", "market_value_krw": 5_000_000}],
        },
        "market": [
            {"entity_id": "HOLD_CO", "tradable_at_last_market_close": True, "return_1m_pct": -2.0, "return_3m_pct": 5.0, "ma60_gap_pct": 1.0},
            {"entity_id": "SHIP_PARENT", "tradable_at_last_market_close": True, "return_1m_pct": 4.0, "return_3m_pct": 12.0, "ma60_gap_pct": 3.0},
            {"entity_id": "SEC_PARENT", "tradable_at_last_market_close": True, "return_1m_pct": 2.0, "return_3m_pct": 6.0, "ma60_gap_pct": 1.5},
        ],
    }
    ontology = {
        "linked_events": [
            # 1) 보유 종목의 직접 자회사 유상증자(RISK) -> 통과
            {
                "target_entity_id": "HOLD_CO", "target_name": "보유모회사",
                "source_entity_id": "SUB_RISK", "source_name": "자회사A",
                "relation": "자회사 지분 40%", "signal": "RISK", "date": "2026-06-05",
                "event_code": "PAID_IN_CAPITAL", "is_correction": False,
                "title": "주요사항보고서(유상증자결정)", "receipt": "20260605000001", "edge_evidence": ["20260331000001"],
            },
            # 2) 미보유 종목의 직접 자회사 800억 신규 공급계약(POSITIVE) -> 계약조건 부착 통과
            {
                "target_entity_id": "SHIP_PARENT", "target_name": "조선지주",
                "source_entity_id": "ENGINE_SUB", "source_name": "엔진자회사",
                "relation": "자회사 지분 35%", "signal": "POSITIVE", "date": "2026-06-01",
                "event_code": "MAJOR_CONTRACT", "is_correction": False,
                "title": "단일판매ㆍ공급계약체결", "receipt": "20260601000010", "edge_evidence": ["20260331000002"],
            },
            # 3) 미보유 종목의 직접 자회사 자사주 소각(POSITIVE) -> 통과
            {
                "target_entity_id": "SEC_PARENT", "target_name": "증권모회사",
                "source_entity_id": "VC_SUB", "source_name": "벤처자회사",
                "relation": "자회사 지분 56%", "signal": "POSITIVE", "date": "2026-06-03",
                "event_code": "TREASURY_BURN", "is_correction": False,
                "title": "주식소각결정", "receipt": "20260603000020", "edge_evidence": ["20260331000003"],
            },
            # 4) 모회사 중복전달 공시(자회사의 주요경영사항) -> 차단
            {
                "target_entity_id": "HOLD_CO", "target_name": "보유모회사",
                "source_entity_id": "SUB_ECHO", "source_name": "중간지주",
                "relation": "자회사 지분 50%", "signal": "RISK", "date": "2026-06-04",
                "event_code": "PAID_IN_CAPITAL", "is_correction": False,
                "title": "주요사항보고서(유상증자결정)(자회사의 주요경영사항)", "receipt": "20260604000099", "edge_evidence": ["20260331000004"],
            },
        ],
        "company_summaries": [],
    }
    original_orders = {
        "20260601000010": {
            "rcept_no": "20260601000010", "supplier_entity_id": "ENGINE_SUB",
            "item": "선박용 엔진", "amount_krw": 80_000_000_000,
            "valid_from": "2026-06-01", "valid_to": "2028-06-01",
            "disclosed_from": "2026-06-01", "disclosed_to": None, "change": "NEW",
        }
    }
    base = ActionPlan(actions=[Action(entity_id="HOLD_CO", action="HOLD", target_weight_pct=10.0, rationale="보유", cited_evidence=["PRICE:HOLD_CO"])])
    ev, allowed, _, stats = select_linked_review_evidence(payload, ontology, base, original_orders)

    assert stats["cross_risk_passed"] == 1
    assert stats["cross_pos_order_passed"] == 1
    assert stats["cross_pos_cap_passed"] == 1
    assert len(ev["linked_events"]) == 3
    assert "20260605000001" in allowed["HOLD_CO"]
    assert "20260601000010" in allowed["SHIP_PARENT"] and "20260331000002" in allowed["SHIP_PARENT"]
    assert "20260603000020" in allowed["SEC_PARENT"]
    ship_ev = next(x for x in ev["linked_events"] if x["target_entity_id"] == "SHIP_PARENT")
    assert ship_ev["contract_terms"]["equity_attributed_krw"] == 28_000_000_000
    assert "20260604000099" not in allowed["HOLD_CO"]
