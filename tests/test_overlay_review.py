from __future__ import annotations

import json
from dataclasses import replace
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path

import pandas as pd
import yaml

from src.strategy.overlay_review import run_linked_opportunity_review, select_linked_review_evidence
from ontology.validator import EntityNode, EquityHoldingNode
from src.strategy.market_data import MonthlyData, Quote
from src.strategy.ontology_context import build_decision_input
from src.strategy.portfolio_sim import Action, ActionPlan, MarketRiskPlan, simulate_monthly
from src.core.config import load_settings
from src.core.repository import LocalFileRepository


def test_select_linked_review_evidence_passes_cross_company_positive_and_risk() -> None:
    """연결 자회사 대형 수주·자사주 소각과 직접/2홉/보증 악재, 모회사 매출비중 정규화 검증."""
    payload = {
        "as_of": "2026-06-10",
        "portfolio": {
            "asset_krw": 50_000_000,
            "positions": [
                {"entity_id": "HOLD_CO", "market_value_krw": 5_000_000},
                {"entity_id": "GUAR_CO", "market_value_krw": 5_000_000},
                {"entity_id": "HOP2_CO", "market_value_krw": 5_000_000},
            ],
        },
        "market": [
            {"entity_id": "HOLD_CO", "tradable_at_last_market_close": True, "return_1m_pct": -2.0, "return_3m_pct": 5.0, "ma60_gap_pct": 1.0},
            {"entity_id": "GUAR_CO", "tradable_at_last_market_close": True, "return_1m_pct": -1.0, "return_3m_pct": 2.0, "ma60_gap_pct": 0.5},
            {"entity_id": "HOP2_CO", "tradable_at_last_market_close": True, "return_1m_pct": -3.0, "return_3m_pct": 1.0, "ma60_gap_pct": -1.0},
            {"entity_id": "SHIP_PARENT", "tradable_at_last_market_close": True, "return_1m_pct": 4.0, "return_3m_pct": 12.0, "ma60_gap_pct": 3.0},
            {"entity_id": "MEGA_PARENT", "tradable_at_last_market_close": True, "return_1m_pct": 3.0, "return_3m_pct": 10.0, "ma60_gap_pct": 2.0},
            {"entity_id": "SEC_PARENT", "tradable_at_last_market_close": True, "return_1m_pct": 2.0, "return_3m_pct": 6.0, "ma60_gap_pct": 1.5},
        ],
        "financials": [
            {"entity_id": "SHIP_PARENT", "period": "2025-연간(4Q)", "revenue_eok": 10_000.0},      # 연매출 1조
            {"entity_id": "MEGA_PARENT", "period": "2025-연간(4Q)", "revenue_eok": 3_000_000.0},   # 연매출 300조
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
            # 1-B) 보유 종목의 채무보증 거래처 회생신청(RISK) -> 통과
            {
                "target_entity_id": "GUAR_CO", "target_name": "보증회사",
                "source_entity_id": "DEBTOR_X", "source_name": "채무자X",
                "relation": "debt_guarantees 500.0억", "signal": "RISK", "date": "2026-06-06",
                "event_code": "REHAB_FILING", "is_correction": False,
                "title": "회생절차개시신청", "receipt": "20260606000005", "edge_evidence": ["20260331000005"],
            },
            # 1-C) 보유 종목의 2홉 동일그룹 계열사 CB 발행(RISK) -> 통과
            {
                "target_entity_id": "HOP2_CO", "target_name": "그룹사B",
                "source_entity_id": "SIB_CB", "source_name": "계열사C",
                "relation": "2홉 동일그룹(지주사 35%→21%)", "signal": "RISK", "date": "2026-06-07",
                "event_code": "DILUTIVE_CB_BW", "is_correction": False,
                "title": "주요사항보고서(전환사채권발행결정)", "receipt": "20260607000006", "edge_evidence": ["20260331000006", "20260331000007"],
            },
            # 2) 미보유 중견 모회사(연매출 1조)의 직접 자회사 800억 수주(귀속 280억 = 매출대비 2.8%) -> 통과
            {
                "target_entity_id": "SHIP_PARENT", "target_name": "조선지주",
                "source_entity_id": "ENGINE_SUB", "source_name": "엔진자회사",
                "relation": "자회사 지분 35%", "signal": "POSITIVE", "date": "2026-06-01",
                "event_code": "MAJOR_CONTRACT", "is_correction": False,
                "title": "단일판매ㆍ공급계약체결", "receipt": "20260601000010", "edge_evidence": ["20260331000002"],
            },
            # 2-B) 초대형 모회사(연매출 300조)의 자회사 800억 수주(귀속 280억 = 매출대비 0.01% < 1%) -> 노이즈 차단
            {
                "target_entity_id": "MEGA_PARENT", "target_name": "초대형지주",
                "source_entity_id": "ENGINE_SUB", "source_name": "엔진자회사",
                "relation": "자회사 지분 35%", "signal": "POSITIVE", "date": "2026-06-01",
                "event_code": "MAJOR_CONTRACT", "is_correction": False,
                "title": "단일판매ㆍ공급계약체결", "receipt": "20260601000010", "edge_evidence": ["20260331000008"],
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

    assert stats["cross_risk_passed"] == 3
    assert stats["cross_pos_order_passed"] == 1
    assert stats["cross_pos_cap_passed"] == 1
    assert len(ev["linked_events"]) == 5
    assert "20260605000001" in allowed["HOLD_CO"]
    assert "20260606000005" in allowed["GUAR_CO"]
    assert "20260607000006" in allowed["HOP2_CO"]
    assert "MEGA_PARENT" not in allowed
    assert "20260601000010" in allowed["SHIP_PARENT"] and "20260331000002" in allowed["SHIP_PARENT"]
    assert "20260603000020" in allowed["SEC_PARENT"]
    ship_ev = next(x for x in ev["linked_events"] if x["target_entity_id"] == "SHIP_PARENT")
    assert ship_ev["contract_terms"]["equity_attributed_krw"] == 28_000_000_000
    assert ship_ev["contract_terms"]["attributed_to_parent_rev_pct"] == 2.8
    assert "20260604000099" not in allowed["HOLD_CO"]


def test_signal_classification_split_adjusted_features_and_eps_scale() -> None:
    """잠정실적/절차공시 오분류 차단, 분할 보정 이평/낙폭 비율, 누적 3분기 EPS 연환산 검증."""
    days = [date(2026, 4, 1) + timedelta(days=i) for i in range(25)]
    as_of = days[-1]
    # 5:1 액면분할 시뮬레이션: raw_close는 500,000 -> 100,000 급락하지만 adj_close는 100,000 일정
    quotes_a = [
        Quote(d, Decimal("100000"), Decimal("500000" if i < 15 else "100000"), True)
        for i, d in enumerate(days)
    ]
    data = MonthlyData(
        universe=("A",),
        quotes={"A": quotes_a},
        index={d: Decimal("2500") for d in days},
        company_names={"A": "회사A"},
        entity_directory={
            "A": {"name": "회사A", "entity_type": "Company", "stock_code": "000001"},
            "SUB": {"name": "자회사S", "entity_type": "Company", "stock_code": "000002"},
        },
        holdings=[
            EquityHoldingNode(
                holding_id="H1", holder_entity_id="A", target_entity_id="SUB", stake_pct=40.0,
                relation_type="SUB", rcept_no="20260315000001", match_stage="EXACT", valid_from=date(2026, 3, 15),
            ),
        ],
        filings=[
            {"receipt": "20260420000001", "entity_id": "SUB", "published_on": date(2026, 4, 20), "title": "영업(잠정)실적(공정공시)", "company_name": "자회사S", "stock_code": "000002"},
            {"receipt": "20260421000002", "entity_id": "SUB", "published_on": date(2026, 4, 21), "title": "유상증자또는주식관련사채등의발행결과(자율공시)", "company_name": "자회사S", "stock_code": "000002"},
        ],
        financials=[
            # OpenDART 3분기 누적(11014): scale = 4/3 -> EPS 7,500 * (4/3) = 10,000 -> PER = 100,000 / 10,000 = 10.0
            {
                "entity_id": "A", "bsns_year": 2025, "reprt_code": "11014", "period_label": "2025-3Q",
                "fs_div": "CFS", "rcept_no": "20251114000001", "disclosed_date": "2025-11-14",
                "revenue_krw": 1_000_000_000_000, "eps_krw": 7500.0, "source": "opendart",
            },
        ],
    )
    payload = build_decision_input(data, as_of, {}, with_ontology=True, initial_decision=True, fee_pct=0.25, include_financials=True)
    m = payload["market"][0]
    assert m["last_close_krw"] == 100_000.0
    assert m["ma20_gap_pct"] == 0.0
    assert m["drawdown_from_3m_high_pct"] == 0.0
    assert payload["financials"][0]["per"] == 10.0
    by_rcp = {le["receipt"]: le for le in payload["ontology"]["linked_events"]}
    assert by_rcp["20260420000001"]["signal"] == "NEUTRAL"
    assert by_rcp["20260421000002"]["signal"] == "NEUTRAL"


def test_run_linked_opportunity_review_e2e_mock_checkpoint_and_audit(tmp_path: Path) -> None:
    """run_linked_opportunity_review의 체크포인트·1종목 추가매수 제한·만기 환산 역사실 감사 E2E 검증."""
    data_dir = tmp_path / "data"
    state_dir = data_dir / "state"
    reports_dir = tmp_path / "reports"
    (data_dir / "bronze" / "opendart").mkdir(parents=True)
    (data_dir / "bronze" / "fsc").mkdir(parents=True)

    repo = LocalFileRepository(state_dir)
    entities = [
        EntityNode(entity_id="00000001", entity_type="Company", entity_name="모회사A", stock_code="000001"),
        EntityNode(entity_id="00000002", entity_type="Company", entity_name="종목B", stock_code="000002"),
        EntityNode(entity_id="00000003", entity_type="Company", entity_name="종목C", stock_code="000003"),
        EntityNode(entity_id="00000099", entity_type="Company", entity_name="자회사S", stock_code="000099"),
    ]
    holdings = [
        EquityHoldingNode(
            holding_id="H1", holder_entity_id="00000001", target_entity_id="00000099",
            stake_pct=40.0, relation_type="SUB", rcept_no="20260331000001", match_stage="EXACT", valid_from=date(2026, 3, 31),
        ),
        EquityHoldingNode(
            holding_id="H2", holder_entity_id="00000002", target_entity_id="00000099",
            stake_pct=30.0, relation_type="SUB", rcept_no="20260331000002", match_stage="EXACT", valid_from=date(2026, 3, 31),
        ),
    ]
    trade_days = [date(2026, 2, 27), date(2026, 5, 29), date(2026, 6, 1), date(2026, 6, 11), date(2026, 6, 21)]
    px_rows = []
    for eid, series in [
        ("00000001", [90_000, 100_000, 100_000, 110_000, 120_000]),
        ("00000002", [90_000, 100_000, 100_000, 105_000, 110_000]),
        ("00000003", [90_000, 100_000, 100_000, 95_000, 90_000]),
    ]:
        for d, px in zip(trade_days, series):
            px_rows.append({
                "entity_id": eid, "trade_date": d, "raw_close": px, "adj_close": px,
                "volume": 100_000, "daily_ret_pct": 0.0, "is_lower_limit_locked": False,
                "is_tradable": True, "price_anomaly_flag": False,
            })
    bench_vals = [2400.0, 2500.0, 2500.0, 2500.0, 2500.0]
    bench_df = pd.DataFrame([
        {"index_code": "KOSPI", "trade_date": d, "close_val": v, "daily_ret_pct": 0.0}
        for d, v in zip(trade_days, bench_vals)
    ])
    repo.save_gold(entities, [], holdings, [], [], pd.DataFrame(px_rows), bench_df)
    repo.save_supply_orders([])
    repo.save_financials([])

    pd.DataFrame([
        {"srtnCd": "000001", "basDt": "20260601", "fltRt": 0.0},
    ]).to_parquet(data_dir / "bronze" / "fsc" / "stock_prices.parquet", index=False)
    pd.DataFrame([
        {"rcept_no": "20260525000001", "rcept_dt": "20260525", "corp_code": "00000099", "corp_name": "자회사S", "stock_code": "000099", "report_nm": "주식소각결정"},
    ]).to_parquet(data_dir / "bronze" / "opendart" / "disclosures.parquet", index=False)

    # 기준(reference) 실행 생성
    from src.strategy.market_data import load_monthly_data
    ref_data = load_monthly_data(data_dir, date(2026, 5, 31), universe_entity_ids=["00000001", "00000002", "00000003"])
    def ref_market(payload):
        return MarketRiskPlan(max_stock_weight_pct=50.0, rationale="중립"), {"model": "mock"}
    def ref_base(payload):
        if payload["initial_decision"]:
            return ActionPlan(actions=[
                Action(entity_id="00000003", action="BUY", target_weight_pct=20.0, rationale="기본 매수", cited_evidence=["PRICE:00000003"]),
            ]), {"model": "mock"}
        return ActionPlan(actions=[]), {"model": "mock"}

    ref_res = simulate_monthly(
        ref_data, ref_base, Decimal("0.0025"), model="mock-model", mode="live",
        decision_dates=(date(2026, 6, 1), date(2026, 6, 11), date(2026, 6, 21)),
        initial_cash=Decimal("10000000"), position_cap=Decimal("0.30"),
        include_financials=True, include_relation_text=True, market_risk_planner=ref_market,
    )
    (state_dir / "ref_run.json").write_text(json.dumps(ref_res, ensure_ascii=False), encoding="utf-8")
    (state_dir / "ref_run.yaml").write_text(yaml.safe_dump({
        "start_date": "2026-06-01", "end_date": "2026-06-21", "rebalance_days": [1, 11],
        "fee_per_side_pct": 0.25, "position_cap_pct": 30.0, "initial_cash_krw": 10_000_000,
    }), encoding="utf-8")

    # 리뷰 플래너가 2종목 추가 매수를 제안해도 extra_buys[1:] 제한으로 1종목만 채택되는지 검증
    review_calls = []
    def mock_review(task):
        review_calls.append(task["as_of"])
        return ActionPlan(actions=[
            Action(entity_id="00000001", action="BUY", target_weight_pct=20.0, rationale="자회사 소각 1", cited_evidence=["20260525000001", "20260331000001"]),
            Action(entity_id="00000002", action="BUY", target_weight_pct=20.0, rationale="자회사 소각 2", cited_evidence=["20260525000001", "20260331000002"]),
        ]), {"model": "mock-review"}

    settings = replace(load_settings(persist_salt=False), data_dir=data_dir)
    out = run_linked_opportunity_review(
        settings, reference_id="ref_run", output_prefix="out_run",
        base_planner=ref_base, review_planner=mock_review, reports_dir=reports_dir, mode="live",
        overlay_mode=True,
    )
    assert out["comparison"]["no_ontology"] == ref_res["comparison"]["no_ontology"]
    assert out["comparison"]["ontology"]["final_krw"] > out["comparison"]["no_ontology"]["final_krw"]
    # 첫 회차에서 2종목 제안 중 1종목(00000001)만 extra_buys 제한 통과
    first_edits = out["timeline"][0]["agents"]["ontology"]["call"]["accepted_edits"]
    assert [e["entity_id"] for e in first_edits] == ["00000001"]
    assert out["opportunity_audit_summary"]["ontology"]["sum_1round_effect_krw"] > 0
    assert out["opportunity_audit_summary"]["ontology"]["sum_to_final_effect_krw"] > out["opportunity_audit_summary"]["ontology"]["sum_1round_effect_krw"]
    # 순수 Overlay 모드: 경로분기 신규 기본주문 호출이 0회여야 하며 2회차에 overlay_positions 점검이 전달됨
    assert out["path_divergence_summary"]["ontology"]["replayed_base_rounds"] == 2
    assert out["path_divergence_summary"]["ontology"]["diverged_base_rounds"] == 0
    assert out["linked_review_funnel"]["overlay_position_reviews"] >= 1
    assert "current_weight_pct" in out["timeline"][1]["agents"]["ontology"]["call"]["review_input"]["portfolio"]["positions"][0]
    assert (reports_dir / "out_run.md").exists() and (state_dir / "out_run.json").exists()
    # 체크포인트 재실행 시 review_planner 추가 호출 없이 캐시 재사용 검증
    prev_calls = len(review_calls)
    out2 = run_linked_opportunity_review(
        settings, reference_id="ref_run", output_prefix="out_run",
        base_planner=ref_base, review_planner=mock_review, reports_dir=reports_dir, mode="live",
        overlay_mode=True,
    )
    assert len(review_calls) == prev_calls
    assert out2["comparison"] == out["comparison"]


def test_parse_financing_xml_extracts_cb_and_capital_raise_terms() -> None:
    """OpenDART CB/유상증자 XML에서 발행총액·희석비율·발행방식·자금용도 추출 검증."""
    from src.lake.parsers.financing import parse_financing_xml

    cb_xml = """
    <DOCUMENT>2. 사채의 권면(전자등록)총액 (원) 500,000,000,000
    3. 자금조달의 목적 운영자금 (원) 500,000,000,000 채무상환자금 (원) -
    4. 사채의 이율 만기이자율 (%) 0.0 8. 사채발행방법 사모
    9. 전환에 관한 사항 주식총수 대비비율(%) 2.90</DOCUMENT>
    """
    cb = parse_financing_xml(cb_xml, "20260609000517", "DILUTIVE_CB_BW")
    assert cb is not None
    assert cb["issue_amount_eok"] == 5000.0
    assert cb["dilution_pct"] == 2.9
    assert cb["issue_method"] == "사모"
    assert cb["purposes_eok"] == {"운영자금": 5000.0}

    cap_xml = """
    <DOCUMENT>1. 신주의 종류와 수 보통주식 (주) 1,000,000
    3. 증자전 발행주식총수 (주) 보통주식 (주) 10,000,000
    4. 자금조달의 목적 채무상환자금 (원) 200,000,000,000
    5. 증자방식 제3자배정증자 7-2. 기준주가에 대한 할인율 또는 할증율 (%) -9.50</DOCUMENT>
    """
    cap = parse_financing_xml(cap_xml, "20260604000575", "PAID_IN_CAPITAL")
    assert cap is not None
    assert cap["issue_amount_eok"] == 2000.0
    assert cap["dilution_pct"] == 10.0
    assert cap["issue_method"] == "제3자배정"
    assert cap["discount_pct"] == -9.5
    assert cap["purposes_eok"] == {"채무상환자금": 2000.0}
