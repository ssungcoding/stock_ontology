from __future__ import annotations

import json
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pytest
import yaml

from eval.er_benchmark import run_er_benchmark
from ontology.validator import CreditContractNode, DisclosureEventNode, EquityHoldingNode
from src.lake.entity_linking import (
    EntityLinker,
    build_cross_verified_pairs,
    enrich_corp_master_with_overview,
)
from src.lake.parsers.credit import parse_credit_contract_xml
from src.lake.parsers.disclosures import (
    classify_investment_control,
    parse_major_shareholders,
    parse_other_corp_investments,
)
from src.strategy.forward_eval import (
    KST,
    init_forward_experiment,
    record_forward_decision,
    settle_forward_experiment,
)
from src.strategy.market_data import MonthlyData, Quote
from src.strategy.ontology_context import build_decision_input
from src.strategy.portfolio_sim import Action, ActionPlan, _audit_evidence, mock_plan, simulate_monthly
from src.strategy.signal_gate import (
    eligible_linked_event_families,
    filter_verified_linked_events,
    linked_event_families,
    market_regime,
)
from src.strategy.web_gpt import extract_url_dates, is_post_as_of_url


def test_official_id_entity_linking_homonym_block_cross_verify_and_xml_ids() -> None:
    corp_master = [
        {"corp_code": "00165680", "corp_name": "호텔신라", "stock_code": "008770"},
        {"corp_code": "01718133", "corp_name": "HanwhaImpactPartnersINC.", "stock_code": ""},
        {"corp_code": "01421750", "corp_name": "네이버파이낸셜", "stock_code": ""},
        {"corp_code": "00164645", "corp_name": "HMM", "stock_code": "011200"},
    ]
    overview = [
        {
            "corp_code": "00165680",
            "jurir_no": "110111-0145519",
            "bizr_no": "203-81-43363",
            "corp_name_eng": "HOTEL SHILLA CO.,LTD",
            "stock_name": "호텔신라",
        }
    ]
    enriched = enrich_corp_master_with_overview(corp_master, overview)
    cross = build_cross_verified_pairs(
        [{"corp_code": "00165680", "nm": "HMM"}],
        [{"corp_code": "00164645", "inv_prm": "호텔신라"}],
        enriched,
    )
    assert ("00164645", "00165680") in cross and ("00165680", "00164645") in cross

    linker = EntityLinker(enriched, cross_verified_pairs=cross)

    # 1) 공식 법인등록번호/사업자등록번호 대조 시 사명 오타가 있어도 OFFICIAL_ID 확정
    by_jn = linker.link("호텔신라오타", jurir_no="1101110145519")
    assert by_jn.match_stage == "OFFICIAL_ID" and by_jn.matched_id == "00165680"
    by_bn = linker.link("호텔신라약칭", bizr_no="2038143363")
    assert by_bn.match_stage == "OFFICIAL_ID" and by_bn.matched_id == "00165680"

    # 2) 동명이인 법인(이름은 완전 일치하지만 법인등록번호 충돌)은 오병합 차단
    homonym = linker.link("호텔신라", jurir_no="9999999999999")
    assert homonym.entity_type == "UnlistedEntity" and homonym.match_stage == "UNLISTED_FALLBACK"

    # 3) 대소문자 무관 법인 접미사(Inc./INC.) 및 주식종류 각주((보통주)) 정규화 + 4글자 영문 약어 오탐 차단
    eng_case = linker.link("Hanwha Impact Partners Inc.")
    assert eng_case.match_stage == "NORMALIZED" and eng_case.matched_id == "01718133"
    share_cls = linker.link("네이버파이낸셜 주식회사 (보통주)")
    assert share_cls.match_stage == "NORMALIZED" and share_cls.matched_id == "01421750"
    eng_ov = linker.link("HOTEL SHILLA CO.,LTD")
    assert eng_ov.match_stage == "NORMALIZED" and eng_ov.matched_id == "00165680"
    short_sub = linker.link("HMMR")
    assert short_sub.match_stage == "UNLISTED_FALLBACK" and short_sub.entity_type == "UnlistedEntity"

    # 4) 채무보증 XML에 기재된 법인등록번호로 오타 채무자를 OFFICIAL_ID 확정
    xml_doc = """
    <TABLE>
      <TR><TD>1. 채무자</TD><TD>호텔신라오타법인</TD></TR>
      <TR><TD>법인등록번호</TD><TD>110111-0145519</TD></TR>
      <TR><TD>회사와의 관계</TD><TD>계열회사</TD></TR>
      <TR><TD>2. 채권자</TD><TD>하나은행</TD></TR>
      <TR><TD>4. 채무보증금액(원)</TD><TD>50,000,000,000</TD></TR>
      <TR><TD>자기자본대비(%)</TD><TD>2.5</TD></TR>
      <TR><TD>보증기간</TD><TD>시작일</TD><TD>2026-01-01</TD></TR>
      <TR><TD>종료일</TD><TD>2027-01-01</TD></TR>
    </TABLE>
    """
    node, _, _ = parse_credit_contract_xml(
        xml_doc,
        {
            "rcept_no": "20260105800001",
            "rcept_dt": "20260105",
            "corp_code": "00164645",
            "corp_name": "HMM",
            "report_nm": "타인에대한채무보증결정",
        },
        linker,
    )
    assert node is not None
    assert node.counterparty_entity_id == "00165680" and node.match_stage == "OFFICIAL_ID"

    # 5) ER 벤치마크 공식 식별번호 검증 포함 확인
    er = run_er_benchmark()
    assert er["hard_positive_review_candidate_recall"] == 1.0
    assert er["official_id_eval"]["typo_with_official_id_acc"] == 1.0
    assert er["official_id_eval"]["homonym_conflict_block_acc"] == 1.0


def test_disclosure_control_confirmation_and_stock_kind_parsing() -> None:
    assert classify_investment_control("경영참여") == ("EQUITY_ONLY", None)
    assert classify_investment_control("단순투자") == ("EQUITY_ONLY", None)
    assert classify_investment_control("경영권 지배")[0] == "CONFIRMED_CONTROL"
    assert classify_investment_control("간접지배/투자") == ("EQUITY_ONLY", None)

    linker = EntityLinker([
        {"corp_code": "00100001", "corp_name": "갑지주", "stock_code": "100001"},
        {"corp_code": "00200002", "corp_name": "을제조", "stock_code": "200002"},
        {"corp_code": "00300003", "corp_name": "병건설", "stock_code": "300003"},
    ])
    _, holdings, _ = parse_other_corp_investments(
        [
            {
                "rcept_no": "20260320000001",
                "corp_code": "00100001",
                "inv_prm": "을제조",
                "trmend_blce_qota_rt": "35.0",
                "invstmnt_purps": "경영참여",
                "trmend_blce_acntbk_amount": "500,000,000,000",
                "recent_bsns_year_fnnr_sttus_thstrm_ntpf": "100,000,000,000",
            },
            {
                "rcept_no": "20260320000001",
                "corp_code": "00100001",
                "inv_prm": "병건설",
                "trmend_blce_qota_rt": "32.0",
                "invstmnt_purps": "경영권 지배",
                "trmend_blce_acntbk_amount": "300,000,000,000",
                "recent_bsns_year_fnnr_sttus_thstrm_ntpf": "50,000,000,000",
            },
        ],
        "",
        linker,
    )
    by_target = {h.target_entity_id: h for h in holdings}
    assert by_target["00200002"].control_status == "EQUITY_ONLY"
    assert by_target["00200002"].book_value_krw == 500_000_000_000
    assert by_target["00200002"].investee_net_income_krw == 100_000_000_000
    assert by_target["00300003"].control_status == "CONFIRMED_CONTROL"
    assert by_target["00300003"].control_evidence == "invstmnt_purps:경영권 지배"

    _, major_h, _ = parse_major_shareholders(
        [
            {
                "rcept_no": "20260320000002",
                "corp_code": "00200002",
                "nm": "갑지주",
                "relate": "최대주주",
                "stock_knd": "우선주",
                "trmend_posesn_stock_qota_rt": "35.0",
            }
        ],
        linker,
    )
    assert major_h[0].stock_kind == "우선주" and major_h[0].control_status == "EQUITY_ONLY"


def test_quantified_economic_impact_unified_eligibility_and_regime_filtering() -> None:
    d_3m, d0, as_of, d1, d2 = date(2026, 2, 27), date(2026, 4, 30), date(2026, 5, 31), date(2026, 6, 1), date(2026, 6, 11)
    q = lambda day, px: Quote(day, Decimal(px), Decimal(px), True)
    data = MonthlyData(
        universe=("PAR", "SUB"),
        quotes={
            "PAR": [q(d_3m, 100_000), q(d0, 100_000), q(as_of, 100_000), q(d1, 100_000), q(d2, 105_000)],
            "SUB": [q(d_3m, 50_000), q(d0, 50_000), q(as_of, 50_000), q(d1, 50_000), q(d2, 52_000)],
        },
        # 3M KOSPI 하락(2800 -> 2500) => BEAR 국면
        index={d_3m: Decimal(2800), d0: Decimal(2600), as_of: Decimal(2500), d1: Decimal(2500), d2: Decimal(2550)},
        company_names={"PAR": "모기업", "SUB": "피출자사"},
        holdings=[
            EquityHoldingNode(
                holding_id="H1",
                holder_entity_id="PAR",
                target_entity_id="SUB",
                stake_pct=40.0,
                relation_type="SUBSIDIARY_OR_INVESTEE",
                rcept_no="20260331000001",
                match_stage="EXACT",
                valid_from=date(2026, 3, 31),
                control_status="EQUITY_ONLY",
                book_value_krw=1_000_000_000_000,
                investee_net_income_krw=200_000_000_000,
            )
        ],
        credit=[
            CreditContractNode(
                contract_id="C1",
                contract_key="K1",
                contract_type="DEBT_GUARANTEE",
                provider_entity_id="PAR",
                counterparty_entity_id="SUB",
                counterparty_relation="자회사",
                amount_krw=300_000_000_000,
                equity_ratio_pct=3.0,
                valid_from=date(2026, 1, 1),
                disclosed_from=date(2026, 1, 1),
                rcept_no="20260101000001",
                filing_corp_id="PAR",
                match_stage="EXACT",
            )
        ],
        financials=[
            {
                "entity_id": "PAR",
                "bsns_year": 2025,
                "reprt_code": "11011",
                "period_label": "2025-연간",
                "fs_div": "CFS",
                "rcept_no": "20260320000001",
                "disclosed_date": "2026-03-20",
                "revenue_krw": 10_000_000_000_000,
                "equity_krw": 10_000_000_000_000,
            },
            {
                "entity_id": "SUB",
                "bsns_year": 2025,
                "reprt_code": "11011",
                "period_label": "2025-연간",
                "fs_div": "CFS",
                "rcept_no": "20260320000002",
                "disclosed_date": "2026-03-20",
                "revenue_krw": 2_000_000_000_000,
                "equity_krw": 2_000_000_000_000,
            },
        ],
        filings=[
            {
                "receipt": "20260525000010",
                "entity_id": "SUB",
                "published_on": date(2026, 5, 25),
                "title": "단일판매ㆍ공급계약체결",
                "company_name": "피출자사",
                "stock_code": "000002",
            },
            {
                "receipt": "20260526000011",
                "entity_id": "SUB",
                "published_on": date(2026, 5, 26),
                "title": "단일판매ㆍ공급계약해지",
                "company_name": "피출자사",
                "stock_code": "000002",
            },
            {
                "receipt": "20260527000012",
                "entity_id": "PAR",
                "published_on": date(2026, 5, 27),
                "title": "전환사채권발행결정",
                "company_name": "모기업",
                "stock_code": "000001",
            },
        ],
        events=[
            DisclosureEventNode(
                rcept_no="20260525000010", entity_id="SUB", event_code="MAJOR_CONTRACT",
                disclosed_date=date(2026, 5, 25), report_nm="단일판매ㆍ공급계약체결",
            ),
            DisclosureEventNode(
                rcept_no="20260527000012", entity_id="PAR", event_code="DILUTIVE_CB_BW",
                disclosed_date=date(2026, 5, 27), report_nm="전환사채권발행결정",
            ),
        ],
        supply_orders=[
            {
                "contract_key": "NEW1",
                "rcept_no": "20260525000010",
                "supplier_entity_id": "SUB",
                "amount_krw": 1_000_000_000_000,
                "change": "NEW",
                "change_amount_krw": None,
                "valid_from": "2026-06-01",
                "valid_to": "2028-06-01",
                "disclosed_from": "2026-05-25",
                "disclosed_to": None,
            },
            {
                "contract_key": "END1",
                "rcept_no": "20260526000011",
                "supplier_entity_id": "SUB",
                "amount_krw": 500_000_000_000,
                "change": "END",
                "change_amount_krw": -500_000_000_000,
                "valid_from": "2025-01-01",
                "valid_to": "2026-05-25",
                "disclosed_from": "2026-05-26",
                "disclosed_to": None,
            },
        ],
        financing_terms={
            "20260527000012": {
                "rcept_no": "20260527000012",
                "event_code": "DILUTIVE_CB_BW",
                "issue_amount_eok": 5000.0,
                "dilution_pct": 8.0,
                "issue_method": "사모",
            }
        },
    )

    assert market_regime(data.index, as_of) == "BEAR"

    payload = build_decision_input(data, as_of, include_financials=True)
    eq_fact = payload["ontology"]["equity"]["facts"][0]
    assert eq_fact["control_status"] == "CONFIRMED_CONTROL"
    assert eq_fact["book_value_eok"] == 10000.0
    assert eq_fact["book_value_to_holder_equity_pct"] == 10.0
    assert eq_fact["attributable_net_income_eok"] == 800.0

    le_by_rcp = {e["receipt"]: e for e in payload["ontology"]["linked_events"]}
    new_ev = le_by_rcp["20260525000010"]
    assert new_ev["economic_impact"]["attributable_change_eok"] == 4000.0
    assert new_ev["economic_impact"]["impact_to_target_rev_pct"] == 4.0
    assert "MAJOR_CONTRACT:피출자사:매출노출1%+" in linked_event_families(new_ev)

    end_ev = le_by_rcp["20260526000011"]
    assert end_ev["signal"] == "RISK" and end_ev["economic_impact"]["contract_change_eok"] == -5000.0

    rev_ev = le_by_rcp["20260527000012"]
    assert "equity_book_value_eok" not in rev_ev["economic_impact"]

    # 1) 과거 검증과 실시간 필터의 단일 규칙 검증:
    # edge_evidence 비어 있거나, 10일 초과거나, 원공시(originals) 미확인 MAJOR_CONTRACT는 모두 차단!
    originals = {r["rcept_no"]: r for r in data.supply_orders if r.get("change") == "NEW"}
    bad_no_edge = {**new_ev, "edge_evidence": []}
    bad_stale = {**new_ev, "date": "2026-05-10"}
    bad_no_orig = {**new_ev, "receipt": "20260525999999"}
    for bad in (bad_no_edge, bad_stale, bad_no_orig):
        assert eligible_linked_event_families(bad, as_of=as_of, originals=originals) == []
        assert filter_verified_linked_events(
            [bad], {"MAJOR_CONTRACT:피출자사"}, as_of=as_of, originals=originals,
        ) == []

    # 2) 국면별 필터 검증: BEAR 허용 시 BEAR에서는 전달, BULL에서는 차단
    kept_bear = filter_verified_linked_events(
        payload["ontology"]["linked_events"], [], as_of=as_of, originals=originals,
        regime="BEAR", regime_allowed={"BULL": [], "BEAR": ["MAJOR_CONTRACT:피출자사:매출노출1%+"]},
    )
    assert [e["receipt"] for e in kept_bear] == ["20260525000010"]
    assert kept_bear[0]["verified_regime"] == "BEAR"
    kept_bull = filter_verified_linked_events(
        payload["ontology"]["linked_events"], [], as_of=as_of, originals=originals,
        regime="BULL", regime_allowed={"BULL": [], "BEAR": ["MAJOR_CONTRACT:피출자사:매출노출1%+"]},
    )
    assert kept_bull == []

    # 3) simulate_monthly에서도 동일하게 BEAR 국면 검증 통과 신호만 전달
    sim = simulate_monthly(
        data, mock_plan, Decimal("0.0025"), model="mock", mode="mock",
        decision_dates=(d1, d2),
        regime_verified_signal_families={"BULL": [], "BEAR": ["MAJOR_CONTRACT:피출자사:매출노출1%+"]},
    )
    delivered = sim["timeline"][0]["agents"]["ontology"]["input"]["ontology"]["linked_events"]
    assert [e["receipt"] for e in delivered] == ["20260525000010"]


def test_post_as_of_url_detection_and_evidence_rejection() -> None:
    as_of = date(2026, 6, 10)
    assert extract_url_dates("https://news.test/2026-06-10/a") == [date(2026, 6, 10)]
    assert not is_post_as_of_url("https://news.test/2026-06-10/a", as_of)
    assert is_post_as_of_url("https://news.test/2026-07-13/crash", as_of)
    assert is_post_as_of_url("https://files.test/2026/06/18/report.pdf", as_of)
    assert is_post_as_of_url("https://samara.kr/disclosure/20260728800429", as_of)

    future_url = "https://news.test/2026-07-13/future-leak"
    timely_url = "https://news.test/2026-06-09/timely"
    plan = ActionPlan(
        actions=[
            Action(entity_id="A", action="BUY", target_weight_pct=10, rationale="future only", cited_evidence=[future_url]),
            Action(entity_id="B", action="BUY", target_weight_pct=10, rationale="timely", cited_evidence=[future_url, timely_url]),
        ]
    )
    accepted, flags = _audit_evidence(plan, {"as_of": "2026-06-10"}, (future_url, timely_url))
    assert [(a.entity_id, a.cited_evidence) for a in accepted] == [("B", [timely_url])]
    assert {(f["entity_id"], f["reason"]) for f in flags} == {
        ("A", "post_as_of_url"), ("A", "no_verified_evidence"), ("B", "post_as_of_url"),
    }


def test_forward_validation_enforces_kst_cutoff_no_preloaded_prices_mode_lock_and_tamper_detection(tmp_path: Path) -> None:
    uni_path = tmp_path / "universe.yaml"
    uni_path.write_text(
        yaml.safe_dump(
            {
                "as_of_date": "2026-12-10",
                "watch_universe": [
                    {"corp_code": "00100001", "stock_code": "100001", "name": "알파"},
                    {"corp_code": "00200002", "stock_code": "200002", "name": "베타"},
                ],
            },
            allow_unicode=True,
        ),
        encoding="utf-8",
    )

    # 1) 과거 시작일, 사후 유니버스, 장 개시(09:00 KST) 이후 마감 시각 거부
    with pytest.raises(ValueError, match="과거 소급 시작은 금지"):
        init_forward_experiment(
            tmp_path / "bad_past", universe_file=uni_path,
            start_date=date(2026, 12, 12), end_date=date(2027, 1, 1),
            mode="mock", require_verified_signals=False,
            now_kst=datetime(2026, 12, 15, 8, 0, tzinfo=KST),
        )
    with pytest.raises(ValueError, match="유니버스 확정일"):
        init_forward_experiment(
            tmp_path / "bad_uni", universe_file=uni_path,
            start_date=date(2026, 12, 5), end_date=date(2027, 1, 1),
            mode="mock", require_verified_signals=False,
            now_kst=datetime(2026, 12, 1, 8, 0, tzinfo=KST),
        )
    with pytest.raises(ValueError, match="장 개시"):
        init_forward_experiment(
            tmp_path / "bad_cutoff", universe_file=uni_path,
            start_date=date(2026, 12, 15), end_date=date(2026, 12, 22),
            mode="mock", decision_cutoff_kst="09:05", require_verified_signals=False,
            now_kst=datetime(2026, 12, 13, 8, 0, tzinfo=KST),
        )

    # 2) 정상 사전 고정 (mock 모드 고정, 08:50 KST 마감)
    exp_dir = tmp_path / "fwd_run"
    manifest = init_forward_experiment(
        exp_dir, universe_file=uni_path,
        start_date=date(2026, 12, 15), end_date=date(2026, 12, 22),
        rebalance_days=[15], mode="mock", decision_cutoff_kst="08:50",
        require_verified_signals=True,
        now_kst=datetime(2026, 12, 13, 8, 0, tzinfo=KST),
    )
    assert manifest["mode"] == "mock" and manifest["model"] == "mock"
    assert manifest["decision_cutoff_kst"] == "08:50"

    q = lambda day, px: Quote(day, Decimal(px), Decimal(px), True)
    data_pre = MonthlyData(
        universe=("00100001", "00200002"),
        quotes={
            "00100001": [q(date(2026, 12, 14), 100_000)],
            "00200002": [q(date(2026, 12, 14), 50_000)],
        },
        index={date(2026, 12, 14): Decimal(2500)},
        company_names={"00100001": "알파", "00200002": "베타"},
    )
    data_post = MonthlyData(
        universe=("00100001", "00200002"),
        quotes={
            "00100001": [q(date(2026, 12, 14), 100_000), q(date(2026, 12, 15), 100_000), q(date(2026, 12, 22), 110_000)],
            "00200002": [q(date(2026, 12, 14), 50_000), q(date(2026, 12, 15), 50_000), q(date(2026, 12, 22), 55_000)],
        },
        index={date(2026, 12, 14): Decimal(2500), date(2026, 12, 15): Decimal(2500), date(2026, 12, 22): Decimal(2600)},
        company_names={"00100001": "알파", "00200002": "베타"},
    )

    # 3) 모드 혼입 거부, 장 마감 전/장 개시 후 KST 시각 거부, 체결일 종가 사전 적재 시 거부!
    with pytest.raises(ValueError, match="고정되어 있습니다"):
        record_forward_decision(exp_dir, data_pre, mock=False, now_kst=datetime(2026, 12, 15, 8, 30, tzinfo=KST))
    with pytest.raises(ValueError, match="장 마감"):
        record_forward_decision(exp_dir, data_pre, now_kst=datetime(2026, 12, 14, 15, 0, tzinfo=KST))
    with pytest.raises(ValueError, match="결정 마감 시각"):
        record_forward_decision(exp_dir, data_pre, now_kst=datetime(2026, 12, 15, 8, 55, tzinfo=KST))
    with pytest.raises(ValueError, match="체결 가격이 존재하는 사후 환경"):
        record_forward_decision(exp_dir, data_post, now_kst=datetime(2026, 12, 15, 8, 30, tzinfo=KST))

    # 4) 결정일 장 개시 전(08:30 KST) + 체결가 미도착 환경에서 정상 봉인
    rec = record_forward_decision(exp_dir, data_pre, now_kst=datetime(2026, 12, 15, 8, 30, tzinfo=KST))
    assert rec["decision_date"] == "2026-12-15" and rec["mode"] == "mock"
    assert rec["recorded_at_kst"].startswith("2026-12-15T08:30:00+09:00")

    # 5) 체결 종가 도착 후 정산 + summary['mode'] 및 report.md MOCK 구분 확인
    settled = settle_forward_experiment(exp_dir, data_post)
    assert settled["mode"] == "mock" and settled["settled_decisions"] == 1 and settled["complete"] is True
    report_txt = (exp_dir / "report.md").read_text(encoding="utf-8")
    assert "[MOCK]" in report_txt and "실제 GPT 성과가 아닙니다" in report_txt

    # 6) 봉인된 결정 파일 사후 변조 시 해시 검증 즉시 실패
    dec_path = exp_dir / "decisions" / "2026-12-15.json"
    tampered = json.loads(dec_path.read_text(encoding="utf-8"))
    tampered["agents"]["ontology"]["actions"] = []
    dec_path.write_text(json.dumps(tampered, ensure_ascii=False), encoding="utf-8")
    with pytest.raises(ValueError, match="사후 변조"):
        settle_forward_experiment(exp_dir, data_post)
