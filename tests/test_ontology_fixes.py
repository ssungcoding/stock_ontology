from __future__ import annotations

from datetime import date
from decimal import Decimal

from eval.source_verified_portfolio import build_source_verified_cards
from ontology.validator import DisclosureEventNode, EntityNode, EquityHoldingNode
from src.backtest.monthly_data import MonthlyData, Quote, build_decision_input
from src.backtest.monthly_sim import known_evidence
from src.ingestion.opendart import _decode_xml_bytes
from src.lake.collateral_contracts import parse_collateral_filing
from src.lake.contract_parser import apply_bitemporal_contract_revisions, parse_credit_contract_xml
from src.lake.entity_linking import EntityLinker
from src.lake.supply_contracts import (
    SupplyFiling,
    SupplyParties,
    build_supply_contracts,
    build_supply_orders,
    parse_supply_filing,
)


def test_source_verified_cards_keep_provenance_and_contract_horizon() -> None:
    receipt = "20260501000001"
    share_proof = "20260401000001"
    verified = {"event_code": "MAJOR_CONTRACT", "title": "공급계약", "edge_evidence": [share_proof]}
    summary = {"entity_id": "supplier", "linked_risk_events": 1,
               "recent_3m_supply_orders": {"evidence": [receipt]}}
    easy = {
        "linked_events": [verified, {**verified, "event_code": None},
                          {**verified, "title": "공급계약(자회사의 주요경영사항)"}],
        "equity": {"facts": [{"evidence": [share_proof]}, {"evidence": ["20260401000002"]}]},
        "company_summaries": [summary],
    }
    source = {receipt: {"supplier_entity_id": "supplier", "amount_krw": 730,
                        "valid_from": "2027-01-01", "valid_to": "2029-01-01"}}
    cards = build_source_verified_cards(easy, source)
    assert cards["equity"]["facts"] == [{"evidence": [share_proof]}]
    assert cards["linked_events"] == [verified]
    item = cards["company_summaries"][0]
    assert "linked_risk_events" not in item
    terms = item["recent_3m_supply_orders"]["disclosed_terms"][0]
    assert (terms["start_date"], terms["annualized_notional_krw"], terms["receipt"]) == ("2027-01-01", 365, receipt)


def test_old_order_amendment_is_a_delta_and_never_a_fresh_order() -> None:
    seller = EntityNode(entity_id="a", entity_name="테스트", entity_type="Company")
    first = SupplyFiling(rcept_no="20250102000001", filed_entity_id="a", supplier=seller,
                         buyer=None, buyer_name="비공개", match_stage=None,
                         change="NEW", disclosed_on=date(2025, 1, 2), item="장비", amount_krw=100_000_000_000)
    amendment = first.model_copy(update={"change": "AMEND", "rcept_no": "20260520000001",
                                         "disclosed_on": date(2026, 5, 20), "amount_krw": 120_000_000_000,
                                         "references": (first.rcept_no,)})
    as_of = date(2026, 5, 31)
    quote = Quote(as_of, Decimal(100), Decimal(100), True)
    data = MonthlyData(universe=("a",), quotes={"a": [quote]}, index={as_of: Decimal(1000)},
                       company_names={"a": "테스트"}, supply_orders=build_supply_orders([first, amendment]))
    payload = build_decision_input(data, as_of, {}, with_ontology=True, initial_decision=True, fee_pct=.25)
    summary = payload["ontology"]["company_summaries"][0]
    assert "recent_3m_supply_orders" not in summary
    assert summary["recent_3m_supply_revisions"]["net_change_eok"] == 200
    assert amendment.rcept_no in known_evidence(payload)


def test_entity_linker_strips_footnotes_resolves_aliases_and_blocks_fuzzy_corruption() -> None:
    corp_master = [
        {"corp_code": "01596425", "corp_name": "SK스퀘어", "stock_code": "402340"},
        {"corp_code": "01931451", "corp_name": "에스스퀘어", "stock_code": ""},
        {"corp_code": "00164830", "corp_name": "HD한국조선해양", "stock_code": "009540"},
        {"corp_code": "01199879", "corp_name": "한국선박해양", "stock_code": ""},
        {"corp_code": "01599875", "corp_name": "메타플렉스", "stock_code": ""},
        {"corp_code": "00552008", "corp_name": "동강홀딩스", "stock_code": ""},
    ]
    linker = EntityLinker(corp_master)

    # 1) 각주 (주1), (*3), (상장), 개행 제거 후 NORMALIZED 정확 매칭
    fn = linker.link("㈜동강홀딩스(주1)")
    assert fn.matched_id == "00552008" and fn.match_stage == "NORMALIZED"

    # 2) 핵심 KOSPI 50 구사명/한글명 별칭 정확 연결 (과거 오연결 차단)
    sksq = linker.link("에스케이스퀘어(주)")
    assert sksq.matched_id == "01596425" and sksq.match_stage == "CROSS_ALIAS"
    hdksoe = linker.link("한국조선해양㈜")
    assert hdksoe.matched_id == "00164830" and hdksoe.match_stage == "CROSS_ALIAS"

    # 3) 유사도 0.82+ 타사(메타렉스 vs 메타플렉스)는 절대 타사 corp_code로 병합하지 않고 UnlistedEntity로 격리
    fuzzy = linker.link("주식회사 메타렉스")
    assert fuzzy.entity_type == "UnlistedEntity"
    assert fuzzy.matched_id.startswith("UL_")
    assert fuzzy.match_stage == "MANUAL_REVIEW"
    assert fuzzy.review_candidate_id == "01599875"


def test_cp949_xml_decoding_without_mojibake() -> None:
    raw = '<?xml version="1.0" encoding="euc-kr"?><DOCUMENT><TD>단일판매·공급계약체결</TD></DOCUMENT>'.encode("cp949")
    decoded = _decode_xml_bytes(raw)
    assert "단일판매" in decoded and "\ufffd" not in decoded


def test_credit_amendment_extracts_orig_date_and_rescues_pre_collection_extension() -> None:
    xml_amend = """
    <TABLE>
      <TR><TD>정정일자</TD><TD>2022-10-14</TD></TR>
      <TR><TD>2. 정정관련 공시서류제출일</TD><TD>2019-10-15</TD></TR>
      <TR><TD>정정항목</TD><TD>정정전</TD><TD>정정후</TD></TR>
      <TR><TD>1. 채무자</TD><TD>해외자회사SPC</TD></TR>
      <TR><TD>- 회사와의 관계</TD><TD>자회사</TD></TR>
      <TR><TD>2. 채권자</TD><TD>하나은행</TD></TR>
      <TR><TD>4. 채무보증내역</TD><TD>채무보증금액(원)</TD><TD>100,000,000,000</TD></TR>
      <TR><TD>자기자본대비(%)</TD><TD>5.5</TD></TR>
      <TR><TD>채무보증기간</TD><TD>시작일</TD><TD>2019-10-16</TD></TR>
      <TR><TD>종료일</TD><TD>2025-10-16</TD></TR>
    </TABLE>
    """
    linker = EntityLinker([{"corp_code": "00100001", "corp_name": "갑기업", "stock_code": "100001"}])
    node, _, _ = parse_credit_contract_xml(
        xml_amend,
        {
            "rcept_no": "20221014800001",
            "rcept_dt": "20221014",
            "corp_code": "00100001",
            "corp_name": "갑기업",
            "report_nm": "[기재정정]타인에대한채무보증결정",
        },
        linker,
    )
    assert node is not None
    assert node.counterparty_relation == "자회사"
    assert node.amended_orig_date == date(2019, 10, 15)

    # collection_start_date=2021-01-01이면 2019년 원공시 연장은 OK 승격, 미지정이면 기존처럼 ORPHAN_AMEND 격리
    rescued = apply_bitemporal_contract_revisions([node], collection_start_date=date(2021, 1, 1))
    assert rescued[0].parse_status == "OK" and rescued[0].contract_key.startswith("DEBT_GUARANTEE:PRE_2019-10-15_")
    quarantined = apply_bitemporal_contract_revisions([node])
    assert quarantined[0].parse_status == "NEEDS_REVIEW" and quarantined[0].contract_key.startswith("ORPHAN_AMEND:")


def test_supply_and_collateral_2cell_subsidiary_foreign_utility_and_anonymous_orders() -> None:
    parties = SupplyParties([
        {"corp_code": "00000001", "corp_name": "새한중공업", "stock_code": "100001"},
        {"corp_code": "00000002", "corp_name": "새한홀딩스", "stock_code": "100002"},
        {"corp_code": "00000003", "corp_name": "새한개발", "stock_code": ""},
    ])
    # 1) 2셀 자회사 헤더 ['자회사인', '(주)새한중공업'] + 해외 공기업 Statnett SF
    xml_sup = """
    <TABLE>
      <TR><TD>자회사인</TD><TD>(주)새한중공업</TD></TR>
      <TR><TD>1. 판매ㆍ공급계약 구분</TD><TD>공사수주</TD></TR>
      <TR><TD>- 체결계약명</TD><TD>초고압 변압기 공급</TD></TR>
      <TR><TD>3. 계약상대</TD><TD>노르웨이 송전청(Statnett SF)</TD></TR>
      <TR><TD>2. 계약내역</TD><TD>계약금액(원)</TD><TD>300,000,000,000</TD></TR>
      <TR><TD>5. 계약기간</TD><TD>시작일</TD><TD>2025-05-01</TD></TR>
      <TR><TD>종료일</TD><TD>2027-05-01</TD></TR>
    </TABLE>
    """
    f_named = parse_supply_filing(
        xml_sup,
        {"rcept_no": "20250502000001", "corp_code": "00000002", "report_nm": "단일판매ㆍ공급계약체결(자회사의 주요경영사항)"},
        parties,
    )
    assert f_named is not None
    assert f_named.supplier.entity_id == "00000001"
    assert f_named.buyer is not None and f_named.match_stage == "DISCLOSED_NAME"

    # 2) 익명 선주 수주는 그래프 엣지에선 제외하되 수주 원장(orders)엔 보존
    f_anon = parse_supply_filing(
        xml_sup.replace("노르웨이 송전청(Statnett SF)", "오세아니아 소재 선사"),
        {"rcept_no": "20250503000002", "corp_code": "00000002", "report_nm": "단일판매ㆍ공급계약체결(자회사의 주요경영사항)"},
        parties,
    )
    assert f_anon is not None and f_anon.buyer is None
    assert len(build_supply_contracts([f_named, f_anon])) == 1
    orders = build_supply_orders([f_named, f_anon])
    assert len(orders) == 2 and sum(1 for o in orders if not o["is_buyer_disclosed"]) == 1

    # 3) 담보 2셀 자회사 헤더 + 정정공시 상단 정정표 이후 하단 본문 파싱
    xml_col = """
    <TABLE>
      <TR><TD>자회사인</TD><TD>(주)새한중공업</TD></TR>
      <TR><TD>2. 정정관련 공시서류제출일</TD><TD>2025-01-05</TD></TR>
      <TR><TD>정정항목</TD><TD>정정전</TD><TD>정정후</TD></TR>
      <TR><TD>1. 채무자</TD><TD>새한개발(주)</TD></TR>
      <TR><TD>2. 채권자</TD><TD>국민은행</TD></TR>
      <TR><TD>4. 담보제공 내역</TD><TD>담보설정금액(원)</TD><TD>50,000,000,000</TD></TR>
      <TR><TD>담보제공재산</TD><TD>부동산</TD></TR>
      <TR><TD>담보제공기간</TD><TD>시작일</TD><TD>2025-01-05</TD></TR>
      <TR><TD>종료일</TD><TD>2027-01-05</TD></TR>
    </TABLE>
    """
    col = parse_collateral_filing(
        xml_col,
        {"rcept_no": "20250601000003", "corp_code": "00000002", "report_nm": "[기재정정]타인에대한담보제공결정(자회사의 주요경영사항)"},
        parties,
    )
    assert col is not None
    assert col.provider.entity_id == "00000001"
    assert col.debtor.entity_id == "00000003"
    assert col.amended_orig_date == date(2025, 1, 5)


def test_monthly_payload_includes_names_2hop_linked_events_industry_orders_and_pit_valuation() -> None:
    d0, as_of, fut = date(2026, 4, 30), date(2026, 5, 31), date(2026, 6, 1)
    data = MonthlyData(
        universe=("U1", "U2"),
        quotes={
            "U1": [Quote(d0, Decimal(100_000), Decimal(100_000), True), Quote(as_of, Decimal(110_000), Decimal(110_000), True)],
            "U2": [Quote(d0, Decimal(50_000), Decimal(50_000), True), Quote(as_of, Decimal(60_000), Decimal(60_000), True)],
        },
        index={d0: Decimal(2500), as_of: Decimal(2600)},
        company_names={"U1": "알파전자", "U2": "베타반도체"},
        entity_directory={
            "U1": {"name": "알파전자", "entity_type": "Company", "stock_code": "000001"},
            "U2": {"name": "베타반도체", "entity_type": "Company", "stock_code": "000002"},
            "MID": {"name": "알파홀딩스", "entity_type": "UnlistedEntity", "stock_code": None},
            "AFF2": {"name": "알파소재", "entity_type": "Company", "stock_code": "000003"},
            "UL_OWNER": {"name": "홍길동", "entity_type": "UnlistedEntity", "stock_code": None},
        },
        filings=[
            {"receipt": "20260520000001", "entity_id": "AFF2", "published_on": date(2026, 5, 20), "title": "유상증자결정", "company_name": "알파소재", "stock_code": "000003"},
            {"receipt": "20260520000002", "entity_id": "NEW", "published_on": date(2026, 5, 20), "title": "유상증자결정", "company_name": "신규관계사", "stock_code": ""},
            {"receipt": "20260601000099", "entity_id": "AFF2", "published_on": fut, "title": "회생절차 개시신청", "company_name": "알파소재", "stock_code": "000003"},
        ],
        events=[
            DisclosureEventNode(rcept_no="20260520000001", entity_id="AFF2", event_code="PAID_IN_CAPITAL", disclosed_date=date(2026, 5, 20), report_nm="유상증자결정"),
            DisclosureEventNode(rcept_no="20260601000099", entity_id="AFF2", event_code="REHAB_FILING", disclosed_date=fut, report_nm="회생절차 개시신청"),
        ],
        holdings=[
            EquityHoldingNode(holding_id="H1", holder_entity_id="MID", target_entity_id="U1", stake_pct=40.0, relation_type="SUB", rcept_no="20260331000001", match_stage="EXACT", valid_from=date(2026, 3, 31), valid_to=date(2026, 5, 24)),
            EquityHoldingNode(holding_id="H1L", holder_entity_id="MID", target_entity_id="U1", stake_pct=60.0, relation_type="SUB", rcept_no="20260525000001", match_stage="EXACT", valid_from=date(2026, 5, 25)),
            EquityHoldingNode(holding_id="H2", holder_entity_id="MID", target_entity_id="AFF2", stake_pct=50.0, relation_type="SUB", rcept_no="20260331000002", match_stage="EXACT", valid_from=date(2026, 3, 31)),
            EquityHoldingNode(holding_id="H3", holder_entity_id="UL_OWNER", target_entity_id="U1", stake_pct=15.0, relation_type="MAJOR_SHAREHOLDER", rcept_no="20260331000003", match_stage="UNLISTED_FALLBACK", valid_from=date(2026, 3, 31)),
            EquityHoldingNode(holding_id="H4", holder_entity_id="MID", target_entity_id="NEW", stake_pct=60.0, relation_type="SUB", rcept_no="20260525000002", match_stage="EXACT", valid_from=date(2026, 5, 25)),
        ],
        industries=[
            {"entity_id": "U1", "observed_on": None, "induty_code": "26110", "industry_name": "반도체 제조업"},
            {"entity_id": "U2", "observed_on": None, "induty_code": "26110", "industry_name": "반도체 제조업"},
        ],
        financials=[
            {
                "entity_id": "U1", "bsns_year": 2025, "reprt_code": "11011", "period_label": "2025-연간(4Q)",
                "fs_div": "CFS", "rcept_no": "20260320000001", "disclosed_date": "2026-03-20",
                "revenue_krw": 10_000_000_000_000, "operating_income_krw": 1_500_000_000_000,
                "net_income_krw": 1_100_000_000_000, "equity_krw": 5_500_000_000_000,
                "debt_ratio_pct": 40.0, "op_margin_pct": 15.0, "shares_outstanding": 100_000_000,
            },
        ],
        supply_orders=[
            {
                "contract_key": "ORD1", "rcept_no": "20260515000010", "supplier_entity_id": "U1", "supplier_name": "알파전자",
                "buyer_entity_id": None, "buyer_name": "오세아니아 소재 선사", "is_buyer_disclosed": False,
                "item": "LNG선 4척", "amount_krw": 1_200_000_000_000,
                "valid_from": "2026-05-15", "valid_to": "2028-05-15", "disclosed_from": "2026-05-15", "disclosed_to": None,
            },
        ],
    )

    payload = build_decision_input(
        data, as_of, {}, with_ontology=True, initial_decision=True, fee_pct=0.25, include_financials=True,
    )
    # 1) Benchmark context & PIT valuation (mcap = 110,000 * 1e8 = 11조 = 110,000억, PER = 10.0, PBR = 2.0)
    assert payload["benchmark_context"]["kospi_return_1m_pct"] == 4.0
    fin = payload["financials"][0]
    assert fin["market_cap_eok"] == 110000.0 and fin["per"] == 10.0 and fin["pbr"] == 2.0

    # 2) Named equity facts & Individual classification
    eq_facts = payload["ontology"]["equity"]["facts"]
    owner_fact = next(f for f in eq_facts if f["from"] == "UL_OWNER")
    assert owner_fact["from_name"] == "홍길동" and owner_fact["from_type"] == "Individual"

    # 3) Industry + sector peer 1M return (U1 peer = U2 +20.0%)
    ind_u1 = next(x for x in payload["ontology"]["industry"] if x["entity_id"] == "U1")
    assert ind_u1["industry_name"] == "반도체 제조업" and ind_u1["sector_peer_1m_ret_pct"] == 20.0

    # 4) 2-hop linked event (AFF2 -> MID -> U1) included, future 6/1 event strictly excluded!
    le = payload["ontology"]["linked_events"]
    assert len(le) == 1
    assert le[0]["target_entity_id"] == "U1" and le[0]["source_entity_id"] == "AFF2"
    assert le[0]["receipt"] == "20260520000001" and le[0]["event_code"] == "PAID_IN_CAPITAL"
    assert le[0]["edge_evidence"] == ["20260331000001", "20260331000002"]
    assert "40%" in le[0]["relation"]

    # 5) Anonymous supply order preserved in company_summaries & accepted in known_evidence
    cs_u1 = next(x for x in payload["ontology"]["company_summaries"] if x["entity_id"] == "U1")
    assert cs_u1["recent_3m_supply_orders"]["total_eok"] == 12000.0
    ev = known_evidence(payload)
    assert "20260520000001" in ev and "20260515000010" in ev and "20260601000099" not in ev
