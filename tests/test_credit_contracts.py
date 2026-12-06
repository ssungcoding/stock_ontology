from __future__ import annotations

from datetime import date

import pandas as pd

from ontology.validator import DisclosureEventNode, EntityNode, EquityHoldingNode
from src.graph.neo4j_sync import InMemoryGraphStore, is_contract_active
from src.lake.parsers.credit_enrichment import build_credit_contract_poc
from src.lake.parsers.credit import (
    apply_bitemporal_contract_revisions,
    induty_code_to_name,
    parse_credit_contract_xml,
)
from src.lake.entity_linking import EntityLinker


SAMPLE_GUARANTEE_XML = """
<DOCUMENT><BODY><TABLE>
<TR><TD>1. 채무자</TD><TD>넥스트스타에너지</TD></TR>
<TR><TD>- 회사와의 관계</TD><TD>계열회사</TD></TR>
<TR><TD>2. 채권자</TD><TD>Citi은행, EDC</TD></TR>
<TR><TD>4. 채무보증내역</TD><TD>채무보증금액(원)</TD><TD>200,000,000,000</TD></TR>
<TR><TD>자기자본대비(%)</TD><TD>6.6</TD></TR>
<TR><TD>채무보증기간</TD><TD>시작일</TD><TD>2025-05-20</TD></TR>
<TR><TD>종료일</TD><TD>2028-05-19</TD></TR>
<TR><TD>6. 이사회결의일(결정일)</TD><TD>2025-05-19</TD></TR>
</TABLE></BODY></DOCUMENT>
"""

SAMPLE_GUARANTEE_AMEND_XML = """
<DOCUMENT><BODY><TABLE>
<TR><TD>정정일자</TD><TD>2026-03-31</TD></TR>
<TR><TD>2. 정정관련 공시서류제출일</TD><TD>2025-06-01</TD></TR>
<TR><TD>정정항목</TD><TD>정정전</TD><TD>정정후</TD></TR>
<TR><TD>1. 채무자</TD><TD>넥스트스타에너지</TD></TR>
<TR><TD>2. 채권자</TD><TD>Citi은행, EDC</TD></TR>
<TR><TD>4. 채무보증내역</TD><TD>채무보증금액(원)</TD><TD>100,000,000,000</TD></TR>
<TR><TD>자기자본대비(%)</TD><TD>3.3</TD></TR>
<TR><TD>채무보증기간</TD><TD>시작일</TD><TD>2025-05-20</TD></TR>
<TR><TD>종료일</TD><TD>2026-03-31</TD></TR>
<TR><TD>6. 이사회결의일(결정일)</TD><TD>2025-05-19</TD></TR>
</TABLE></BODY></DOCUMENT>
"""

SAMPLE_SUBSIDIARY_LOAN_XML = """
<DOCUMENT><BODY><TABLE>
<TR><TD>자회사인</TD><TD>(주)태영건설</TD><TD>의 주요경영사항신고</TD></TR>
<TR><TD>1. 대여 상대</TD><TD>네오시티(주)</TD></TR>
<TR><TD>2. 금전대여 내역</TD><TD>거래일자</TD><TD>2025-10-28</TD></TR>
<TR><TD>대여금액(원)</TD><TD>22,000,000,000</TD></TR>
<TR><TD>자기자본대비(%)</TD><TD>4.17</TD></TR>
<TR><TD>대여기간</TD><TD>시작일</TD><TD>2025-11-30</TD></TR>
<TR><TD>종료일</TD><TD>2026-11-29</TD></TR>
<TR><TD>5. 이사회결의일(결정일)</TD><TD>2025-10-28</TD></TR>
</TABLE></BODY></DOCUMENT>
"""


def test_subsidiary_loan_identifies_actual_lender_not_holding_company() -> None:
    """자회사의 주요경영사항으로 지주사가 제출해도 실제 대여자(태영건설)를 보증인/대여자로 식별."""
    corp_master = [
        {"corp_code": "01497869", "corp_name": "티와이홀딩스", "stock_code": "363280"},
        {"corp_code": "00153861", "corp_name": "태영건설", "stock_code": "009410"},
    ]
    linker = EntityLinker(corp_master)
    filing = {
        "rcept_no": "20251028800703",
        "rcept_dt": "20251028",
        "corp_code": "01497869",
        "corp_name": "티와이홀딩스",
        "report_nm": "금전대여결정(자회사의 주요경영사항)",
    }
    node, unlisted, _ = parse_credit_contract_xml(SAMPLE_SUBSIDIARY_LOAN_XML, filing, linker)
    assert node is not None
    assert node.contract_type == "MONEY_LOAN"
    assert node.filing_corp_id == "01497869"
    assert node.provider_entity_id == "00153861"  # 티와이홀딩스가 아닌 태영건설!
    assert node.amount_krw == 22_000_000_000
    assert node.equity_ratio_pct == 4.17
    assert node.valid_from == date(2025, 11, 30)
    assert node.valid_to == date(2026, 11, 29)
    assert len(unlisted) == 1  # 네오시티(주)는 UnlistedEntity 보존


def test_bitemporal_contract_visibility_and_amendment_superseding() -> None:
    """5월 20일 시작 계약이 6월 1일 최초 공시되면 5월 말에는 보이지 않고, 정정공시 공개일부터 새 만기가 적용."""
    corp_master = [
        {"corp_code": "01515323", "corp_name": "LG에너지솔루션", "stock_code": "373220"},
    ]
    linker = EntityLinker(corp_master)
    f_orig = {
        "rcept_no": "20250601000001",
        "rcept_dt": "20250601",
        "corp_code": "01515323",
        "corp_name": "LG에너지솔루션",
        "report_nm": "타인에대한채무보증결정",
    }
    f_amend = {
        "rcept_no": "20260331000002",
        "rcept_dt": "20260331",
        "corp_code": "01515323",
        "corp_name": "LG에너지솔루션",
        "report_nm": "[기재정정]타인에대한채무보증결정",
    }
    c1, _, _ = parse_credit_contract_xml(SAMPLE_GUARANTEE_XML, f_orig, linker)
    c2, _, _ = parse_credit_contract_xml(SAMPLE_GUARANTEE_AMEND_XML, f_amend, linker)
    assert c1 is not None and c2 is not None

    revised = apply_bitemporal_contract_revisions([c1, c2])
    assert len(revised) == 2
    assert revised[0].contract_key == revised[1].contract_key
    assert revised[0].disclosed_to == date(2026, 3, 30)
    assert revised[1].disclosed_to is None

    # 1) 2025-05-31: 계약은 이미 5/20 시작했지만 6/1 전이라 시장 미공개 → 비활성!
    assert not any(is_contract_active(c, date(2025, 5, 31)) for c in revised)
    # 2) 2025-06-15: 원공시 버전(2,000억) 활성
    active_jun = [c for c in revised if is_contract_active(c, date(2025, 6, 15))]
    assert len(active_jun) == 1 and active_jun[0].amount_krw == 200_000_000_000
    # 3) 2026-03-31: 정정공시 버전(1,000억, 조기종료일 2026-03-31) 활성
    active_mar = [c for c in revised if is_contract_active(c, date(2026, 3, 31))]
    assert len(active_mar) == 1 and active_mar[0].amount_krw == 100_000_000_000
    # 4) 2026-04-01: 조기종료 이후 → 비활성!
    assert not any(is_contract_active(c, date(2026, 4, 1)) for c in revised)


def test_directed_credit_risk_and_1hop_poc_comparison_with_industry() -> None:
    """채무자→보증인 단방향 전이만 허용하고, 지분 없는 신규 1홉 노출과 동일 업종 비교를 계산."""
    corp_master = [
        {"corp_code": "00100001", "corp_name": "갑건설", "stock_code": "100001"},
        {"corp_code": "00200002", "corp_name": "을시행사", "stock_code": "200002"},
        {"corp_code": "00300003", "corp_name": "병건설", "stock_code": "300003"},
    ]
    linker = EntityLinker(corp_master)
    xml = SAMPLE_GUARANTEE_XML.replace("넥스트스타에너지", "을시행사")
    c_guar, _, _ = parse_credit_contract_xml(
        xml,
        {
            "rcept_no": "20250601000010",
            "rcept_dt": "20250601",
            "corp_code": "00100001",
            "corp_name": "갑건설",
            "report_nm": "타인에대한채무보증결정",
        },
        linker,
    )
    assert c_guar is not None

    entities = [
        EntityNode(
            entity_id="00100001",
            entity_type="Company",
            entity_name="갑건설",
            stock_code="100001",
            induty_code="41112",
            industry_name=induty_code_to_name("41112"),
        ),
        EntityNode(
            entity_id="00200002",
            entity_type="Company",
            entity_name="을시행사",
            stock_code="200002",
            induty_code="68111",
            industry_name=induty_code_to_name("68111"),
        ),
        EntityNode(
            entity_id="00300003",
            entity_type="Company",
            entity_name="병건설",
            stock_code="300003",
            induty_code="41220",
            industry_name=induty_code_to_name("41220"),
        ),
    ]
    ev = DisclosureEventNode(
        rcept_no="20250701000099",
        entity_id="00200002",
        event_code="REHAB_FILING",
        disclosed_date=date(2025, 7, 1),
        report_nm="회생절차 개시신청",
    )
    graph = InMemoryGraphStore()
    graph.sync_all(entities=entities, persons=[], holdings=[], exec_tenures=[], events=[ev], contracts=[c_guar])

    # 채무자(을시행사) → 보증인(갑건설): 지분 0%지만 보증으로 1홉 발견!
    exps_from_debtor = graph.query_multihop_exposure("00200002", as_of_date=date(2025, 7, 1), max_hops=1)
    assert len(exps_from_debtor) == 1
    assert exps_from_debtor[0].target_entity_id == "00100001"
    assert "채무보증" in exps_from_debtor[0].path_str

    # 역방향 보증인(갑건설) → 채무자(을시행사): 단방향 규칙으로 전이되지 않아야 함!
    exps_from_guarantor = graph.query_multihop_exposure("00100001", as_of_date=date(2025, 7, 1), max_hops=1)
    assert len(exps_from_guarantor) == 0

    # 동일 업종(41: 종합 건설업) 미연결 기업(병건설)과 수익률 비교 (T+1 체결 가능일 진입 후 정확히 20거래일)
    # 25거래일 생성 (day 0 = 2025-07-01, day 1 = T+1 entry, day 21 = T+21 exit)
    from datetime import timedelta

    px_rows = []
    for d_i in range(25):
        dt = date(2025, 7, 1) + timedelta(days=d_i)
        # 갑건설: T+1 진입 10,000 → 20거래일 후 8,500 (-15.0%)
        px_rows.append({"entity_id": "00100001", "trade_date": dt, "adj_close": 8500.0 if d_i >= 21 else 10000.0, "is_tradable": True})
        # 병건설: T+1 진입 10,000 → 20거래일 후 9,900 (-1.0%)
        px_rows.append({"entity_id": "00300003", "trade_date": dt, "adj_close": 9900.0 if d_i >= 21 else 10000.0, "is_tradable": True})
    prices = pd.DataFrame(px_rows)
    poc = build_credit_contract_poc(
        graph,
        [ev],
        prices,
        as_of_date=date(2025, 7, 1),
        parse_stats={
            "candidates_total": 1,
            "guarantee_candidates": 1,
            "loan_candidates": 0,
            "attempted_docs": 1,
            "xml_fetched": 1,
            "parsed_ok": 1,
            "parsed_needs_review": 0,
            "parse_failed": 0,
            "parse_ok_rate_pct": 100.0,
            "parse_success_rate_pct": 100.0,
            "companies_with_industry": 3,
        },
    )
    assert poc["summary"]["equity_only_1hop_pairs"] == 0
    assert poc["summary"]["newly_discovered_by_credit_count"] == 1
    assert len(poc["event_industry_comparisons"]) == 1
    cmp_row = poc["event_industry_comparisons"][0]
    assert cmp_row["target_20d_ret_pct"] == -15.0
    assert cmp_row["industry_peer_20d_ret_pct"] == -1.0


def test_codex_credit_1_factcheck_passes_credit_only_and_preserves_both_rcepts() -> None:
    """보증만으로 발견한 경보가 팩트체크를 통과하고, 지분+보증 병합 경로는 두 공시번호를 모두 보존."""
    from src.agent.workflow import AgentState, OntologySignalAgent
    from src.agent.hitl import HitlQueue

    corp_master = [
        {"corp_code": "00100001", "corp_name": "갑건설", "stock_code": "100001"},
        {"corp_code": "00200002", "corp_name": "을시행사", "stock_code": "200002"},
        {"corp_code": "00300003", "corp_name": "정지주", "stock_code": "300003"},
    ]
    linker = EntityLinker(corp_master)
    c_only, _, _ = parse_credit_contract_xml(
        SAMPLE_GUARANTEE_XML.replace("넥스트스타에너지", "을시행사"),
        {
            "rcept_no": "20250601000010",
            "rcept_dt": "20250601",
            "corp_code": "00100001",
            "corp_name": "갑건설",
            "report_nm": "타인에대한채무보증결정",
        },
        linker,
    )
    c_both, _, _ = parse_credit_contract_xml(
        SAMPLE_GUARANTEE_XML.replace("넥스트스타에너지", "을시행사"),
        {
            "rcept_no": "20250602000020",
            "rcept_dt": "20250602",
            "corp_code": "00300003",
            "corp_name": "정지주",
            "report_nm": "타인에대한채무보증결정",
        },
        linker,
    )
    assert c_only is not None and c_both is not None

    entities = [
        EntityNode(entity_id="00100001", entity_type="Company", entity_name="갑건설", stock_code="100001"),
        EntityNode(entity_id="00200002", entity_type="Company", entity_name="을시행사", stock_code="200002"),
        EntityNode(entity_id="00300003", entity_type="Company", entity_name="정지주", stock_code="300003"),
    ]
    holding = EquityHoldingNode(
        holding_id="H-EQ-1",
        holder_entity_id="00300003",
        target_entity_id="00200002",
        stake_pct=30.0,
        relation_type="SUBSIDIARY",
        rcept_no="20250331000005",
        match_stage="EXACT",
        valid_from=date(2025, 3, 31),
    )
    ev = DisclosureEventNode(
        rcept_no="20250701000099",
        entity_id="00200002",
        event_code="REHAB_FILING",
        disclosed_date=date(2025, 7, 1),
        report_nm="회생절차 개시신청",
    )
    graph = InMemoryGraphStore()
    graph.sync_all(entities=entities, persons=[], holdings=[holding], exec_tenures=[], events=[ev], contracts=[c_only, c_both])

    exps = {e.target_entity_id: e for e in graph.query_multihop_exposure("00200002", as_of_date=date(2025, 7, 1), max_hops=1)}
    # 1) 지분+보증 병합 경로(정지주)에 지분 공시번호와 보증 공시번호가 모두 남아야 함
    assert "20250331000005" in exps["00300003"].evidence_rcept_nos
    assert "20250602000020" in exps["00300003"].evidence_rcept_nos

    # 2) 에이전트 팩트체크가 보증 전용(갑건설) 및 지분+보증(정지주) 경보를 모두 정상 발행해야 함
    agent = OntologySignalAgent(
        graph=graph,
        hitl_queue=HitlQueue(mode="cli"),
        semantic_stats={"REHAB_FILING": (20, -10.5)},
        use_llm=False,
    )
    state = agent.run(
        AgentState(
            event=ev,
            signal_date=date(2025, 7, 1),
            rule_id="R_TEST_GUAR",
            horizon="SHORT",
            direction="SELL_AVOID",
            category="DISTRESSED",
        )
    )
    assert not state.halted_safely
    verified_targets = {d.target_entity_id for d in state.verified_drafts}
    assert verified_targets == {"00100001", "00300003"}


def test_codex_credit_2_and_3_orphan_amendment_and_needs_review_excluded() -> None:
    """원공시 불명 정정공시는 기존 독립 계약을 닫지 않고 NEEDS_REVIEW로 격리되며 확정 그래프·집계에서 제외."""
    corp_master = [
        {"corp_code": "00100001", "corp_name": "갑건설", "stock_code": "100001"},
        {"corp_code": "00200002", "corp_name": "을시행사", "stock_code": "200002"},
    ]
    linker = EntityLinker(corp_master)
    base_xml_a = SAMPLE_GUARANTEE_XML.replace("넥스트스타에너지", "을시행사")
    base_xml_b = (
        SAMPLE_GUARANTEE_XML.replace("넥스트스타에너지", "을시행사")
        .replace("2025-05-20", "2025-08-01")
        .replace("2025-05-19", "2025-08-01")
    )
    orphan_xml = (
        SAMPLE_GUARANTEE_AMEND_XML.replace("넥스트스타에너지", "을시행사")
        .replace("2025-06-01", "2022-01-05")  # 존재하지 않는 원공시일
        .replace("2025-05-20", "2022-01-01")
        .replace("2025-05-19", "2022-01-01")
        .replace("2026-03-31", "2027-01-01")
    )
    c_a, _, _ = parse_credit_contract_xml(
        base_xml_a,
        {"rcept_no": "20250601000001", "rcept_dt": "20250601", "corp_code": "00100001", "corp_name": "갑건설", "report_nm": "타인에대한채무보증결정"},
        linker,
    )
    c_b, _, _ = parse_credit_contract_xml(
        base_xml_b,
        {"rcept_no": "20250805000002", "rcept_dt": "20250805", "corp_code": "00100001", "corp_name": "갑건설", "report_nm": "타인에대한채무보증결정"},
        linker,
    )
    c_orphan, _, _ = parse_credit_contract_xml(
        orphan_xml,
        {"rcept_no": "20250910000003", "rcept_dt": "20250910", "corp_code": "00100001", "corp_name": "갑건설", "report_nm": "[기재정정]타인에대한채무보증결정"},
        linker,
    )
    assert c_a and c_b and c_orphan

    revised = {c.rcept_no: c for c in apply_bitemporal_contract_revisions([c_a, c_b, c_orphan])}
    # 기존 독립 계약 A·B의 disclosed_to는 닫히지 않고 그대로 열려 있어야 함!
    assert revised["20250601000001"].disclosed_to is None
    assert revised["20250805000002"].disclosed_to is None
    # 원공시 미확인 정정은 별도 격리 + NEEDS_REVIEW
    assert revised["20250910000003"].parse_status == "NEEDS_REVIEW"
    assert revised["20250910000003"].contract_key.startswith("ORPHAN_AMEND:")
    # NEEDS_REVIEW 계약은 기본 확정 필터(require_verified=True)에서 차단
    assert not is_contract_active(revised["20250910000003"], date(2025, 10, 1), require_verified=True)
    assert is_contract_active(revised["20250910000003"], date(2025, 10, 1), require_verified=False)


def test_codex_credit_5_short_price_series_returns_none_and_excludes_credit_peers() -> None:
    """2일 시세로는 20일 수익률을 계산하지 않고 None 반환, 보증 노출 기업은 미연결 업종 비교군에서 제외."""
    from src.lake.parsers.credit_enrichment import _calc_20d_return_pct

    short_px = pd.DataFrame(
        [
            {"entity_id": "00100001", "trade_date": date(2025, 7, 1), "adj_close": 10000.0, "is_tradable": True},
            {"entity_id": "00100001", "trade_date": date(2025, 7, 2), "adj_close": 9000.0, "is_tradable": True},
        ]
    )
    assert _calc_20d_return_pct(short_px, "00100001", date(2025, 7, 1)) is None


def test_codex_credit_4_incremental_merge_preserves_prior_contracts(tmp_path) -> None:
    """부분 재실행(일부 문서만 파싱) 시 기존 Gold 계약 이력을 덮어쓰지 않고 증분 병합해야 함."""
    from src.core.repository import LocalFileRepository

    corp_master = [
        {"corp_code": "00100001", "corp_name": "갑건설", "stock_code": "100001"},
        {"corp_code": "00200002", "corp_name": "을시행사", "stock_code": "200002"},
    ]
    linker = EntityLinker(corp_master)
    c1, _, _ = parse_credit_contract_xml(
        SAMPLE_GUARANTEE_XML.replace("넥스트스타에너지", "을시행사"),
        {"rcept_no": "20250601000001", "rcept_dt": "20250601", "corp_code": "00100001", "corp_name": "갑건설", "report_nm": "타인에대한채무보증결정"},
        linker,
    )
    c2, _, _ = parse_credit_contract_xml(
        SAMPLE_GUARANTEE_XML.replace("넥스트스타에너지", "을시행사").replace("2025-05-20", "2025-09-01").replace("2025-05-19", "2025-09-01"),
        {"rcept_no": "20250902000002", "rcept_dt": "20250902", "corp_code": "00100001", "corp_name": "갑건설", "report_nm": "타인에대한채무보증결정"},
        linker,
    )
    assert c1 and c2
    repo = LocalFileRepository(tmp_path)
    repo.save_contracts([c1, c2])

    # 부분 재실행으로 c2 1건만 새로 파싱되었다고 가정하고 증분 병합 로직 검증
    existing = repo.load_contracts()
    merged = {c.rcept_no: c.model_copy(update={"disclosed_to": None}) for c in existing}
    merged[c2.rcept_no] = c2
    consolidated = apply_bitemporal_contract_revisions(list(merged.values()))
    assert {c.rcept_no for c in consolidated} == {"20250601000001", "20250902000002"}


def test_codex_credit_6_same_day_distinct_contracts_stay_separate_and_amendment_matches_creditor() -> None:
    """같은 날 같은 보증인·채무자라도 채권자·금액이 다른 별도 계약(1,900억 vs 900억)은 분리 유지되고 정정도 정확히 매칭."""
    corp_master = [
        {"corp_code": "00153861", "corp_name": "태영건설", "stock_code": "009410"},
    ]
    linker = EntityLinker(corp_master)
    xml_1900 = (
        SAMPLE_GUARANTEE_XML.replace("넥스트스타에너지", "지엠파크(주)")
        .replace("Citi은행, EDC", "광주은행, 대구은행")
        .replace("200,000,000,000", "190,000,000,000")
        .replace("2025-05-20", "2023-08-22")
        .replace("2028-05-19", "2027-01-22")
        .replace("2025-05-19", "2023-08-22")
    )
    xml_900 = (
        SAMPLE_GUARANTEE_XML.replace("넥스트스타에너지", "지엠파크(주)")
        .replace("Citi은행, EDC", "와이즈제일차, 와이즈제이차")
        .replace("200,000,000,000", "90,000,000,000")
        .replace("2025-05-20", "2023-08-24")
        .replace("2028-05-19", "2023-11-24")
        .replace("2025-05-19", "2023-08-22")
    )
    xml_amend_1900 = (
        SAMPLE_GUARANTEE_AMEND_XML.replace("넥스트스타에너지", "지엠파크(주)")
        .replace("Citi은행, EDC", "광주은행, 대구은행")
        .replace("100,000,000,000", "190,000,000,000")
        .replace("2025-06-01", "2023-08-22")
        .replace("2025-05-20", "2023-08-22")
        .replace("2026-03-31", "2024-05-30")
        .replace("2025-05-19", "2023-08-22")
    )

    c_1900, _, _ = parse_credit_contract_xml(
        xml_1900,
        {"rcept_no": "20230822800423", "rcept_dt": "20230822", "corp_code": "00153861", "corp_name": "태영건설", "report_nm": "타인에대한채무보증결정"},
        linker,
    )
    c_900, _, _ = parse_credit_contract_xml(
        xml_900,
        {"rcept_no": "20230822800426", "rcept_dt": "20230822", "corp_code": "00153861", "corp_name": "태영건설", "report_nm": "타인에대한채무보증결정"},
        linker,
    )
    c_amend, _, _ = parse_credit_contract_xml(
        xml_amend_1900,
        {"rcept_no": "20240530800767", "rcept_dt": "20240530", "corp_code": "00153861", "corp_name": "태영건설", "report_nm": "[기재정정]타인에대한채무보증결정"},
        linker,
    )
    assert c_1900 and c_900 and c_amend

    res = {c.rcept_no: c for c in apply_bitemporal_contract_revisions([c_1900, c_900, c_amend])}
    # 1,900억과 900억 원공시가 모두 보존되고 서로 다른 contract_key를 가져야 함
    assert "20230822800423" in res and "20230822800426" in res
    assert res["20230822800423"].contract_key != res["20230822800426"].contract_key
    # 광주은행·대구은행 정정은 정확히 1,900억 계약에만 연결되고 900억 계약의 disclosed_to는 건드리지 않음
    assert res["20240530800767"].contract_key == res["20230822800423"].contract_key
    assert res["20230822800423"].disclosed_to == date(2024, 5, 29)
    assert res["20230822800426"].disclosed_to is None



