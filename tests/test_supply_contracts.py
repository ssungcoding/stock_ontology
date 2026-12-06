from datetime import date

from fastapi.testclient import TestClient

from src.core.repository import LocalFileRepository
from src.lake.parsers.supply import SupplyParties, build_supply_contracts, parse_supply_filing
from src.web import app as dashboard


def _parties() -> SupplyParties:
    return SupplyParties([
        {"corp_code": "00000001", "corp_name": "새한부품", "stock_code": "100001"},
        {"corp_code": "00000002", "corp_name": "새한전자", "stock_code": "100002"},
        {"corp_code": "00000003", "corp_name": "새한홀딩스", "stock_code": "100003"},
        {"corp_code": "00000004", "corp_name": "농업회사법인", "stock_code": ""},
    ])


def _xml(
    buyer: str,
    amount: str = "200,000,000",
    *,
    extra: str = "",
    prefix: str = "",
) -> str:
    return f"""
    <TABLE>{prefix}
      <TR><TD>1. 판매ㆍ공급계약 구분</TD><TD>상품공급</TD></TR>
      <TR><TD>- 체결계약명</TD><TD>차량 제어 모듈 공급</TD></TR>
      <TR><TD>3. 계약상대</TD><TD>{buyer}</TD></TR>
      <TR><TD>2. 계약내역</TD><TD>계약금액(원)</TD><TD>{amount}</TD></TR>
      <TR><TD>5. 계약기간</TD><TD>시작일</TD><TD>2025-01-01</TD></TR>
      <TR><TD>종료일</TD><TD>2026-12-31</TD></TR>
      {extra}
    </TABLE>
    """


def _filing(xml: str, receipt: str, title: str = "단일판매ㆍ공급계약체결", filer: str = "00000001"):
    filing = parse_supply_filing(xml, {"rcept_no": receipt, "corp_code": filer, "report_nm": title}, _parties())
    assert filing is not None
    return filing


def test_supply_uses_named_counterparty_and_actual_subsidiary() -> None:
    filing = _filing(
        _xml("Example Systems Ltd.", prefix="<tr><td>자회사인</td><td>㈜새한부품</td><td>의 주요경영사항신고</td></tr>"),
        "20250102000001", "단일판매ㆍ공급계약체결(자회사의 주요경영사항)", "00000003",
    )
    assert filing.supplier.entity_id == "00000001"
    assert filing.buyer and filing.buyer.entity_name == "Example Systems Ltd."
    assert filing.match_stage == "DISCLOSED_NAME"

    for unnamed in ("-", "미주지역 고객사", "국내 A사(주)", "Confidential Customer Inc.", "비공개", "새한전지"):
        filing = _filing(_xml(unnamed), "20250102000002")
        assert filing.buyer is None
        assert build_supply_contracts([filing]) == []


def test_supply_amendment_and_termination_are_visible_on_publication() -> None:
    new = _filing(_xml("새한전자㈜"), "20250102000001")
    amended = _filing(
        _xml("(주)새한전자", "300,000,000",
             prefix="<tr><td>2. 정정관련 공시서류제출일</td><td>2025-01-02</td></tr>"),
        "20250302000001", "[기재정정]단일판매ㆍ공급계약체결",
    )
    ended = _filing(
        _xml("새한전자", extra="""
            <tr><td>해지일자</td><td>2025-06-01</td></tr>
            <tr><td>관련공시</td><td><a href="https://dart.fss.or.kr/?rcpNo=20250302000001">2025-03-02 단일판매ㆍ공급계약체결</a></td></tr>
        """), "20250602000001", "단일판매ㆍ공급계약해지",
    )
    versions = build_supply_contracts([ended, amended, new])
    assert len(versions) == 2
    assert versions[0].buyer.entity_id == "00000002"
    assert not any(c.active_on(date(2025, 1, 1)) for c in versions)
    assert [c.amount_krw for c in versions if c.active_on(date(2025, 3, 1))] == [200_000_000]
    assert [c.amount_krw for c in versions if c.active_on(date(2025, 6, 1))] == [300_000_000]
    assert not any(c.active_on(date(2025, 6, 2)) for c in versions)


def test_supply_graph_contains_directed_edge_and_original_evidence(tmp_path, monkeypatch) -> None:
    known = _filing(_xml("새한전자"), "20250102000001")
    masked = _filing(_xml("글로벌 고객사"), "20250103000001")
    repo = LocalFileRepository(tmp_path)
    repo.save_supply_contracts(build_supply_contracts([known, masked]))
    monkeypatch.setattr(dashboard.state, "_state_dir", lambda: tmp_path)
    monkeypatch.setattr(dashboard.state, "_seed_simulation_if_needed", lambda **kw: None)

    with TestClient(dashboard.app) as client:
        assert 'data-edge-filter="SUPPLY"' in client.get("/").text
        for focus in ("00000001", "00000002"):
            params = {"entity_id": focus, "as_of_date": "2025-01-04"}
            graph = client.get("/api/graph", params=params).json()
            edges = [edge for edge in graph["edges"] if edge["kind"] == "SUPPLY"]
            assert len(edges) == 1
            assert (edges[0]["source"], edges[0]["target"]) == ("00000001", "00000002")
            assert edges[0]["rcept_no"] == "20250102000001"
            assert edges[0]["item"] == "차량 제어 모듈 공급"
            params["as_of_date"] = "2025-01-01"
            assert client.get("/api/graph", params=params).json()["active_supply_contracts"] == 0
