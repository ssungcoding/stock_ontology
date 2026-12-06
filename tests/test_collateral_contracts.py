from datetime import date

from fastapi.testclient import TestClient

from src.core.repository import LocalFileRepository
from src.graph.neo4j_sync import is_contract_active
from src.lake.parsers.collateral import build_collateral_contracts, parse_collateral_filing
from src.lake.parsers.supply import SupplyParties
from src.web import app as dashboard


def _parties() -> SupplyParties:
    return SupplyParties([
        {"corp_code": "00000001", "corp_name": "새한건설", "stock_code": "100001"},
        {"corp_code": "00000002", "corp_name": "새한개발", "stock_code": ""},
        {"corp_code": "00000003", "corp_name": "새한홀딩스", "stock_code": "100003"},
        {"corp_code": "00000004", "corp_name": "새한은행", "stock_code": ""},
    ])


def _parse(xml, receipt="20250102000001", title="타인에 대한 담보제공 결정", filer="00000001"):
    return parse_collateral_filing(
        xml, {"report_nm": title, "rcept_no": receipt, "corp_code": filer}, _parties(),
    )


def _krx(debtor="새한개발㈜", end="2026-12-31", *, preamble="", amount="60,000,000"):
    return f"""<TABLE>{preamble}
      <TR><TD>1. 채무자</TD><TD>{debtor}</TD></TR>
      <TR><TD>2. 채권자</TD><TD>새한은행</TD></TR>
      <TR><TD>3. 채무(차입)금액(원)</TD><TD>50,000,000</TD></TR>
      <TR><TD>4. 담보제공 내역</TD><TD>담보설정금액(원)</TD><TD>{amount}</TD></TR>
      <TR><TD>담보제공재산</TD><TD>보유 주식</TD></TR>
      <TR><TD>담보제공기간</TD><TD>시작일</TD><TD>2025-01-05</TD></TR>
      <TR><TD>종료일</TD><TD>{end}</TD></TR>
      <TR><TD>담보제공 총 잔액(원)</TD><TD>800,000,000</TD></TR>
    </TABLE>"""


def test_krx_uses_actual_provider_and_pledged_amount() -> None:
    contract = _parse(
        _krx(preamble="<tr><td>자회사인</td><td>㈜새한건설</td><td>의 주요경영사항신고</td></tr>"),
        title="타인에대한담보제공결정(자회사의 주요경영사항)", filer="00000003",
    )
    assert contract
    assert contract.provider.entity_id == "00000001"
    assert contract.debtor.entity_id == "00000002"
    assert contract.amount_krw == 60_000_000
    assert contract.asset == "보유 주식"
    assert _parse(_krx("미공개")) is None
    assert _parse(_krx("새한개발 외 2곳")) is None
    assert _parse(_krx("새한건설")) is None


def test_related_party_requires_debtor_evidence_and_preserves_amount_units() -> None:
    xml = """<TABLE>
      <TR><TD>회사명</TD><TD>㈜새한건설</TD></TR>
      <TR><TD>(단위 : 백만 원)</TD></TR>
      <TR><TD>1. 거래상대방</TD><TD>새한개발(주)</TD><TD>회사와의 관계</TD><TD>계열회사</TD></TR>
      <TR><TD>나. 채권자</TD><TD>새한은행</TD></TR>
      <TR><TD>라. 담보기간</TD><TD>2025.01.05. ~ 2026.12.31.</TD></TR>
      <TR><TD>마. 담보한도</TD><TD>7.5</TD></TR>
      <TR><TD>바. 담보금액</TD><TD>6.25</TD></TR>
      <TR><TD>아. 거래의 조건</TD><TD>새한개발(주)의 은행으로부터의 차입에 대한 담보입니다.</TD></TR>
    </TABLE>"""
    title = "특수관계인에 대한 담보제공"
    contract = _parse(xml, title=title)
    assert contract
    assert contract.amount_krw == 6_250_000
    assert contract.collateral_limit_krw == 7_500_000
    assert contract.valid_to == date(2026, 12, 31)
    ambiguous = xml.replace("새한개발(주)의 은행으로부터의 차입에 대한", "거래상대방의 당사에 대한 대여에 따른")
    assert _parse(ambiguous, title=title) is None


def test_collateral_revision_and_web_filter_use_as_of_date(tmp_path, monkeypatch) -> None:
    first = _parse(_krx())
    corrected = _parse(
        _krx(
            end="2025-06-01", amount="25,000,000",
            preamble="<tr><td>2. 정정관련 공시서류제출일</td><td>2025-01-02</td></tr>",
        ),
        receipt="20250302000001", title="[기재정정]타인에대한담보제공결정",
    )
    assert first and corrected
    contracts = build_collateral_contracts([corrected, first])
    assert contracts[0].disclosed_to == date(2025, 3, 1)
    assert not any(is_contract_active(c, date(2025, 6, 2)) for c in contracts)

    repo = LocalFileRepository(tmp_path)
    repo.save_collateral_contracts(contracts)
    monkeypatch.setattr(dashboard.state, "_state_dir", lambda: tmp_path)
    monkeypatch.setattr(dashboard.state, "_seed_simulation_if_needed", lambda **kwargs: None)
    with TestClient(dashboard.app) as client:
        assert 'data-edge-filter="COLLATERAL"' in client.get("/").text
        for entity in ("00000001", "00000002"):
            res = client.get("/api/graph", params={"entity_id": entity, "as_of_date": "2025-04-02"})
            assert res.status_code == 200
            data = res.json()
            edge, = [edge for edge in data["edges"] if edge["kind"] == "COLLATERAL"]
            assert (edge["source"], edge["target"]) == ("00000001", "00000002")
            assert edge["rcept_no"] == "20250302000001"
            assert (edge["amount_krw"], edge["valid_from"], edge["valid_to"]) == (
                25_000_000, "2025-01-05", "2025-06-01",
            )
