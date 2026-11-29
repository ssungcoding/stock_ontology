from __future__ import annotations

import json
import re
from datetime import date
from decimal import Decimal
from typing import Any

import pandas as pd

from ontology.validator import CollateralContractNode
from src.config import Settings
from src.db_repo import LocalFileRepository
from src.lake.contract_parser import _extract_table_rows, _parse_date_any, apply_bitemporal_contract_revisions
from src.lake.supply_contracts import SupplyParties, fetch_contract_documents


def _compact(text: str) -> str:
    return re.sub(r"\s+", "", text)


def _label(text: str) -> str:
    return _compact(re.sub(r"^(?:\d+\.|[가-힣]\.|-)\s*", "", text))


def _collateral_form(title: str) -> str | None:
    title = _compact(title)
    if "타인에대한담보제공결정" in title:
        return "KRX"
    if "특수관계인에대한담보제공" in title:
        return "FTC"
    return None


def _amount(text: str, multiplier: int) -> int | None:
    match = re.fullmatch(r"(\d[\d,]*(?:\.\d+)?)\s*(원)?", text.strip())
    return int(Decimal(match[1].replace(",", "")) * (1 if match[2] else multiplier)) if match else None


def _confirmed_related_debtor(name: str, explanation: str, parties: SupplyParties) -> bool:
    if not name:
        return False
    normalized = parties.normalize(name)
    narration = parties.normalize(explanation)
    subject = re.escape(normalized)
    # The FTC counterparty box can name a lender. Require language assigning the borrowing to that party.
    return bool(normalized and re.search(
        rf"{subject}(?:이하[\"'‘’]?차주|(?:의|이|가|은|는)(?:(?!당사의차입|당사가차입|당사에대한대여).){{0,60}}?(?:차입|대출|조달|부담하는채무))",
        narration,
    ))


def parse_collateral_filing(
    xml: str, row: dict[str, Any], parties: SupplyParties,
) -> CollateralContractNode | None:
    title, receipt, filer = (str(row.get(key) or "") for key in ("report_nm", "rcept_no", "corp_code"))
    form = _collateral_form(title)
    if not form or not re.fullmatch(r"\d{14}", receipt):
        return None
    try:
        disclosed_on = date.fromisoformat(receipt[:8])
    except ValueError:
        return None

    rows = _extract_table_rows(xml)
    main_label = "채무자" if form == "KRX" else "거래상대방"
    start_index = next((i for i, cells in enumerate(rows)
                        if len(cells) > 1 and re.match(r"^1\.\s*", cells[0]) and _label(cells[0]) == main_label), None)
    if start_index is None:
        return None

    provider = parties.by_id.get(filer)
    header_rows = rows[:start_index]
    subsidiary_headers = [cells for cells in header_rows
                          if "자회사인" in " ".join(cells) and "주요경영사항" in " ".join(cells)]
    if subsidiary_headers or "자회사의" in _compact(title):
        if not subsidiary_headers:
            return None
        named = re.search(r"자회사인\s*(.+?)\s*의\s*주요경영사항", " ".join(subsidiary_headers[-1]))
        if not named:
            return None
        provider, _ = parties.identify(named[1], allow_disclosed_name=True)
    elif form == "FTC":
        declaration = next((cells[cells.index("회사명") + 1] for cells in header_rows
                            if "회사명" in cells[:-1]), "")
        if not declaration:
            return None
        if not provider or parties.normalize(declaration) != parties.normalize(provider.entity_name):
            provider, _ = parties.identify(declaration, allow_disclosed_name=True)
    if provider is None:
        return None

    fields: dict[str, str] = {}
    for cells in rows[start_index:]:
        if _label(cells[0]) in {"관련공시", "※관련공시", "관련공시일", "※관련공시일", "구분"}:
            break
        for label, value in zip(cells, cells[1:]):
            fields.setdefault(_label(label), value)
        if len(cells) == 1 and _label(cells[0]).startswith("기타투자판단"):
            break

    debtor_name = rows[start_index][1].strip()
    creditor = fields.get("채권자", "").strip(" -")
    if re.search(r"외\s*(?:\d+|[한두세네여러])|등\s*$|,|[;/]", debtor_name):
        return None
    debtor, stage = parties.identify(debtor_name, allow_disclosed_name=True)
    if debtor is None or stage is None or debtor.entity_id == provider.entity_id:
        return None
    if form == "FTC" and (
        parties.normalize(debtor_name) == parties.normalize(creditor)
        or not _confirmed_related_debtor(
            debtor_name, f"{fields.get('거래의조건', '')}\n{fields.get('기타', '')}", parties,
        )
    ):
        return None

    original = next((
        _parse_date_any(cells[-1]) for cells in header_rows
        if len(cells) > 1 and _label(cells[0]) == "정정관련공시서류제출일"
    ), None)
    if form == "KRX":
        label = "담보설정금액"
        amount = _amount(fields.get("담보설정금액(원)", ""), 1)
        limit = None
        start = _parse_date_any(fields.get("시작일", ""))
        end = _parse_date_any(fields.get("종료일", ""))
        period = ""
    else:
        label = "담보금액"
        # FTC forms report their numeric columns in the header's stated unit.
        unit = next((
            m[1] for cells in header_rows
            if (m := re.search(r"단위[:：](백만원|천원|억원|원)", _compact(" ".join(cells))))
        ), None)
        multiplier = {"원": 1, "천원": 1_000, "백만원": 1_000_000, "억원": 100_000_000}.get(unit)
        amount = _amount(fields.get("담보금액", ""), multiplier) if multiplier else None
        limit = _amount(fields.get("담보한도", ""), multiplier) if multiplier else None
        period = fields.get("담보기간", "").strip(" -")
        period_start, separator, period_end = re.sub(r"[～∼]", "~", period).partition("~")
        start = _parse_date_any(period_start) if separator else None
        start = start or _parse_date_any(fields.get("담보제공일자", ""))
        end = _parse_date_any(period_end) if separator else None

    if start and end and start > end:
        return None
    asset = fields.get("담보제공재산" if form == "KRX" else "담보물", "")
    return CollateralContractNode(
        contract_type="COLLATERAL", contract_id=f"COLLATERAL:{receipt}", contract_key=f"COLLATERAL:{receipt}",
        provider_entity_id=provider.entity_id, provider_raw_name=provider.entity_name, provider=provider,
        counterparty_entity_id=debtor.entity_id, counterparty_raw_name=debtor_name, debtor=debtor,
        creditor_name=creditor or None, amount_krw=amount, amount_label=label,
        collateral_limit_krw=limit, asset=asset, starts_on=start, period_text=period,
        valid_from=start or min(disclosed_on, end or disclosed_on), valid_to=end,
        disclosed_from=disclosed_on, rcept_no=receipt,
        filing_corp_id=filer, is_amendment=bool(re.search(r"\[[^]]*정정[^]]*\]", title)),
        amended_orig_date=original, match_stage=stage,
    )


def build_collateral_contracts(filings: list[CollateralContractNode]) -> list[CollateralContractNode]:
    preferred: dict[tuple, CollateralContractNode] = {}
    distinct = []
    for filing in sorted(filings, key=lambda f: (
        f.disclosed_from, f.amount_label != "담보설정금액", f.filing_corp_id != f.provider_entity_id, f.rcept_no,
    )):
        # Match only when same-day evidence gives the same parties, asset, lender, period, and amount.
        amount = filing.amount_krw if filing.collateral_limit_krw is None else filing.collateral_limit_krw
        key = (filing.provider_entity_id, filing.counterparty_entity_id, filing.disclosed_from,
               filing.starts_on, filing.valid_to, _compact(filing.asset), _compact(filing.creditor_name or ""), amount)
        prior = preferred.get(key)
        if prior and filing.asset and filing.creditor_name and amount is not None and (
            filing.filing_corp_id != prior.filing_corp_id or filing.amount_label != prior.amount_label
        ):
            continue
        preferred.setdefault(key, filing)
        distinct.append(filing)
    consolidated = apply_bitemporal_contract_revisions(distinct)
    return [contract for contract in consolidated if contract.parse_status == "OK"]


def run_collateral_enrichment(settings: Settings, *, cached_only: bool = False) -> dict[str, int]:
    bronze = settings.data_dir / "bronze" / "opendart"
    candidates = {
        row["rcept_no"]: row for row in pd.read_parquet(bronze / "disclosures.parquet").to_dict("records")
        if re.fullmatch(r"\d{14}", str(row["rcept_no"])) and _collateral_form(str(row["report_nm"]))
    }
    parties = SupplyParties(pd.read_parquet(bronze / "corp_master.parquet").to_dict("records"))
    documents = fetch_contract_documents(settings, list(candidates), bronze / "documents", cached_only=cached_only)
    silver = LocalFileRepository(settings.data_dir / "silver")
    raw_path = silver.state_dir / "collateral_filings.json"
    existing = json.loads(raw_path.read_text(encoding="utf-8")) if raw_path.exists() else []
    filings = {record["rcept_no"]: CollateralContractNode.model_validate(record) for record in existing}
    for receipt, xml in documents.items():
        if parsed := parse_collateral_filing(xml, candidates[receipt], parties):
            filings[receipt] = parsed
        else:
            filings.pop(receipt, None)
    if not documents and not filings:
        raise RuntimeError("담보제공 공시 원문을 확보하지 못했습니다.")

    contracts = build_collateral_contracts(list(filings.values()))
    silver._write_json(raw_path.name, [contract.model_dump(mode="json") for contract in filings.values()])
    LocalFileRepository(settings.data_dir / "state").save_collateral_contracts(contracts)
    return {
        "candidate_documents": len(candidates),
        "available_documents": len(documents),
        "identified_filings": len(filings),
        "contract_versions": len(contracts),
        "contracts": len({contract.contract_key for contract in contracts}),
    }
