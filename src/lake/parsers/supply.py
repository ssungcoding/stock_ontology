from __future__ import annotations

import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import date, timedelta
from html import unescape
from pathlib import Path
from typing import Literal
from urllib.parse import parse_qs, urlsplit

import httpx
import pandas as pd
from pydantic import BaseModel

from ontology.validator import EntityNode, SupplyContractNode
from src.core.config import Settings
from src.core.repository import LocalFileRepository
from src.ingestion.opendart import OpenDartClient
from src.lake.parsers.credit import _clean_text, _extract_table_rows, _parse_date_any, _parse_int_amount
from src.lake.entity_linking import EntityLinker, make_unlisted_id, normalize_corp_name

SupplyChange = Literal["NEW", "AMEND", "END"]
SUPPLY_TITLE = re.compile(r"단일판매[ㆍ·・/및]?공급계약(체결|해지|철회|취소)")
UNKNOWN_BUYER = re.compile(
    r"비공개|미공개|미기재|미정|공시유보|영업비밀|영업기밀|익명|기밀|"
    r"^(?:[a-zA-Z]|[○◯＊*가-힣])사$|[○◯＊*]|^(?:[xo]{2,}|[xo]{2,}사)$|"
    r"(?:^|\s|국내|해외)[a-z]\s*사\b|\b(?:confidential|undisclosed|unnamed|unknown)\b",
    re.I,
)
LEGAL_NAME = re.compile(
    r"주식회사|㈜|\(주\)|유한회사|유한공사|유한책임회사|"
    r"송전청|전력청|철도청|국방부|방위사업청|조달청|"
    r"\b(?:Inc|Corp|Co|Ltd|Limited|LLC|LLP|GmbH|B\.?V|S\.?A|S\.?L|Pte|PLC|SF|AG|ASA|N\.?V|AB|S\.?p\.?A|K\.?K|Authority|Ministry)\.?\)?$",
    re.I,
)
NAMED_AGENCIES = {"방위사업청", "대한민국방위사업청", "조달청", "국방과학연구소"}
NUMBERED_LABEL = re.compile(r"^(?:\d+\.\s*|[-–]\s*)")
ANCHOR = re.compile(r"""<a\b[^>]*\bhref=(["'])(.*?)\1[^>]*>(.*?)</a>""", re.I | re.S)


class SupplyFiling(BaseModel):
    rcept_no: str
    filed_entity_id: str
    supplier: EntityNode
    buyer: EntityNode | None
    buyer_name: str
    match_stage: Literal["EXACT", "NORMALIZED", "CROSS_ALIAS", "DISCLOSED_NAME"] | None
    change: SupplyChange
    disclosed_on: date
    item: str = ""
    amount_krw: int | None = None
    signed_on: date | None = None
    starts_on: date | None = None
    ends_on: date | None = None
    terminated_on: date | None = None
    original_on: date | None = None
    references: tuple[str, ...] = ()
    reference_days: tuple[date, ...] = ()


class SupplyParties:
    def __init__(self, corp_master: list[dict[str, str]]) -> None:
        self.linker = EntityLinker(corp_master)
        self.by_id: dict[str, EntityNode] = {}
        self.ids_by_name: dict[str, set[str]] = defaultdict(set)
        for row in corp_master:
            company = EntityNode(
                entity_id=row["corp_code"], entity_name=row["corp_name"],
                entity_type="Company", stock_code=row.get("stock_code") or None,
            )
            self.by_id[company.entity_id] = company
            name = self.normalize(company.entity_name)
            if name:
                self.ids_by_name[name].add(company.entity_id)

    def normalize(self, name: str) -> str:
        return normalize_corp_name(name, self.linker.strip_tokens)

    def identify(self, name: str, *, allow_disclosed_name: bool = False):
        norm = self.normalize(name)
        if not norm or UNKNOWN_BUYER.search(name) or UNKNOWN_BUYER.search(norm):
            return None, None

        aliased = self.linker.aliases.get(norm)
        direct = self.ids_by_name.get(norm)
        ids = direct or (self.ids_by_name.get(aliased) if aliased else None) or set()
        if len(ids) == 1:
            entity = self.by_id[next(iter(ids))]
            stage = "CROSS_ALIAS" if not direct else "EXACT" if name == entity.entity_name else "NORMALIZED"
            return entity, stage

        # A spelled-out registered name in the filing can be its own entity when DART lacks a code.
        if not ids and allow_disclosed_name and (LEGAL_NAME.search(name) or norm in NAMED_AGENCIES):
            if re.search(r"외\s*\d+\s*(?:개|사)|(?:^|\s)(?:등|외)$", name):
                return None, None
            return EntityNode(
                entity_id=make_unlisted_id(norm), entity_type="UnlistedEntity", entity_name=name,
            ), "DISCLOSED_NAME"
        return None, None


def classify_supply_title(report_nm: str) -> SupplyChange | None:
    match = SUPPLY_TITLE.search(re.sub(r"\s+", "", report_nm))
    if not match:
        return None
    if match[1] != "체결":
        return "END"
    return "AMEND" if re.search(r"\[[^]]*(?:정정|추가)[^]]*\]", report_nm) else "NEW"


def parse_supply_filing(xml: str, row: dict, parties: SupplyParties) -> SupplyFiling | None:
    receipt = str(row["rcept_no"])
    filed_id = str(row["corp_code"])
    title = str(row["report_nm"])
    change = classify_supply_title(title)
    if not change or not re.fullmatch(r"\d{14}", receipt):
        return None
    try:
        disclosed_on = date.fromisoformat(receipt[:8])
    except ValueError:
        return None

    tables = _extract_table_rows(xml)
    # 정정공시 상단 정정전/정정후 표가 아닌 하단 확정 본문의 '1. 판매·공급계약' 행을 우선 사용
    main_start = next((
        i for i in range(len(tables) - 1, -1, -1)
        if re.match(r"^1\.\s*판매\s*[ㆍ·・/]?\s*공급\s*계약", tables[i][0])
    ), None)
    if main_start is None:
        return None

    supplier = parties.by_id.get(filed_id)
    headers = [
        cells for cells in tables[:main_start]
        if ("자회사인" in " ".join(cells) and "주요경영사항" in " ".join(cells))
        or (len(cells) >= 2 and cells[0].strip() in {"자회사인", "자회사명", "종속회사명"})
    ]
    if headers or "자회사의" in title.replace(" ", ""):
        if not headers:
            return None
        header = headers[-1]
        if len(header) >= 2 and header[0].strip() in {"자회사인", "자회사명", "종속회사명"}:
            sub_name = header[1].strip()
        else:
            subsidiary = re.search(r"자회사인\s*(.+?)\s*의\s*주요경영사항", " ".join(header))
            sub_name = subsidiary[1].strip() if subsidiary else ""
        if not sub_name:
            return None
        supplier, _ = parties.identify(sub_name, allow_disclosed_name=True)
    if supplier is None:
        return None

    fields: dict[str, str] = {}
    for cells in tables[main_start:]:
        if len(cells) < 2:
            continue
        for label in cells[:-1]:
            key = re.sub(r"\s+", "", NUMBERED_LABEL.sub("", label))
            fields.setdefault(key, cells[-1])

    def read(*labels: str) -> str:
        return next((fields[label] for label in labels if label in fields), "")

    buyer_name = read("계약상대", "계약상대방")
    buyer, stage = parties.identify(buyer_name, allow_disclosed_name=True)
    if buyer and buyer.entity_id == supplier.entity_id:
        buyer, stage = None, None

    original_on = next((
        _parse_date_any(cells[-1]) for cells in tables[:main_start]
        if len(cells) > 1 and "정정관련공시서류제출일" in re.sub(r"\s+", "", cells[0])
    ), None)
    references: list[str] = []
    reference_days: list[date] = []
    for _, href, caption in ANCHOR.findall(xml):
        text = _clean_text(caption)
        if not classify_supply_title(text):
            continue
        try:
            params = {key.lower(): values for key, values in parse_qs(urlsplit(unescape(href)).query).items()}
        except ValueError:
            continue
        refs = params.get("rcpno") or params.get("acptno") or []
        references.extend(ref for ref in refs if re.fullmatch(r"\d{14}", ref))
        day = _parse_date_any(text)
        if day:
            reference_days.append(day)

    return SupplyFiling(
        rcept_no=receipt, filed_entity_id=filed_id, supplier=supplier, buyer=buyer, buyer_name=buyer_name,
        match_stage=stage, change=change, disclosed_on=disclosed_on,
        item=read("체결계약명", "해지계약명", "판매ㆍ공급계약내용", "판매·공급계약내용", "판매공급계약내용"),
        amount_krw=_parse_int_amount(read("계약금액총액(원)", "계약금액(원)", "확정계약금액(원)", "확정계약금액")),
        signed_on=_parse_date_any(read("계약(수주)일자", "계약체결일", "계약일자")),
        starts_on=_parse_date_any(read("시작일", "계약기간시작일")),
        ends_on=_parse_date_any(read("종료일", "계약기간종료일")),
        terminated_on=_parse_date_any(read("해지일자", "해지일", "철회일자")),
        original_on=original_on, references=tuple(dict.fromkeys(references)),
        reference_days=tuple(dict.fromkeys(reference_days)),
    )


def _fingerprint(filing: SupplyFiling) -> tuple:
    return (
        filing.buyer.entity_id if filing.buyer else filing.buyer_name,
        re.sub(r"\s+", "", filing.item), filing.signed_on, filing.starts_on, filing.ends_on, filing.amount_krw,
    )


def _matches_change(filing: SupplyFiling, candidates: dict[str, list[SupplyFiling]]) -> set[str]:
    explicit = {
        key for key, history in candidates.items()
        if any(previous.rcept_no in filing.references for previous in history)
    }
    if explicit:
        return explicit

    days = (filing.original_on,) if filing.original_on else filing.reference_days
    by_disclosure = {
        key for key, history in candidates.items()
        if any(previous.disclosed_on in days for previous in history)
    }
    if not by_disclosure:
        if filing.change == "END" and filing.reference_days:
            by_disclosure = {
                key for key, history in candidates.items()
                if any(previous.disclosed_on in filing.reference_days for previous in history)
            }
        if not by_disclosure:
            by_disclosure = {
                key for key, history in candidates.items()
                if any(
                    filing.item and previous.item == filing.item and (
                        (filing.signed_on and previous.signed_on == filing.signed_on)
                        or (filing.starts_on and previous.starts_on == filing.starts_on)
                        or (filing.original_on and previous.original_on == filing.original_on)
                    )
                    for previous in history
                )
            }
    if len(by_disclosure) <= 1:
        return by_disclosure
    exact = {
        key for key in by_disclosure
        if any(
            (filing.signed_on and previous.signed_on == filing.signed_on)
            or (filing.item and previous.item == filing.item)
            for previous in candidates[key]
        )
    }
    if exact:
        by_disclosure = exact
    if len(by_disclosure) > 1 and filing.buyer:
        same_buyer = {
            key for key in by_disclosure
            if any(previous.buyer == filing.buyer for previous in candidates[key])
        }
        if same_buyer:
            by_disclosure = same_buyer
    return by_disclosure


def build_supply_contracts(filings: list[SupplyFiling]) -> list[SupplyContractNode]:
    histories: dict[str, dict[str, list[SupplyFiling]]] = defaultdict(dict)
    versions: dict[str, list[SupplyContractNode]] = defaultdict(list)
    for filing in sorted(filings, key=lambda f: (f.disclosed_on, f.filed_entity_id != f.supplier.entity_id, f.rcept_no)):
        supplier_history = histories[filing.supplier.entity_id]
        possible = set()
        if filing.change == "NEW":
            possible = {
                key for key, history in supplier_history.items()
                if any(
                    original.change == "NEW"
                    and original.disclosed_on == filing.disclosed_on
                    and original.filed_entity_id != filing.filed_entity_id
                    and original.item and _fingerprint(original) == _fingerprint(filing)
                    for original in history
                )
            }
            if len(possible) == 1:
                supplier_history[next(iter(possible))].append(filing)
                continue
        else:
            possible = _matches_change(filing, supplier_history)
            if len(possible) > 1 or (not possible and filing.change == "END"):
                continue

        key = next(iter(possible)) if len(possible) == 1 else filing.rcept_no
        supplier_history.setdefault(key, []).append(filing)
        history = versions[key]
        prior = history[-1] if history and history[-1].disclosed_to is None else None
        if prior:
            if prior.disclosed_from == filing.disclosed_on:
                history.pop()
            else:
                history[-1] = prior.model_copy(update={"disclosed_to": filing.disclosed_on - timedelta(days=1)})

        if filing.change == "END":
            end = filing.terminated_on or filing.disclosed_on
            if prior and end > filing.disclosed_on and end > prior.valid_from:
                history.append(prior.model_copy(update={
                    "rcept_no": filing.rcept_no,
                    "disclosed_from": filing.disclosed_on,
                    "valid_to": min(end - timedelta(days=1), prior.valid_to or date.max),
                }))
            continue
        if filing.buyer is None or filing.match_stage is None:
            continue

        start = filing.starts_on or (prior.valid_from if prior else None) or filing.signed_on or filing.disclosed_on
        if filing.ends_on and filing.ends_on < start:
            continue
        history.append(SupplyContractNode(
            contract_key=key, rcept_no=filing.rcept_no, supplier=filing.supplier, buyer=filing.buyer,
            item=filing.item, amount_krw=filing.amount_krw, match_stage=filing.match_stage,
            valid_from=start, valid_to=filing.ends_on, disclosed_from=filing.disclosed_on,
        ))
    return [version for history in versions.values() for version in history]


def build_supply_orders(filings: list[SupplyFiling]) -> list[dict[str, object]]:
    """Build bi-temporal order ledger keeping BOTH named buyers and regional/undisclosed orders (no fake nodes)."""
    histories: dict[str, dict[str, list[SupplyFiling]]] = defaultdict(dict)
    versions: dict[str, list[dict[str, object]]] = defaultdict(list)
    for filing in sorted(filings, key=lambda f: (f.disclosed_on, f.filed_entity_id != f.supplier.entity_id, f.rcept_no)):
        supplier_history = histories[filing.supplier.entity_id]
        if filing.change == "NEW":
            possible = {
                key for key, history in supplier_history.items()
                if any(
                    original.change == "NEW"
                    and original.disclosed_on == filing.disclosed_on
                    and original.filed_entity_id != filing.filed_entity_id
                    and original.item and _fingerprint(original) == _fingerprint(filing)
                    for original in history
                )
            }
            if len(possible) == 1:
                supplier_history[next(iter(possible))].append(filing)
                continue
        else:
            possible = _matches_change(filing, supplier_history)
            if len(possible) > 1 or (not possible and filing.change == "END"):
                continue

        key = next(iter(possible)) if len(possible) == 1 else filing.rcept_no
        supplier_history.setdefault(key, []).append(filing)
        history = versions[key]
        prior = history[-1] if history and history[-1]["disclosed_to"] is None else None
        if prior:
            if prior["disclosed_from"] == filing.disclosed_on.isoformat():
                history.pop()
            else:
                history[-1] = {**prior, "disclosed_to": (filing.disclosed_on - timedelta(days=1)).isoformat()}

        if filing.change == "END":
            if prior:
                end = filing.terminated_on or filing.disclosed_on
                prior_vf = date.fromisoformat(str(prior["valid_from"]))
                prior_vt = date.fromisoformat(str(prior["valid_to"])) if prior["valid_to"] else date.max
                history.append({
                    **prior,
                    "rcept_no": filing.rcept_no,
                    "disclosed_from": filing.disclosed_on.isoformat(),
                    "disclosed_to": None,
                    "valid_to": max(prior_vf, min(end - timedelta(days=1), prior_vt)).isoformat(),
                    "change": filing.change,
                    "change_amount_krw": -int(prior["amount_krw"]) if prior["amount_krw"] is not None else None,
                })
            continue
        if filing.amount_krw is None and not filing.item:
            continue

        prior_vf_dt = date.fromisoformat(str(prior["valid_from"])) if prior else None
        start = filing.starts_on or prior_vf_dt or filing.signed_on or filing.disclosed_on
        if filing.ends_on and filing.ends_on < start:
            continue
        history.append({
            "contract_key": key,
            "rcept_no": filing.rcept_no,
            "supplier_entity_id": filing.supplier.entity_id,
            "supplier_name": filing.supplier.entity_name,
            "buyer_entity_id": filing.buyer.entity_id if filing.buyer else None,
            "buyer_name": filing.buyer.entity_name if filing.buyer else (filing.buyer_name or "미공개 거래처"),
            "is_buyer_disclosed": filing.buyer is not None,
            "item": filing.item,
            "amount_krw": filing.amount_krw,
            "change": filing.change,
            "change_amount_krw": (
                filing.amount_krw - int(prior["amount_krw"])
                if filing.change == "AMEND" and filing.amount_krw is not None and prior and prior["amount_krw"] is not None
                else None
            ),
            "valid_from": start.isoformat(),
            "valid_to": filing.ends_on.isoformat() if filing.ends_on else None,
            "disclosed_from": filing.disclosed_on.isoformat(),
            "disclosed_to": None,
        })
    return [version for history in versions.values() for version in history]


def fetch_contract_documents(
    settings: Settings, receipts: list[str], cache: Path, *, cached_only: bool,
) -> dict[str, str]:
    client = None if cached_only else OpenDartClient(settings.opendart_api_key)

    def load(receipt: str) -> str:
        path = cache / f"{receipt}.xml"
        try:
            if path.exists():
                cached_text = path.read_text(encoding="utf-8", errors="replace")
                if cached_text and ("\ufffd" not in cached_text or cached_only):
                    return cached_text
            return client.fetch_document_xml(receipt, cache) if client else ""
        except (httpx.HTTPError, OSError, ValueError, RuntimeError):
            return ""

    with ThreadPoolExecutor(max_workers=6) as pool:
        return {receipt: xml for receipt, xml in zip(receipts, pool.map(load, receipts), strict=True) if xml}


def run_supply_enrichment(settings: Settings, *, cached_only: bool = False) -> dict[str, int]:
    bronze = settings.data_dir / "bronze" / "opendart"
    filings_df = pd.read_parquet(bronze / "disclosures.parquet")
    if "corp_name" in filings_df.columns:
        filings_df = filings_df[filings_df["corp_name"].notna()]
    candidates = {
        str(row["rcept_no"]): row for row in filings_df.to_dict("records")
        if re.fullmatch(r"\d{14}", str(row["rcept_no"])) and classify_supply_title(str(row["report_nm"]))
    }
    parties = SupplyParties(pd.read_parquet(bronze / "corp_master.parquet").to_dict("records"))
    documents = fetch_contract_documents(settings, list(candidates), bronze / "documents", cached_only=cached_only)
    silver = settings.data_dir / "silver" / "supply_filings.json"
    existing = json.loads(silver.read_text(encoding="utf-8")) if silver.exists() else []
    parsed = {
        item["rcept_no"]: SupplyFiling.model_validate(item)
        for item in existing
        if item["rcept_no"] in candidates
    }
    for receipt, xml in documents.items():
        filing = parse_supply_filing(xml, candidates[receipt], parties)
        if filing:
            parsed[receipt] = filing

    if not parsed and candidates:
        raise RuntimeError("파싱 가능한 공급계약 원문이 없습니다.")
    contracts = build_supply_contracts(list(parsed.values()))
    orders = build_supply_orders(list(parsed.values()))
    silver.parent.mkdir(parents=True, exist_ok=True)
    LocalFileRepository(silver.parent)._write_json(silver.name, [
        row.model_dump(mode="json") for row in parsed.values()
    ])
    state_repo = LocalFileRepository(settings.data_dir / "state")
    state_repo.save_supply_contracts(contracts)
    state_repo.save_supply_orders(orders)
    return {
        "candidate_documents": len(candidates), "available_documents": len(documents), "parsed_filings": len(parsed),
        "identified_filings": sum(filing.buyer is not None for filing in parsed.values()),
        "contract_versions": len(contracts), "contracts": len({c.contract_key for c in contracts}),
        "order_versions": len(orders), "orders": len({str(o["contract_key"]) for o in orders}),
    }
