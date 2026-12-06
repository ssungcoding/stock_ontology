from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.core.config import Settings
from src.core.repository import LocalFileRepository
from src.ingestion.opendart import OpenDartClient

_TARGET_EVENT_CODES = {"DILUTIVE_CB_BW", "PAID_IN_CAPITAL"}
_PURPOSE_LABELS = (
    ("시설자금", "시설자금"),
    ("영업양수자금", "영업양수자금"),
    ("운영자금", "운영자금"),
    ("채무상환자금", "채무상환자금"),
    ("타법인\\s*증권\\s*취득자금", "타법인증권취득자금"),
    ("기타자금", "기타자금"),
)
_METHOD_RE = re.compile(r"(제3자배정|주주배정후\s*실권주\s*일반공모|주주배정|일반공모|사모|공모)")


def _to_int(text: str | None) -> int | None:
    if not text:
        return None
    digits = re.sub(r"[^\d]", "", text)
    return int(digits) if digits else None


def _to_float(text: str | None) -> float | None:
    if not text:
        return None
    m = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(m.group(0)) if m else None


def parse_financing_xml(xml_text: str, rcept_no: str, event_code: str) -> dict[str, Any] | None:
    """OpenDART 전환사채·신주인수권부사채·교환사채·유상증자 원문 XML에서 발행금액·희석비율·자금용도 추출."""
    if not xml_text:
        return None
    plain = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", xml_text))

    purposes: dict[str, float] = {}
    purpose_sum = 0
    for pat, label in _PURPOSE_LABELS:
        m = re.search(rf"{pat}\s*\(원\)\s*([0-9,]+)", plain)
        amt = _to_int(m.group(1)) if m else None
        if amt and amt > 0:
            purposes[label] = round(amt / 100_000_000, 1)
            purpose_sum += amt

    issue_amount_krw: int | None = None
    m_face = re.search(r"권면\s*(?:\([^)]*\))?\s*총액\s*\(원\)\s*([0-9,]+)", plain)
    if m_face:
        issue_amount_krw = _to_int(m_face.group(1))
    if not issue_amount_krw and purpose_sum > 0:
        issue_amount_krw = purpose_sum

    dilution_pct: float | None = None
    m_dil = re.search(r"주식총수\s*대비\s*비율\s*\(%\)\s*([0-9]+(?:\.[0-9]+)?)", plain)
    if m_dil:
        dilution_pct = _to_float(m_dil.group(1))
    else:
        m_new = re.search(r"신주의\s*종류와\s*수\s*보통주식\s*\(주\)\s*([0-9,]+)", plain)
        m_pre = re.search(r"증자전\s*발행주식총수\s*\(주\)\s*보통주식\s*\(주\)\s*([0-9,]+)", plain)
        n_new = _to_int(m_new.group(1)) if m_new else None
        n_pre = _to_int(m_pre.group(1)) if m_pre else None
        if n_new and n_pre and n_pre > 0:
            dilution_pct = round(n_new / n_pre * 100.0, 2)

    issue_method: str | None = None
    m_meth = re.search(r"(?:사채발행방법|증자방식)\s*([^※]{2,40})", plain)
    if m_meth:
        mm = _METHOD_RE.search(m_meth.group(1))
        issue_method = re.sub(r"\s+", "", mm.group(1)) if mm else m_meth.group(1).strip()[:20]

    discount_pct: float | None = None
    m_disc = re.search(r"할인율\s*또는\s*할증율\s*\(%\)\s*(-?[0-9]+(?:\.[0-9]+)?)", plain)
    if m_disc:
        discount_pct = _to_float(m_disc.group(1))

    maturity_rate_pct: float | None = None
    m_ytm = re.search(r"만기이자율\s*\(%\)\s*([0-9]+(?:\.[0-9]+)?)", plain)
    if m_ytm:
        maturity_rate_pct = _to_float(m_ytm.group(1))

    if issue_amount_krw is None and dilution_pct is None and not purposes:
        return None
    out: dict[str, Any] = {
        "rcept_no": rcept_no,
        "event_code": event_code,
        "issue_amount_krw": issue_amount_krw,
        "issue_amount_eok": round(issue_amount_krw / 100_000_000, 1) if issue_amount_krw else None,
        "dilution_pct": dilution_pct,
        "issue_method": issue_method,
        "purposes_eok": purposes,
    }
    if discount_pct is not None:
        out["discount_pct"] = discount_pct
    if maturity_rate_pct is not None:
        out["maturity_rate_pct"] = maturity_rate_pct
    return out


def enrich_financing_terms(
    settings: Settings,
    *,
    min_date: str = "2024-01-01",
    cached_only: bool = False,
) -> dict[str, dict[str, Any]]:
    """gold_events의 CB/BW·유상증자 원문 XML을 파싱해 data/state/gold_financing_terms.json에 저장."""
    repo = LocalFileRepository(settings.data_dir / "state")
    existing: dict[str, dict[str, Any]] = repo._read_json("gold_financing_terms.json", {})
    _, _, _, _, events, _, _ = repo.load_gold()
    cache_dir = settings.data_dir / "bronze" / "opendart" / "documents"
    dart = None if (cached_only or not settings.opendart_api_key) else OpenDartClient(settings.opendart_api_key)

    parsed_new = 0
    for ev in events:
        if ev.event_code not in _TARGET_EVENT_CODES:
            continue
        if ev.disclosed_date.isoformat() < min_date:
            continue
        compact_nm = (ev.report_nm or "").replace(" ", "")
        if "자회사의주요경영사항" in compact_nm or "종속회사의주요경영사항" in compact_nm:
            continue
        if ev.rcept_no in existing:
            continue
        xml_path = cache_dir / f"{ev.rcept_no}.xml"
        if xml_path.exists():
            xml_text = xml_path.read_text(encoding="utf-8", errors="replace")
        elif dart is not None:
            xml_text = dart.fetch_document_xml(ev.rcept_no, cache_dir=cache_dir)
        else:
            xml_text = ""
        parsed = parse_financing_xml(xml_text, ev.rcept_no, ev.event_code)
        if parsed is not None:
            existing[ev.rcept_no] = parsed
            parsed_new += 1

    if parsed_new > 0 or not (settings.data_dir / "state" / "gold_financing_terms.json").exists():
        repo._write_json("gold_financing_terms.json", existing)
    return existing
