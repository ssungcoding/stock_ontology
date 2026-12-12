from __future__ import annotations

import re
from dataclasses import replace
from datetime import date
from typing import Any

from ontology.validator import (
    DisclosureEventNode,
    EntityNode,
    EquityHoldingNode,
    ExecutiveTenureEdge,
    PersonNode,
)
from src.ingestion.opendart import classify_report_nm
from src.lake.entity_linking import EntityLinker, EntityMatchResult, make_person_key

SUMMARY_NAMES = {"계", "합계", "소계", "총계", "기타", "소액주주", "-", ""}
_CONTROL_PURPOSE_RE = re.compile(r"지배|경영권|자회사|종속회사|종속기업|물적분할")
_NON_CONTROL_PURPOSE_RE = re.compile(r"비지배|단순투자|일반투자|간접지배")


def classify_investment_control(purpose: str | None) -> tuple[str, str | None]:
    """Confirm control ONLY when official disclosure purpose explicitly states control/subsidiary."""
    cleaned = re.sub(r"\s+", " ", str(purpose or "")).strip()
    if not cleaned or cleaned in ("-", "N/A", "None", "nan"):
        return "EQUITY_ONLY", None
    if _CONTROL_PURPOSE_RE.search(cleaned) and not _NON_CONTROL_PURPOSE_RE.search(cleaned):
        return "CONFIRMED_CONTROL", f"invstmnt_purps:{cleaned[:40]}"
    return "EQUITY_ONLY", None


def _parse_optional_int(val: Any) -> int | None:
    f = _parse_float(val)
    return int(round(f)) if f is not None else None


def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "").replace("%", "")
    if not s or s in ("-", "N/A", "null", "None"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_int(val: Any) -> int:
    f = _parse_float(val)
    return int(round(f)) if f is not None else 0


def _parse_yyyymmdd(val: Any) -> date | None:
    digits = "".join(re.findall(r"\d", str(val or "")))
    if len(digits) < 8:
        return None
    try:
        return date(int(digits[:4]), int(digits[4:6]), int(digits[6:8]))
    except ValueError:
        return None


def _rcept_date(rcept_no: str, fallback: Any = None) -> date | None:
    return _parse_yyyymmdd(fallback) or _parse_yyyymmdd(rcept_no[:8])


def parse_disclosure_list(
    items: list[dict[str, Any]],
    include_corrections: bool = False,
    dedup_window_days: int = 30,
) -> list[DisclosureEventNode]:
    """Parse OpenDART list.json into independent DisclosureEventNodes (excluding duplicate corrections)."""
    parsed: list[tuple[DisclosureEventNode, bool]] = []
    for row in items:
        rcept_no = str(row.get("rcept_no", "")).strip()
        corp_code = str(row.get("corp_code", "")).strip()
        report_nm = str(row.get("report_nm", "")).strip()
        disclosed = _rcept_date(rcept_no, row.get("rcept_dt"))
        if not (len(rcept_no) == 14 and rcept_no.isdigit() and corp_code and disclosed):
            continue
        event_code, is_correction = classify_report_nm(report_nm)
        if not event_code:
            continue
        if is_correction and not include_corrections:
            continue
        parsed.append(
            (
                DisclosureEventNode(
                    rcept_no=rcept_no,
                    entity_id=corp_code,
                    event_code=event_code,
                    disclosed_date=disclosed,
                    report_nm=report_nm,
                ),
                is_correction,
            )
        )

    # 동일 기업·동일 이벤트가 단기간(기본 30일) 내 중복 접수된 경우 최초 원공시 1건만 독립 사건으로 집계
    parsed.sort(key=lambda x: (x[0].disclosed_date, x[0].rcept_no))
    last_seen: dict[tuple[str, str], date] = {}
    events: list[DisclosureEventNode] = []
    for ev, _ in parsed:
        key = (ev.entity_id, ev.event_code)
        prev_dt = last_seen.get(key)
        if dedup_window_days > 0 and prev_dt is not None and (ev.disclosed_date - prev_dt).days < dedup_window_days:
            continue
        last_seen[key] = ev.disclosed_date
        events.append(ev)
    return events


def parse_major_shareholders(
    items: list[dict[str, Any]], linker: EntityLinker
) -> tuple[list[EntityNode], list[EquityHoldingNode], list[EntityMatchResult]]:
    """Parse OpenDART hyslrSttus.json (최대주주현황) into corporate holdings and match logs."""
    extra_entities: dict[str, EntityNode] = {}
    holdings: list[EquityHoldingNode] = []
    match_logs: list[EntityMatchResult] = []

    for idx, row in enumerate(items):
        raw_name = str(row.get("nm", "")).strip()
        relate = str(row.get("relate", "")).strip()
        rcept_no = str(row.get("rcept_no", "")).strip()
        target_corp = str(row.get("corp_code", "")).strip()
        stake = _parse_float(row.get("trmend_posesn_stock_qota_rt"))
        disclosed = _rcept_date(rcept_no, row.get("rcept_dt"))

        if raw_name in SUMMARY_NAMES or stake is None or not (0.0 <= stake <= 100.0):
            continue
        if not (len(rcept_no) == 14 and rcept_no.isdigit() and target_corp and disclosed):
            continue
        # 개인 친인척·임원 주주는 법인 지분 그래프 노드로 오인하지 않음
        if any(k in relate for k in ("친인척", "임원", "배우자", "자녀")):
            continue

        match = linker.link(raw_name, reporting_corp_code=target_corp)
        if match.matched_id == target_corp:
            continue
        match_logs.append(match)
        if match.entity_type == "UnlistedEntity":
            extra_entities[match.matched_id] = EntityNode(
                entity_id=match.matched_id,
                entity_type="UnlistedEntity",
                entity_name=match.entity_name,
            )
        stock_kind_raw = str(row.get("stock_knd", "")).strip()
        stock_kind = stock_kind_raw if stock_kind_raw and stock_kind_raw not in ("-", "N/A", "None") else None
        holdings.append(
            EquityHoldingNode(
                holding_id=f"HYSLR-{rcept_no}-{idx}",
                holder_entity_id=match.matched_id,
                target_entity_id=target_corp,
                stake_pct=round(stake, 2),
                relation_type="MAJOR_SHAREHOLDER",
                rcept_no=rcept_no,
                match_stage=match.match_stage,
                valid_from=disclosed,
                control_status="EQUITY_ONLY",
                stock_kind=stock_kind,
            )
        )
    return list(extra_entities.values()), holdings, match_logs


def parse_other_corp_investments(
    items: list[dict[str, Any]], reporting_corp_code: str, linker: EntityLinker
) -> tuple[list[EntityNode], list[EquityHoldingNode], list[EntityMatchResult]]:
    """Parse OpenDART otrCprInvstmntSttus.json (타법인출자현황), preserving UnlistedEntity bridges."""
    extra_entities: dict[str, EntityNode] = {}
    holdings: list[EquityHoldingNode] = []
    match_logs: list[EntityMatchResult] = []

    for idx, row in enumerate(items):
        raw_name = str(row.get("inv_prm", "")).strip()
        rcept_no = str(row.get("rcept_no", "")).strip()
        holder_corp = str(row.get("corp_code", "")).strip() or reporting_corp_code
        stake = _parse_float(row.get("trmend_blce_qota_rt"))
        disclosed = _rcept_date(rcept_no, row.get("rcept_dt"))

        if raw_name in SUMMARY_NAMES or stake is None or not (0.0 <= stake <= 100.0):
            continue
        if not (len(rcept_no) == 14 and rcept_no.isdigit() and holder_corp and disclosed):
            continue

        if (
            holder_corp == "00164742" and raw_name == "HMM"
            and _parse_yyyymmdd(row.get("frst_acqs_de")) == date(2013, 10, 23)
        ):
            # 현대차 사업보고서의 해당 출자 건에서 HMM은 멕시코 판매법인의 약칭이다.
            match = replace(linker.link("HYUNDAI MOTOR DE MEXICO S DE RL DE CV"), raw_name=raw_name)
        else:
            match = linker.link(raw_name, reporting_corp_code=holder_corp)
        if match.matched_id == holder_corp:
            continue
        match_logs.append(match)
        if match.entity_type == "UnlistedEntity":
            extra_entities[match.matched_id] = EntityNode(
                entity_id=match.matched_id,
                entity_type="UnlistedEntity",
                entity_name=match.entity_name,
            )
        purpose_clean = re.sub(r"\s+", " ", str(row.get("invstmnt_purps") or "")).strip()
        purpose = purpose_clean if purpose_clean and purpose_clean not in ("-", "N/A", "None") else None
        control_status, control_evidence = classify_investment_control(purpose)
        holdings.append(
            EquityHoldingNode(
                holding_id=f"OTRCPR-{rcept_no}-{idx}",
                holder_entity_id=holder_corp,
                target_entity_id=match.matched_id,
                stake_pct=round(stake, 2),
                relation_type="SUBSIDIARY_OR_INVESTEE",
                rcept_no=rcept_no,
                match_stage=match.match_stage,
                valid_from=disclosed,
                control_status=control_status,
                control_evidence=control_evidence,
                investment_purpose=purpose,
                book_value_krw=_parse_optional_int(row.get("trmend_blce_acntbk_amount")),
                investee_total_assets_krw=_parse_optional_int(row.get("recent_bsns_year_fnnr_sttus_tot_assets")),
                investee_net_income_krw=_parse_optional_int(row.get("recent_bsns_year_fnnr_sttus_thstrm_ntpf")),
            )
        )
    return list(extra_entities.values()), holdings, match_logs


def parse_executives(
    items: list[dict[str, Any]], reporting_corp_code: str, salt: str
) -> tuple[list[PersonNode], list[ExecutiveTenureEdge]]:
    """Parse OpenDART exctvSttus.json (임원현황) -> HMAC person_key only (zero raw birth_ym)."""
    persons: dict[str, PersonNode] = {}
    tenures: list[ExecutiveTenureEdge] = []

    for row in items:
        nm = str(row.get("nm", "")).strip()
        birth_ym = str(row.get("birth_ym", "")).strip()
        rcept_no = str(row.get("rcept_no", "")).strip()
        corp_code = str(row.get("corp_code", "")).strip() or reporting_corp_code
        disclosed = _rcept_date(rcept_no, row.get("rcept_dt"))

        if nm in SUMMARY_NAMES or not (len(rcept_no) == 14 and rcept_no.isdigit() and disclosed):
            continue
        try:
            pkey, masked = make_person_key(nm, birth_ym, salt)
        except ValueError:
            continue

        persons[pkey] = PersonNode(person_key=pkey, masked_name=masked)
        tenures.append(
            ExecutiveTenureEdge(
                person_key=pkey,
                entity_id=corp_code,
                role_title=str(row.get("ofcps", "")).strip(),
                is_registered="등기" in str(row.get("rgist_exctv_at", "")) and "미등기" not in str(row.get("rgist_exctv_at", "")),
                rcept_no=rcept_no,
                valid_from=disclosed,
            )
        )
    return list(persons.values()), tenures


def parse_stake_reports(
    items: list[dict[str, Any]], endpoint: str, linker: EntityLinker
) -> tuple[list[EntityNode], list[EquityHoldingNode], list[DisclosureEventNode]]:
    """Parse majorstock.json / elestock.json -> updated holdings + INSIDER_BUY events on >= +1%p."""
    extra_entities: dict[str, EntityNode] = {}
    holdings: list[EquityHoldingNode] = []
    events: list[DisclosureEventNode] = []
    is_major = "majorstock" in endpoint

    for idx, row in enumerate(items):
        rcept_no = str(row.get("rcept_no", "")).strip()
        target_corp = str(row.get("corp_code", "")).strip()
        reporter = str(row.get("repror", "")).strip()
        disclosed = _rcept_date(rcept_no, row.get("rcept_dt"))
        stake = _parse_float(row.get("stkrt" if is_major else "sp_stock_lmp_rate"))
        delta = _parse_float(row.get("stkrt_irds" if is_major else "sp_stock_lmp_irds_rate"))

        if reporter in SUMMARY_NAMES or not (len(rcept_no) == 14 and rcept_no.isdigit() and target_corp and disclosed):
            continue

        if stake is not None and 0.0 <= stake <= 100.0 and is_major:
            match = linker.link(reporter, reporting_corp_code=target_corp)
            if match.matched_id != target_corp:
                if match.entity_type == "UnlistedEntity":
                    extra_entities[match.matched_id] = EntityNode(
                        entity_id=match.matched_id,
                        entity_type="UnlistedEntity",
                        entity_name=match.entity_name,
                    )
                holdings.append(
                    EquityHoldingNode(
                        holding_id=f"MAJOR-{rcept_no}-{idx}",
                        holder_entity_id=match.matched_id,
                        target_entity_id=target_corp,
                        stake_pct=round(stake, 2),
                        relation_type="MAJOR_STAKE_REPORT",
                        rcept_no=rcept_no,
                        match_stage=match.match_stage,
                        valid_from=disclosed,
                    )
                )

        if delta is not None and delta >= 1.0:
            events.append(
                DisclosureEventNode(
                    rcept_no=rcept_no,
                    entity_id=target_corp,
                    event_code="INSIDER_BUY",
                    disclosed_date=disclosed,
                    report_nm=f"{reporter} 장내 지분 매입 (+{delta:.2f}%p)",
                    metric_value=round(delta, 2),
                )
            )
    return list(extra_entities.values()), holdings, events


def parse_fsc_stock_prices(
    items: list[dict[str, Any]], stock_to_entity: dict[str, str]
) -> list[dict[str, Any]]:
    """Parse data.go.kr getStockPriceInfo JSON into build_gold_prices input rows."""
    rows: list[dict[str, Any]] = []
    for item in items:
        raw_code = str(item.get("srtnCd", "")).strip().lstrip("A").zfill(6)
        entity_id = stock_to_entity.get(raw_code)
        trade_dt = _parse_yyyymmdd(item.get("basDt"))
        close_px = _parse_float(item.get("clpr"))
        if not (entity_id and trade_dt and close_px and close_px > 0):
            continue
        rows.append(
            {
                "entity_id": entity_id,
                "trade_date": trade_dt,
                "raw_close": close_px,
                "high": _parse_float(item.get("hipr")),
                "low": _parse_float(item.get("lopr")),
                "volume": _parse_int(item.get("trqu")),
                "flt_rt": _parse_float(item.get("fltRt")),
                "bas_prc": _parse_float(item.get("basPrc")),
            }
        )
    return rows


def parse_fsc_market_index(
    items: list[dict[str, Any]], index_code: str = "KOSPI"
) -> list[dict[str, Any]]:
    """Parse data.go.kr getStockMarketIndex JSON into benchmark rows."""
    rows: list[dict[str, Any]] = []
    for item in items:
        trade_dt = _parse_yyyymmdd(item.get("basDt"))
        close_val = _parse_float(item.get("clpr"))
        if not (trade_dt and close_val and close_val > 0):
            continue
        rows.append(
            {
                "index_code": index_code,
                "trade_date": trade_dt,
                "close_val": close_val,
                "daily_ret_pct": _parse_float(item.get("fltRt")) or 0.0,
            }
        )
    return rows
