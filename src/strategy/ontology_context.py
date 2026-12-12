from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

import pandas as pd

from ontology.validator import EquityHoldingNode, ExecutiveTenureEdge
from src.graph.neo4j_sync import is_contract_active
from src.ingestion.opendart import classify_report_nm
from src.lake.parsers.credit import induty_code_to_name
from src.strategy.market_data import (
    MonthlyData,
    _as_date,
    _benchmark_context,
    _eok,
    _market_features,
    _receipt_day,
)


RELATIONS = ("equity", "shared_executives", "debt_guarantees", "money_loans", "supply", "collateral")


_KOREAN_PERSON_RE = re.compile(r"^[가-힣]{2,4}$")


_FUND_BRIDGE_RE = re.compile(
    r"투자조합|사모투자|펀드|PFV|신성장|벤처|밸류업|자산운용|투자목적|특수목적|SPC", re.I
)


_OUTSIDE_EXEC_RE = re.compile(r"사외|감사|기타비상무")


_NOISE_DISCLOSURE_RE = re.compile(
    r"기업설명회\(IR\)|의결권대리행사|특정증권등소유상황보고서|대량보유상황보고서\(약식\)|"
    r"주주총회소집|주주명부폐쇄|증권신고서\(채무증권\)|일괄신고추가서류|투자설명서|효력발생안내|"
    r"주식매수선택권|기업지배구조보고서|지속가능경영보고서|최대주주등소유주식변동신고서"
)


_ADVERSE_EVENT_CODES = {"REHAB_FILING", "AUDIT_NON_CLEAN", "PAID_IN_CAPITAL", "DILUTIVE_CB_BW", "MERGER_SPLIT"}


_POSITIVE_EVENT_CODES = {"MAJOR_CONTRACT", "TREASURY_BURN", "DIVIDEND"}


# 자본희석·신용부실 핵심 악재만 RISK로 분류 (대기업 일상 상사소송·중대재해·단순 절차공시 오탐 차단)
_RISK_TITLE_RE = re.compile(r"유상증자|전환사채|신주인수권부사채|교환사채|회생|감사의견|횡령|배임|부도|거래정지")


_RISK_EXCLUDE_RE = re.compile(r"발행결과|청약결과|발행가액|안내공시|증권발행실적보고서|전환가액의조정")


# 잠정실적은 증감 방향 미확정이므로 NEUTRAL 유지 (어닝쇼크 호재 오분류 방지)
_POSITIVE_TITLE_RE = re.compile(r"공급계약|주식소각|자기주식취득|배당")


_AMEND_PREFIX_RE = re.compile(r"^(\[[^\]]+\]\s*)+")


_LINKED_FILING_KEYWORDS = (
    "잠정)실적", "잠정실적", "공급계약", "채무보증", "금전대여", "담보제공",
    "유상증자", "전환사채", "신주인수권부사채", "주식소각", "자기주식", "배당",
    "합병", "분할", "회생", "감사의견", "최대주주변경", "소송", "신규시설투자",
)


_SUBSIDIARY_RELATIONS = {"자회사", "종속회사", "손자회사", "해외자회사", "해외종속회사", "국내자회사"}


@dataclass(frozen=True)
class _LinkedRelation:
    source: str
    label: str
    receipts: tuple[str, ...]
    adverse_only: bool
    available_from: date
    equity_path: tuple[tuple[str, str], ...] = ()
    effective_stake_pct: float | None = None
    control_status: str = "EQUITY_ONLY"
    book_value_krw: int | None = None
    investee_net_income_krw: int | None = None
    credit_amount_krw: int | None = None
    credit_equity_ratio_pct: float | None = None


def _classify_signal(ev_code: str | None, title: str) -> str:
    # 계약 종료·정정 제목은 신규 수주나 배당 증가를 입증하지 않는다.
    if re.search(r"해지|해제|철회|취소", title):
        return "NEUTRAL"
    if ev_code in _ADVERSE_EVENT_CODES:
        return "RISK"
    if _RISK_TITLE_RE.search(title) and not _RISK_EXCLUDE_RE.search(title):
        return "RISK"
    if "정정" in title or "재공시" in title:
        return "NEUTRAL"
    if ev_code in _POSITIVE_EVENT_CODES or _POSITIVE_TITLE_RE.search(title):
        return "POSITIVE"
    return "NEUTRAL"


def _entity_label(data: MonthlyData, eid: str, latest_identities: dict[str, dict[str, Any]]) -> tuple[str | None, str | None]:
    info = data.entity_directory.get(eid)
    if info:
        name = info.get("name") or data.company_names.get(eid)
        if info.get("stock_code"):
            return name, "ListedCompany"
        if info.get("entity_type") == "UnlistedEntity" and name and _KOREAN_PERSON_RE.match(name.strip()):
            return name, "Individual"
        return name, "UnlistedCompany" if info.get("entity_type") == "UnlistedEntity" else "Company"
    ident = latest_identities.get(eid)
    if ident and ident.get("company_name"):
        return ident["company_name"], "ListedCompany" if ident.get("stock_code") else "Company"
    if eid in data.company_names:
        return data.company_names[eid], "ListedCompany"
    return None, None


def _fact_priority(kind: str, row: dict[str, Any], universe: set[str], as_of: date) -> tuple:
    both_in = int(row["from"] in universe and row["to"] in universe)
    pub = row["published_on"]
    if kind == "equity":
        return (both_in, float(row.get("stake_pct") or 0.0), pub)
    if kind in ("debt_guarantees", "money_loans", "collateral"):
        return (float(row.get("equity_ratio_pct") or 0.0), float(row.get("amount_krw") or 0.0), pub)
    if kind == "supply":
        recent_cut = (as_of - timedelta(days=540)).isoformat()
        return (int(pub >= recent_cut), float(row.get("amount_krw") or 0.0), pub)
    return (both_in, pub, tuple(row["evidence"]))


def build_decision_input(
    data: MonthlyData, as_of: date, *, include_financials: bool = False,
) -> dict[str, Any]:
    universe = set(data.universe)
    filings = data.historical_filings(as_of)
    all_receipt_days = {filing["receipt"]: filing["published_on"] for filing in data.filings}
    latest_identities = {row["entity_id"]: row for row in filings if row["company_name"]}
    window_start = (pd.Timestamp(as_of + timedelta(days=1)) - pd.DateOffset(months=1)).date()
    market_day = max(day for day in data.index if day <= as_of)

    bench_ctx = _benchmark_context(data.index, as_of)
    kospi_1m_ret = bench_ctx.get("kospi_return_1m_pct")
    event_code_by_rcept = {ev.rcept_no: ev.event_code for ev in data.events if ev.disclosed_date <= as_of}

    market = []
    market_by_id: dict[str, dict[str, Any]] = {}
    for entity in data.universe:
        identity = latest_identities.get(entity, {})
        row_m = {
            **_market_features(data, entity, as_of, market_day, kospi_1m_ret=kospi_1m_ret),
            "name": identity.get("company_name") or data.company_names.get(entity),
            "stock_code": identity.get("stock_code") or None,
            "evidence": f"PRICE:{entity}",
        }
        market.append(row_m)
        market_by_id[entity] = row_m

    # 반복성 잡공시 제외 + 종목당 최근 1개월 핵심 공시 상위 6건으로 경량화 (72KB -> ~15KB)
    disc_by_ent: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in filings:
        if row["entity_id"] not in universe or row["published_on"] < window_start:
            continue
        rno = row["receipt"]
        title = row["title"]
        if rno not in event_code_by_rcept and _NOISE_DISCLOSURE_RE.search(title):
            continue
        disc_by_ent[row["entity_id"]].append(row)
    compact_disclosures: list[dict[str, Any]] = []
    for entity in data.universe:
        ent_rows = disc_by_ent.get(entity, [])
        ent_rows.sort(
            key=lambda r: (
                r["receipt"] in event_code_by_rcept,
                any(kw in r["title"] for kw in _LINKED_FILING_KEYWORDS),
                r["published_on"],
                r["receipt"],
            ),
            reverse=True,
        )
        for row in ent_rows[:6]:
            compact_disclosures.append({
                "entity_id": row["entity_id"],
                "date": row["published_on"].isoformat(),
                "receipt": row["receipt"],
                "title": row["title"],
            })

    decision: dict[str, Any] = {
        "as_of": as_of.isoformat(),
        "benchmark_context": bench_ctx,
        "market": market,
        "recent_disclosures": compact_disclosures,
    }
    latest_annual_rev_eok: dict[str, tuple[date, float]] = {}
    latest_ann_rev_fallback_eok: dict[str, float] = {}
    latest_equity_eok: dict[str, float] = {}
    latest_ann_net_inc_eok: dict[str, float] = {}
    if data.financials:
        latest_fin: dict[str, dict[str, Any]] = {}
        latest_shares: dict[str, tuple[date, int]] = {}
        for rec in data.financials:
            eid = str(rec.get("entity_id") or "")
            disc = _as_date(rec.get("disclosed_date"))
            receipt = str(rec.get("rcept_no") or "")
            reported = all_receipt_days.get(receipt) or _receipt_day(receipt)
            if disc and reported:
                disc = max(disc, reported)
            if eid not in universe or disc is None or disc > as_of:
                continue
            if str(rec.get("reprt_code") or "") == "11011" and rec.get("revenue_krw"):
                rev_e = _eok(rec.get("revenue_krw"))
                if rev_e and rev_e > 0:
                    prev_ar = latest_annual_rev_eok.get(eid)
                    if prev_ar is None or disc >= prev_ar[0]:
                        latest_annual_rev_eok[eid] = (disc, rev_e)
            sh = rec.get("shares_outstanding")
            if sh and int(sh) > 0:
                prev_sh = latest_shares.get(eid)
                if prev_sh is None or disc >= prev_sh[0]:
                    latest_shares[eid] = (disc, int(sh))
            prev = latest_fin.get(eid)
            if prev is None or (disc, rec.get("bsns_year", 0), rec.get("rcept_no", "")) >= (
                _as_date(prev["disclosed_date"]) or date.min, prev["bsns_year"], prev["receipt"]
            ):
                latest_fin[eid] = {
                    "entity_id": eid,
                    "period": rec.get("period_label"),
                    "bsns_year": rec.get("bsns_year"),
                    "reprt_code": rec.get("reprt_code"),
                    "fs_div": rec.get("fs_div"),
                    "disclosed_date": disc.isoformat(),
                    "receipt": rec.get("rcept_no"),
                    "revenue_eok": _eok(rec.get("revenue_krw")),
                    "op_inc_eok": _eok(rec.get("operating_income_krw")),
                    "net_inc_eok": _eok(rec.get("net_income_krw")),
                    "equity_eok": _eok(rec.get("equity_krw")),
                    "debt_ratio_pct": rec.get("debt_ratio_pct"),
                    "op_margin_pct": rec.get("op_margin_pct"),
                    "roe_pct": rec.get("roe_pct"),
                    "_net_krw": rec.get("net_income_krw"),
                    "_equity_krw": rec.get("equity_krw"),
                    "_eps_krw": rec.get("eps_krw"),
                    "_bps_krw": rec.get("bps_krw"),
                    "_dps_krw": rec.get("dps_krw"),
                    "_source": rec.get("source"),
                }
        quarter_scale = {"11013": 4.0, "11012": 2.0, "11014": 4.0 / 3.0, "11011": 1.0}
        fin_rows: list[dict[str, Any]] = []
        for eid in data.universe:
            if eid not in latest_fin:
                continue
            item = dict(latest_fin[eid])
            net_krw = item.pop("_net_krw", None)
            eq_krw = item.pop("_equity_krw", None)
            eps_krw = item.pop("_eps_krw", None)
            bps_krw = item.pop("_bps_krw", None)
            dps_krw = item.pop("_dps_krw", None)
            src_name = str(item.pop("_source", "") or "")
            rc = item.pop("reprt_code", None)
            px = market_by_id.get(eid, {}).get("last_close_krw")
            sh_pair = latest_shares.get(eid)
            # 네이버 분기 행(naver / naver_fallback)은 단독 1개 분기(×4), OpenDART 반기/3분기는 누적(×2, ×4/3)
            is_standalone_q = str(rc or "11011") != "11011" and (
                src_name.startswith("naver") or (not src_name and eps_krw is not None)
            )
            scale = 4.0 if is_standalone_q else quarter_scale.get(str(rc or "11011"), 1.0)
            if item.get("revenue_eok") and item["revenue_eok"] > 0:
                latest_ann_rev_fallback_eok[eid] = round(float(item["revenue_eok"]) * scale, 1)
            if item.get("equity_eok") and item["equity_eok"] > 0:
                latest_equity_eok[eid] = float(item["equity_eok"])
            if item.get("net_inc_eok") is not None:
                latest_ann_net_inc_eok[eid] = round(float(item["net_inc_eok"]) * scale, 1)
            if px and px > 0:
                if sh_pair:
                    mcap = float(px) * sh_pair[1]
                    item["market_cap_eok"] = _eok(mcap)
                if bps_krw and bps_krw > 0:
                    item["pbr"] = round(float(px) / float(bps_krw), 2)
                elif sh_pair and eq_krw and eq_krw > 0:
                    item["pbr"] = round(float(px) * sh_pair[1] / float(eq_krw), 2)
                if eps_krw and eps_krw > 0:
                    ann_eps = float(eps_krw) * scale
                    item["per"] = round(float(px) / ann_eps, 2) if ann_eps > 0 else None
                elif sh_pair and net_krw and net_krw > 0:
                    ann_net = float(net_krw) * scale
                    item["per"] = round(float(px) * sh_pair[1] / ann_net, 2) if ann_net > 0 else None
                if dps_krw and dps_krw > 0 and str(rc) == "11011":
                    item["div_yield_pct"] = round(float(dps_krw) / float(px) * 100.0, 2)
            fin_rows.append(item)
        if include_financials:
            decision["financials"] = fin_rows

    by_type: dict[str, list[dict[str, Any]]] = {kind: [] for kind in RELATIONS}
    neighbors: dict[str, list[_LinkedRelation]] = defaultdict(list)

    # 공식 공시 근거로 지배(자회사/종속회사) 여부가 확인된 (holder, target) 쌍 수집 (지분율 20~50%만으로 추정하지 않음)
    active_credit_and_col = [c for c in [*data.credit, *data.collateral] if is_contract_active(c, as_of)]
    confirmed_control: dict[tuple[str, str], str] = {}
    for c in active_credit_and_col:
        rel_clean = re.sub(r"\s+", "", str(c.counterparty_relation or ""))
        if rel_clean in _SUBSIDIARY_RELATIONS:
            confirmed_control.setdefault(
                (c.provider_entity_id, c.counterparty_entity_id),
                f"credit_relation:{rel_clean}:{c.rcept_no}",
            )
        if c.filing_corp_id and c.filing_corp_id != c.provider_entity_id:
            confirmed_control.setdefault(
                (c.filing_corp_id, c.provider_entity_id),
                f"subsidiary_filing:{c.rcept_no}",
            )

    def add(kind: str, left: str, right: str, receipts: tuple[str, ...], known_since: date,
            *, effective_from: date | None = None,
            _book_value_krw: int | None = None,
            _investee_net_income_krw: int | None = None,
            **fields: Any) -> None:
        if left == right or (left not in universe and right not in universe):
            return
        proof_dates = [all_receipt_days.get(receipt) or _receipt_day(receipt) for receipt in receipts]
        if any(day is None or day > as_of for day in proof_dates):
            return
        published = max(known_since, *[day for day in proof_dates if day])
        if published <= as_of:
            row_f: dict[str, Any] = {
                "from": left, "to": right, "published_on": published.isoformat(),
                "evidence": list(dict.fromkeys(receipts)), **fields,
            }
            l_name, l_type = _entity_label(data, left, latest_identities)
            r_name, r_type = _entity_label(data, right, latest_identities)
            if l_name:
                row_f["from_name"] = l_name
            if l_type and l_type != "ListedCompany":
                row_f["from_type"] = l_type
            if r_name:
                row_f["to_name"] = r_name
            if r_type and r_type != "ListedCompany":
                row_f["to_type"] = r_type
            by_type[kind].append(row_f)

            ev_t = tuple(row_f["evidence"])
            available = max(published, effective_from or published)
            if kind == "equity":
                stake = float(fields.get("stake_pct") or 0.0)
                c_status = str(fields.get("control_status") or "EQUITY_ONLY")
                if stake >= 20.0:
                    # 출자 방향을 표시한다. 지분율만으로 지배관계를 단정하지 않는다.
                    if left in universe:
                        neighbors[left].append(_LinkedRelation(
                            right, f"피출자사 지분 {stake:g}%", ev_t, False, available, ((left, right),),
                            effective_stake_pct=stake, control_status=c_status,
                            book_value_krw=_book_value_krw, investee_net_income_krw=_investee_net_income_krw,
                        ))
                    # 출자사의 중대 악재만 피출자사에 전달 (출자사의 장부가액은 피출자사의 출자 노출이 아님)
                    if right in universe:
                        neighbors[right].append(_LinkedRelation(
                            left, f"출자사 지분 {stake:g}%", ev_t, True, available, ((left, right),),
                            effective_stake_pct=stake, control_status=c_status,
                        ))
            elif kind in ("debt_guarantees", "money_loans", "collateral"):
                # 단방향 신용 전이: 채무자/차입자(right) -> 보증인/대여자(left)
                if left in universe:
                    amt_s = f" {_eok(fields['amount_krw'])}억" if fields.get("amount_krw") else ""
                    neighbors[left].append(_LinkedRelation(
                        right, f"{kind}{amt_s}", ev_t, False, available,
                        credit_amount_krw=fields.get("amount_krw"),
                        credit_equity_ratio_pct=fields.get("equity_ratio_pct"),
                    ))
            elif kind == "supply":
                # 핵심 공급망(1,000억 이상)만 양방향 전이 (소액 납품사 노이즈 차단)
                amt = fields.get("amount_krw") or 0
                if amt >= 100_000_000_000:
                    if left in universe:
                        neighbors[left].append(_LinkedRelation(right, "공급계약 거래처", ev_t, False, available))
                    if right in universe:
                        neighbors[right].append(_LinkedRelation(left, "공급계약 공급사", ev_t, False, available))
            elif kind == "shared_executives":
                # 상근 사내임원 겸직은 중대 악재 전이만 허용
                if left in universe:
                    neighbors[left].append(_LinkedRelation(right, "상근임원 겸직", ev_t, True, available))
                if right in universe:
                    neighbors[right].append(_LinkedRelation(left, "상근임원 겸직", ev_t, True, available))

    holding_history: dict[tuple[str, str], list[tuple[date, EquityHoldingNode]]] = defaultdict(list)
    verified_holdings: list[tuple[date, EquityHoldingNode]] = []
    for h in data.holdings:
        proof_day = all_receipt_days.get(h.rcept_no) or _receipt_day(h.rcept_no)
        if h.match_stage == "MANUAL_REVIEW" or proof_day is None:
            continue
        available = max(proof_day, h.valid_from)
        if available > as_of or (h.valid_to and h.valid_to < window_start):
            continue
        holding_history[h.holder_entity_id, h.target_entity_id].append((available, h))
        if h.valid_to is None or h.valid_to >= as_of:
            verified_holdings.append((available, h))
            if h.control_status == "CONFIRMED_CONTROL":
                confirmed_control.setdefault(
                    (h.holder_entity_id, h.target_entity_id),
                    h.control_evidence or f"disclosure:{h.rcept_no}",
                )
    for _, holding in verified_holdings:
        pair = (holding.holder_entity_id, holding.target_entity_id)
        c_ev = confirmed_control.get(pair)
        c_status = "CONFIRMED_CONTROL" if c_ev else "EQUITY_ONLY"
        eq_fields: dict[str, Any] = {"stake_pct": holding.stake_pct, "control_status": c_status}
        if c_ev:
            eq_fields["control_evidence"] = c_ev
        if holding.stock_kind:
            eq_fields["stock_kind"] = holding.stock_kind
        if holding.book_value_krw is not None:
            bv_eok = _eok(holding.book_value_krw)
            eq_fields["book_value_eok"] = bv_eok
            holder_eq = latest_equity_eok.get(holding.holder_entity_id)
            if holder_eq and holder_eq > 0 and bv_eok is not None:
                eq_fields["book_value_to_holder_equity_pct"] = round(bv_eok / holder_eq * 100.0, 2)
        if holding.investee_net_income_krw is not None:
            ni_eok = _eok(holding.investee_net_income_krw)
            eq_fields["investee_net_income_eok"] = ni_eok
            if ni_eok is not None:
                eq_fields["attributable_net_income_eok"] = round(ni_eok * holding.stake_pct / 100.0, 1)
        add("equity", holding.holder_entity_id, holding.target_entity_id, (holding.rcept_no,),
            holding.valid_from, _book_value_krw=holding.book_value_krw,
            _investee_net_income_krw=holding.investee_net_income_krw, **eq_fields)

    executives: dict[str, dict[str, ExecutiveTenureEdge]] = defaultdict(dict)
    for tenure in data.tenures:
        # 사외이사·감사 겸직 노이즈 차단: 등기 상근임원만 연결
        if not tenure.is_registered or _OUTSIDE_EXEC_RE.search(tenure.role_title or ""):
            continue
        if tenure.valid_from <= as_of and (tenure.valid_to is None or as_of <= tenure.valid_to):
            executives[tenure.person_key][tenure.entity_id] = tenure
    for tenures in executives.values():
        ids = sorted(tenures)
        for i, src in enumerate(ids):
            for dst in ids[i + 1:]:
                a, b = tenures[src], tenures[dst]
                add("shared_executives", src, dst, (a.rcept_no, b.rcept_no), max(a.valid_from, b.valid_from))

    for c in active_credit_and_col:
        kind = {"DEBT_GUARANTEE": "debt_guarantees", "MONEY_LOAN": "money_loans", "COLLATERAL": "collateral"}[c.contract_type]
        add(kind, c.provider_entity_id, c.counterparty_entity_id, (c.rcept_no,), c.disclosed_from,
            effective_from=c.valid_from, amount_krw=c.amount_krw, equity_ratio_pct=c.equity_ratio_pct,
            counterparty_relation=c.counterparty_relation)
    for c in data.supply:
        if c.active_on(as_of):
            add("supply", c.supplier.entity_id, c.buyer.entity_id, (c.rcept_no,), c.disclosed_from,
                effective_from=c.valid_from, amount_krw=c.amount_krw, item=c.item)

    # 중요도(지분율·금액·자기자본비율) + 최신성 기준으로 슬림화 (LLM 주의력 분산 방지: 종목당 상위 2건)
    per_kind_cap = {"equity": 2, "shared_executives": 2, "debt_guarantees": 2, "money_loans": 2, "supply": 2, "collateral": 2}
    relationship_summary = {}
    for kind, relations in by_type.items():
        cap_k = per_kind_cap[kind]
        selected: dict[tuple, dict] = {}
        filtered_rels = relations
        if kind in ("debt_guarantees", "money_loans", "collateral") and len(relations) > 2:
            material = [
                r for r in relations
                if (float(r.get("equity_ratio_pct") or 0.0) >= 1.0 or float(r.get("amount_krw") or 0.0) >= 50_000_000_000)
            ]
            if material:
                filtered_rels = material
        ranked = sorted(filtered_rels, key=lambda row: _fact_priority(kind, row, universe, as_of), reverse=True)
        counts: dict[str, int] = defaultdict(int)
        for row in ranked:
            parties = {row["from"], row["to"]} & universe
            if any(counts[entity] < cap_k for entity in parties):
                selected[(row["from"], row["to"], tuple(row["evidence"]))] = row
                for entity in parties:
                    counts[entity] += 1
        relationship_summary[kind] = {"eligible_count": len(relations), "facts": list(selected.values())}

    # 업종(KSIC 코드 + 한글 업종명) 및 동일 업종 피어 1개월 평균·상대강도 산출
    industries: dict[str, dict[str, Any]] = {}
    for row in sorted(data.industries, key=lambda r: r.get("observed_on") or date.min):
        obs = row.get("observed_on")
        if obs is None or obs <= as_of:
            industries[row["entity_id"]] = row

    sector_rets: dict[str, list[tuple[str, float]]] = defaultdict(list)
    for entity in data.universe:
        ind = industries.get(entity)
        r1m = market_by_id.get(entity, {}).get("return_1m_pct")
        if ind and ind.get("induty_code") and r1m is not None:
            sector_rets[str(ind["induty_code"])[:2]].append((entity, float(r1m)))

    industry_rows: list[dict[str, Any]] = []
    sector_peer_map: dict[str, float | None] = {}
    rel_sector_map: dict[str, float | None] = {}
    for entity in data.universe:
        if entity in industries:
            ind = industries[entity]
            code = str(ind["induty_code"])
            peers = [val for eid, val in sector_rets.get(code[:2], []) if eid != entity]
            peer_avg = round(sum(peers) / len(peers), 2) if peers else None
            sector_peer_map[entity] = peer_avg
            r1m = market_by_id.get(entity, {}).get("return_1m_pct")
            rel_sec = round(float(r1m) - peer_avg, 2) if (r1m is not None and peer_avg is not None) else None
            rel_sector_map[entity] = rel_sec
            entry: dict[str, Any] = {
                "entity_id": entity,
                "induty_code": code,
                "industry_name": ind.get("industry_name") or induty_code_to_name(code),
            }
            if ind.get("observed_on") is not None:
                entry["observed_on"] = ind["observed_on"].isoformat()
            if peer_avg is not None:
                entry["sector_peer_1m_ret_pct"] = peer_avg
            if rel_sec is not None:
                entry["rel_vs_sector_1m_pct"] = rel_sec
            industry_rows.append(entry)
        else:
            industry_rows.append({"entity_id": entity, "induty_code": None})

    # 2홉 방향성 핵심 지분(>=20%) 연결 확장: 펀드/투자조합 브리지 차단 + 지배구조(지주->중간지주->손자사, 공통모회사 중대악재)만 허용
    children_20: dict[str, list[tuple[str, float, str, date]]] = defaultdict(list)
    parents_20: dict[str, list[tuple[str, float, str, date]]] = defaultdict(list)
    for available, h in verified_holdings:
        if h.stake_pct < 20.0:
            continue
        children_20[h.holder_entity_id].append((h.target_entity_id, h.stake_pct, h.rcept_no, available))
        parents_20[h.target_entity_id].append((h.holder_entity_id, h.stake_pct, h.rcept_no, available))

    # 기업집단·공급망 연결 상장 피어(유니버스 내) 1개월 평균 수익률 집계용 그래프
    listed_peers: dict[str, set[str]] = defaultdict(set)
    for eq in by_type["equity"]:
        if float(eq.get("stake_pct") or 0.0) >= 15.0 and eq["from"] in universe and eq["to"] in universe:
            listed_peers[eq["from"]].add(eq["to"])
            listed_peers[eq["to"]].add(eq["from"])
    for sup in by_type["supply"]:
        if (sup.get("amount_krw") or 0) >= 100_000_000_000 and sup["from"] in universe and sup["to"] in universe:
            listed_peers[sup["from"]].add(sup["to"])
            listed_peers[sup["to"]].add(sup["from"])

    for target in data.universe:
        direct_nbs = {link.source for link in neighbors.get(target, [])}
        # 1) 지주(target) -> 중간지주(mid) -> 손자회사(sub): 손자회사 주요 이벤트 전이
        for mid, s1, r1, d1 in children_20.get(target, []):
            mid_name, _ = _entity_label(data, mid, latest_identities)
            if _FUND_BRIDGE_RE.search(mid_name or ""):
                continue
            for sub, s2, r2, d2 in children_20.get(mid, []):
                if sub != target and sub not in direct_nbs:
                    direct_nbs.add(sub)
                    neighbors[target].append(_LinkedRelation(
                        sub, f"2홉 간접출자({mid_name or mid} {s1:g}%→{s2:g}%)", (r1, r2), False,
                        max(d1, d2), ((target, mid), (mid, sub)),
                        effective_stake_pct=round(s1 * s2 / 100.0, 2),
                        control_status="CONFIRMED_CONTROL" if (
                            (target, mid) in confirmed_control and (mid, sub) in confirmed_control
                        ) else "EQUITY_ONLY",
                    ))
                if sub != target and sub in universe:
                    listed_peers[target].add(sub)
        # 2) 동일 지주사(mid) 아래 핵심 자매사(sib): 중대 악재(ADVERSE)만 전이 (펀드/조합 공동출자 차단)
        for mid, s1, r1, d1 in parents_20.get(target, []):
            mid_name, _ = _entity_label(data, mid, latest_identities)
            if _FUND_BRIDGE_RE.search(mid_name or ""):
                continue
            for sib, s2, r2, d2 in children_20.get(mid, []):
                if sib != target and sib not in direct_nbs:
                    direct_nbs.add(sib)
                    neighbors[target].append(_LinkedRelation(
                        sib, f"2홉 공통출자사({mid_name or mid} {s1:g}%→{s2:g}%)", (r1, r2), True,
                        max(d1, d2), ((mid, target), (mid, sib)),
                        effective_stake_pct=round(s1 * s2 / 100.0, 2),
                    ))
                if sib != target and sib in universe:
                    listed_peers[target].add(sib)

    # 1~2홉 연결 계열사·거래처의 고신호 공시 및 구조화 이벤트 전이(linked_events)
    recent_ext_filings: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in filings:
        if row["published_on"] < window_start:
            continue
        rno = row["receipt"]
        title = row["title"]
        if rno in event_code_by_rcept or (
            not _NOISE_DISCLOSURE_RE.search(title) and any(kw in title for kw in _LINKED_FILING_KEYWORDS)
        ):
            recent_ext_filings[row["entity_id"]].append(row)

    # PIT 공급계약 원장(전체 공급사 대상) 및 자본조달 조건 인덱싱 → 연결 사건의 경제적 영향력 정량화
    supply_orders_by_rcept: dict[str, dict[str, Any]] = {}
    for od in data.supply_orders:
        rno = str(od.get("rcept_no") or "")
        df = _as_date(od.get("disclosed_from"))
        reported = all_receipt_days.get(rno) or _receipt_day(rno)
        if not rno or df is None or df > as_of or (reported and reported > as_of):
            continue
        supply_orders_by_rcept[rno] = od

    linked_events_map: dict[tuple[str, str, str], dict[str, Any]] = {}
    for target in data.universe:
        t_name = market_by_id[target]["name"] or target
        target_rev = (
            latest_annual_rev_eok[target][1]
            if target in latest_annual_rev_eok
            else latest_ann_rev_fallback_eok.get(target)
        )
        target_eq = latest_equity_eok.get(target)
        for link in neighbors.get(target, []):
            nb_id = link.source
            if nb_id == target:
                continue
            nb_filings = recent_ext_filings.get(nb_id, [])
            if not nb_filings:
                continue
            nb_name, _ = _entity_label(data, nb_id, latest_identities)
            for fl in nb_filings:
                # 지주사·모회사가 타 자회사 공시를 단순 전달하는 중복 공시는 연결 원공시에서 제외
                compact_title = fl["title"].replace(" ", "")
                if "자회사의주요경영사항" in compact_title or "종속회사의주요경영사항" in compact_title:
                    continue
                inferred_code, is_corr = classify_report_nm(fl["title"])
                ev_code = event_code_by_rcept.get(fl["receipt"])
                if ev_code is None and not is_corr and inferred_code:
                    ev_code = inferred_code
                sig = _classify_signal(ev_code or inferred_code, fl["title"])
                od = supply_orders_by_rcept.get(fl["receipt"])
                if od is not None and str(od.get("supplier_entity_id") or "") != nb_id:
                    od = None
                # 원문 공급계약 원장에서 해지(END)와 음(-)의 계약 변경액이 확인된 경우 RISK로 반영
                if od is not None and od.get("change") == "END" and (od.get("change_amount_krw") or 0) < 0:
                    sig = "RISK"
                if link.adverse_only and sig != "RISK":
                    continue
                rel_tag, edge_ev = link.label, link.receipts
                eff_stake = link.effective_stake_pct
                rel_control = link.control_status
                rel_bv = link.book_value_krw
                rel_ni = link.investee_net_income_krw
                event_day = fl["published_on"]
                if event_day < link.available_from:
                    # shortcut: restore prior equity disclosures only, expand when other relations need version history.
                    historical = []
                    for pair in link.equity_path:
                        eligible = [(known, h) for known, h in holding_history[pair]
                                    if known <= event_day and (h.valid_to is None or h.valid_to >= event_day)]
                        old = max(eligible, key=lambda row: (row[0], row[1].valid_from, row[1].rcept_no), default=None)
                        if old is not None and old[1].stake_pct >= 20:
                            historical.append(old[1])
                    if not historical or len(historical) != len(link.equity_path):
                        continue
                    edge_ev = tuple(h.rcept_no for h in historical)
                    if len(historical) == 1:
                        prefix = rel_tag.split(" 지분")[0]
                        rel_tag = f"{prefix} 지분 {historical[0].stake_pct:g}%"
                        eff_stake = historical[0].stake_pct
                        rel_control = "CONFIRMED_CONTROL" if historical[0].control_status == "CONFIRMED_CONTROL" else "EQUITY_ONLY"
                        if prefix == "피출자사":
                            rel_bv = historical[0].book_value_krw
                            rel_ni = historical[0].investee_net_income_krw
                        else:
                            rel_bv, rel_ni = None, None
                    else:
                        stakes = "→".join(f"{h.stake_pct:g}%" for h in historical)
                        rel_tag = f"{rel_tag.split('(')[0]}(공시 당시 지분 {stakes})"
                        eff_stake = round(historical[0].stake_pct * historical[1].stake_pct / 100.0, 2)
                        rel_control = "CONFIRMED_CONTROL" if all(h.control_status == "CONFIRMED_CONTROL" for h in historical) else "EQUITY_ONLY"
                        rel_bv, rel_ni = None, None

                impact: dict[str, Any] = {}
                target_holds_source = rel_tag.startswith(("피출자사", "2홉 간접출자"))
                if od is not None:
                    chg_type = str(od.get("change") or ("AMEND" if is_corr else "NEW"))
                    amt_krw = od.get("amount_krw")
                    chg_krw = od.get("change_amount_krw")
                    if chg_type == "NEW" and chg_krw is None and amt_krw is not None:
                        signed_chg_krw: int | None = int(amt_krw)
                    elif chg_krw is not None:
                        signed_chg_krw = int(chg_krw)
                    else:
                        signed_chg_krw = None
                    impact["contract_change_type"] = chg_type
                    if amt_krw is not None:
                        impact["contract_amount_eok"] = _eok(amt_krw)
                    if signed_chg_krw is not None:
                        chg_eok = _eok(signed_chg_krw)
                        impact["contract_change_eok"] = chg_eok
                        weight = (
                            (eff_stake / 100.0) if (target_holds_source and eff_stake is not None)
                            else (1.0 if rel_tag.startswith("공급계약") else None)
                        )
                        if weight is not None and chg_eok is not None:
                            attr_chg = round((signed_chg_krw / 100_000_000) * weight, 1)
                            impact["attributable_change_eok"] = attr_chg
                            vf, vt = _as_date(od.get("valid_from")), _as_date(od.get("valid_to"))
                            years = max(1.0, (vt - vf).days / 365.0) if (vf and vt and vt > vf) else 1.0
                            ann_attr_chg = round(attr_chg / years, 1)
                            impact["annualized_attributable_change_eok"] = ann_attr_chg
                            if target_rev and target_rev > 0:
                                impact["impact_to_target_rev_pct"] = round(attr_chg / target_rev * 100.0, 2)
                                impact["annualized_impact_to_target_rev_pct"] = round(ann_attr_chg / target_rev * 100.0, 2)
                ft = data.financing_terms.get(fl["receipt"])
                if isinstance(ft, dict):
                    if ft.get("issue_amount_eok") is not None:
                        impact["issue_amount_eok"] = round(float(ft["issue_amount_eok"]), 1)
                        if target_holds_source and eff_stake is not None:
                            impact["attributable_issue_eok"] = round(float(ft["issue_amount_eok"]) * eff_stake / 100.0, 1)
                    if ft.get("dilution_pct") is not None:
                        impact["dilution_pct"] = round(float(ft["dilution_pct"]), 2)
                    if ft.get("issue_method"):
                        impact["issue_method"] = str(ft["issue_method"])
                if target_holds_source and rel_bv is not None:
                    bv_eok = _eok(rel_bv)
                    impact["equity_book_value_eok"] = bv_eok
                    if target_eq and target_eq > 0 and bv_eok is not None:
                        impact["equity_exposure_to_target_equity_pct"] = round(bv_eok / target_eq * 100.0, 2)
                    if isinstance(ft, dict) and ft.get("dilution_pct") is not None and bv_eok is not None:
                        impact["book_value_at_dilution_risk_eok"] = round(bv_eok * float(ft["dilution_pct"]) / 100.0, 1)
                if target_holds_source and rel_ni is not None and eff_stake is not None:
                    impact["attributable_net_income_eok"] = round((rel_ni / 100_000_000) * eff_stake / 100.0, 1)
                if link.credit_amount_krw is not None:
                    impact["credit_exposure_eok"] = _eok(link.credit_amount_krw)
                if link.credit_equity_ratio_pct is not None:
                    impact["credit_equity_ratio_pct"] = round(float(link.credit_equity_ratio_pct), 2)

                stem = _AMEND_PREFIX_RE.sub("", fl["title"]).strip()[:24]
                dedup_token = fl["receipt"] if (ev_code == "MAJOR_CONTRACT" and not is_corr) else (ev_code or inferred_code or stem)
                dedup_key = (target, nb_id, dedup_token)
                cand: dict[str, Any] = {
                    "target_entity_id": target,
                    "target_name": t_name,
                    "source_entity_id": nb_id,
                    "source_name": nb_name or fl.get("company_name") or nb_id,
                    "relation": rel_tag,
                    "control_status": rel_control,
                    "signal": sig,
                    "date": fl["published_on"].isoformat(),
                    "event_code": ev_code,
                    "is_correction": is_corr,
                    "title": fl["title"],
                    "receipt": fl["receipt"],
                    "edge_evidence": list(edge_ev),
                }
                if eff_stake is not None:
                    cand["effective_stake_pct"] = eff_stake
                if impact:
                    cand["economic_impact"] = impact
                prev_ev = linked_events_map.get(dedup_key)
                if prev_ev is None or (cand["date"], cand["receipt"]) > (prev_ev["date"], prev_ev["receipt"]):
                    linked_events_map[dedup_key] = cand

    all_linked = list(linked_events_map.values())
    def _materiality_score(r: dict[str, Any]) -> float:
        imp = r.get("economic_impact") or {}
        return max(
            abs(float(imp.get("impact_to_target_rev_pct") or 0.0)),
            abs(float(imp.get("equity_exposure_to_target_equity_pct") or 0.0)),
            abs(float(imp.get("credit_equity_ratio_pct") or 0.0)),
            abs(float(imp.get("dilution_pct") or 0.0)),
        )

    def _le_sort_key(r: dict[str, Any]) -> tuple:
        is_direct = "2홉" not in r["relation"]
        mat = _materiality_score(r)
        return (
            is_direct,
            mat >= 1.0,
            round(mat, 2),
            r["source_entity_id"] not in universe,
            r["event_code"] is not None,
            not r.get("is_correction", False),
            r["date"],
            r["receipt"],
        )
    risk_le = sorted([r for r in all_linked if r["signal"] == "RISK"], key=_le_sort_key, reverse=True)
    pos_le = sorted([r for r in all_linked if r["signal"] == "POSITIVE"], key=_le_sort_key, reverse=True)
    neu_le = sorted([r for r in all_linked if r["signal"] == "NEUTRAL"], key=_le_sort_key, reverse=True)
    # RISK 15건 + POSITIVE 15건 균형 정선 (잔여 슬롯은 다른 축으로 보충, 총 30건)
    linked_events = risk_le[:15] + pos_le[:15]
    if len(linked_events) < 30:
        used = {(r["target_entity_id"], r["receipt"]) for r in linked_events}
        for pool in (risk_le[15:], pos_le[15:], neu_le):
            for r in pool:
                if len(linked_events) >= 30:
                    break
                if (r["target_entity_id"], r["receipt"]) not in used:
                    used.add((r["target_entity_id"], r["receipt"]))
                    linked_events.append(r)

    linked_pos_by_target: dict[str, int] = defaultdict(int)
    linked_risk_by_target: dict[str, int] = defaultdict(int)
    for le in all_linked:
        if le["signal"] == "RISK":
            linked_risk_by_target[le["target_entity_id"]] += 1
        elif le["signal"] == "POSITIVE":
            linked_pos_by_target[le["target_entity_id"]] += 1

    # 종목별 핵심 온톨로지 집계 요약 (전 50종목 균형 커버: 업종/계열사 상대강도 + 연매출 대비 실질 수주 + 중대 우발채무)
    order_window = as_of - timedelta(days=90)
    fresh_order_window = as_of - timedelta(days=30)
    orders_by_sup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    revisions_by_sup: dict[str, list[dict[str, Any]]] = defaultdict(list)
    filing_titles = {r["receipt"]: r["title"] for r in filings}
    for od in data.supply_orders:
        sup_id = str(od.get("supplier_entity_id") or "")
        if sup_id not in universe:
            continue
        df = _as_date(od.get("disclosed_from"))
        receipt = str(od.get("rcept_no") or "")
        reported = all_receipt_days.get(receipt) or _receipt_day(receipt)
        if df is None or not order_window <= df <= as_of or (reported and reported > as_of):
            continue
        change = od.get("change")
        if change is None:
            # Older ledgers lack a change type. Corrections cannot create new orders.
            title = filing_titles.get(receipt, "")
            key = str(od.get("contract_key") or receipt)
            revision = (len(key) == 14 and key.isdigit() and key != receipt) or any(
                word in title for word in ("정정", "첨부추가", "해지", "철회", "취소")
            )
            change = "AMEND" if revision else "NEW"
        if change == "NEW":
            orders_by_sup[sup_id].append(od)
        else:
            revisions_by_sup[sup_id].append(od)

    credit_sum_eok: dict[str, float] = defaultdict(float)
    credit_eq_pct: dict[str, float] = defaultdict(float)
    sub_credit_eq_pct: dict[str, float] = defaultdict(float)
    ext_credit_eq_pct: dict[str, float] = defaultdict(float)
    unknown_credit_eq_pct: dict[str, float] = defaultdict(float)
    controlling_pairs = {
        (h.holder_entity_id, h.target_entity_id)
        for _, h in verified_holdings if h.stake_pct >= 50.0
    } | set(confirmed_control)
    for kind in ("debt_guarantees", "money_loans"):
        for f in by_type[kind]:
            prov = f["from"]
            cp = f["to"]
            if prov in universe:
                if f.get("amount_krw"):
                    credit_sum_eok[prov] += float(f["amount_krw"]) / 100_000_000
                eq_p = float(f.get("equity_ratio_pct") or 0.0)
                if eq_p > 0:
                    credit_eq_pct[prov] += eq_p
                    relation = re.sub(r"\s+", "", str(f.get("counterparty_relation") or ""))
                    if relation in {"관계없음", "관계없슴", "해당사항없음", "해당없음", "제3자", "타인", "비계열회사"}:
                        ext_credit_eq_pct[prov] += eq_p
                    elif relation in {"자회사", "종속회사", "손자회사", "해외자회사", "해외종속회사", "국내자회사"} or (prov, cp) in controlling_pairs:
                        sub_credit_eq_pct[prov] += eq_p
                    else:
                        unknown_credit_eq_pct[prov] += eq_p

    company_summaries: list[dict[str, Any]] = []
    for entity in data.universe:
        ord_list = orders_by_sup.get(entity, [])
        c_eok = round(credit_sum_eok.get(entity, 0.0), 1)
        c_pct = round(credit_eq_pct.get(entity, 0.0), 2)
        sub_c_pct = round(sub_credit_eq_pct.get(entity, 0.0), 2)
        ext_c_pct = round(ext_credit_eq_pct.get(entity, 0.0), 2)
        pos_cnt = linked_pos_by_target.get(entity, 0)
        risk_cnt = linked_risk_by_target.get(entity, 0)

        aff_rets = [
            float(market_by_id[nb]["return_1m_pct"])
            for nb in listed_peers.get(entity, ())
            if nb in market_by_id and market_by_id[nb].get("return_1m_pct") is not None
        ]
        aff_avg = round(sum(aff_rets) / len(aff_rets), 2) if aff_rets else None

        summary: dict[str, Any] = {
            "entity_id": entity,
            "name": market_by_id[entity]["name"],
            "industry_name": (industries[entity].get("industry_name") if entity in industries else None),
            "sector_peer_1m_ret_pct": sector_peer_map.get(entity),
            "rel_vs_sector_1m_pct": rel_sector_map.get(entity),
        }
        if aff_avg is not None:
            summary["affiliate_peer_1m_ret_pct"] = aff_avg
            summary["affiliate_peers_count"] = len(aff_rets)
        if risk_cnt > 0:
            summary["linked_risk_events"] = risk_cnt
        if pos_cnt > 0:
            summary["linked_positive_events"] = pos_cnt
        if c_pct > 0 or c_eok > 0:
            summary["active_credit_exposure_eok"] = c_eok
            summary["active_credit_equity_ratio_sum_pct"] = c_pct
            summary["external_credit_eq_pct"] = ext_c_pct
            summary["subsidiary_credit_eq_pct"] = sub_c_pct
            summary["unclassified_credit_eq_pct"] = round(unknown_credit_eq_pct.get(entity, 0.0), 2)
        if ord_list:
            total_ord_eok = round(sum(float(x.get("amount_krw") or 0) for x in ord_list) / 100_000_000, 1)
            fresh_30d_eok = round(
                sum(
                    float(x.get("amount_krw") or 0)
                    for x in ord_list
                    if (_as_date(x.get("disclosed_from")) or date.min) >= fresh_order_window
                ) / 100_000_000,
                1,
            )
            ann_rev = (latest_annual_rev_eok[entity][1] if entity in latest_annual_rev_eok else latest_ann_rev_fallback_eok.get(entity))
            ord_rev_pct = round(total_ord_eok / ann_rev * 100.0, 1) if (ann_rev and ann_rev > 0) else None
            # 연매출 대비 10% 미만 소규모 수주는 서사 착시 방지를 위해 요약 제외 (매출 미확보 시만 유지)
            is_material = (ord_rev_pct is None) or (ord_rev_pct >= 10.0)
            if is_material:
                ord_sorted = sorted(ord_list, key=lambda x: float(x.get("amount_krw") or 0), reverse=True)
                ord_obj: dict[str, Any] = {
                    "count": len(ord_list),
                    "total_eok": total_ord_eok,
                    "fresh_30d_eok": fresh_30d_eok,
                    "evidence": list(dict.fromkeys(str(x["rcept_no"]) for x in ord_sorted[:3] if x.get("rcept_no"))),
                }
                if ord_rev_pct is not None:
                    ord_obj["orders_to_annual_rev_pct"] = ord_rev_pct
                summary["recent_3m_supply_orders"] = ord_obj
        revisions = revisions_by_sup.get(entity, [])
        if revisions:
            deltas = [x["change_amount_krw"] for x in revisions if x.get("change_amount_krw") is not None]
            summary["recent_3m_supply_revisions"] = {
                "count": len(revisions), "unpriced_count": len(revisions) - len(deltas),
                "net_change_eok": _eok(sum(deltas)) if deltas else None,
                "evidence": list(dict.fromkeys(str(x["rcept_no"]) for x in revisions if x.get("rcept_no"))),
            }
        company_summaries.append(summary)

    decision["ontology"] = {
        **relationship_summary,
        "industry": industry_rows,
        "linked_events": linked_events,
        "company_summaries": company_summaries,
    }
    return decision


def build_candidate_ontology_dossier(
    full_ontology_payload: dict[str, Any], candidate_ids: list[str],
) -> dict[str, Any]:
    """2단계 온톨로지 리랭커용 초경량 후보별 기업관계 도시에(~10~15KB, PIT 누수 0%)."""
    cand_set = set(candidate_ids)
    rank_idx = {eid: idx + 1 for idx, eid in enumerate(candidate_ids)}
    m_map = {row["entity_id"]: row for row in full_ontology_payload.get("market") or ()}
    f_map = {row["entity_id"]: row for row in full_ontology_payload.get("financials") or ()}
    onto = full_ontology_payload.get("ontology") or {}
    cs_map = {row["entity_id"]: row for row in onto.get("company_summaries") or ()}

    candidates: list[dict[str, Any]] = []
    for eid in candidate_ids:
        if eid not in m_map:
            continue
        item: dict[str, Any] = {
            "base_rank": rank_idx[eid],
            "entity_id": eid,
            "market": m_map[eid],
        }
        if eid in f_map:
            item["financials"] = f_map[eid]
        if eid in cs_map:
            item["ontology_summary"] = cs_map[eid]
        candidates.append(item)

    filtered_rels: dict[str, list[dict[str, Any]]] = {}
    for kind in RELATIONS:
        facts = [
            f for f in (onto.get(kind) or {}).get("facts") or ()
            if f.get("from") in cand_set or f.get("to") in cand_set
        ]
        if facts:
            filtered_rels[kind] = facts

    filtered_linked = [
        le for le in onto.get("linked_events") or ()
        if le.get("target_entity_id") in cand_set
    ]
    return {
        "as_of": full_ontology_payload["as_of"],
        "benchmark_context": full_ontology_payload.get("benchmark_context"),
        "target_stock_count": full_ontology_payload.get("target_stock_count"),
        "base_candidates": candidates,
        "candidate_relations": filtered_rels,
        "candidate_linked_events": filtered_linked,
    }


def known_evidence(payload: dict, entity_id: str | None = None) -> set[str]:
    known = {row["evidence"] for row in payload.get("market", ())
             if entity_id is None or row["evidence"] == f"PRICE:{entity_id}"}
    known.update(row["receipt"] for row in payload.get("recent_disclosures", ())
                 if entity_id is None or row.get("entity_id") == entity_id)
    for fin in payload.get("financials") or []:
        if fin.get("receipt") and (entity_id is None or fin.get("entity_id") == entity_id):
            known.add(fin["receipt"])
    onto = payload.get("ontology") or {}
    for kind in onto.values():
        if isinstance(kind, dict) and "facts" in kind:
            for fact in kind["facts"]:
                if entity_id is None or entity_id in (fact.get("from"), fact.get("to")):
                    known.update(fact["evidence"])
    for le in onto.get("linked_events") or []:
        if entity_id is not None and entity_id != le.get("target_entity_id"):
            continue
        if le.get("receipt"):
            known.add(le["receipt"])
        known.update(le.get("edge_evidence") or [])
    for cs in onto.get("company_summaries") or []:
        if entity_id is not None and entity_id != cs.get("entity_id"):
            continue
        for key in ("recent_3m_supply_orders", "recent_3m_supply_revisions"):
            known.update((cs.get(key) or {}).get("evidence") or [])
    return known
