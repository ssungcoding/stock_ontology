from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import date, timedelta
from decimal import Decimal
from math import prod, sqrt
from pathlib import Path
from statistics import stdev
from typing import Any

import pandas as pd

from ontology.validator import CollateralContractNode, CreditContractNode, EquityHoldingNode, ExecutiveTenureEdge, SupplyContractNode
from src.db_repo import LocalFileRepository

RELATIONS = ("equity", "shared_executives", "debt_guarantees", "money_loans", "supply", "collateral")


@dataclass(frozen=True)
class Quote:
    day: date
    close: Decimal
    raw_close: Decimal
    tradable: bool
    return_pct: float | None = None


@dataclass
class MonthlyData:
    universe: tuple[str, ...]
    quotes: dict[str, list[Quote]]
    index: dict[date, Decimal]
    company_names: dict[str, str]
    filings: list[dict[str, Any]] = field(default_factory=list)
    holdings: list[EquityHoldingNode] = field(default_factory=list)
    tenures: list[ExecutiveTenureEdge] = field(default_factory=list)
    credit: list[CreditContractNode] = field(default_factory=list)
    supply: list[SupplyContractNode] = field(default_factory=list)
    collateral: list[CollateralContractNode] = field(default_factory=list)
    industries: list[dict[str, Any]] = field(default_factory=list)
    financials: list[dict[str, Any]] = field(default_factory=list)

    def latest(self, entity_id: str, day: date) -> Quote | None:
        prices = self.quotes.get(entity_id, [])
        offset = bisect_right(prices, day, key=lambda quote: quote.day)
        return prices[offset - 1] if offset else None

    def prices_on(self, day: date) -> dict[str, Quote]:
        return {
            entity: quote for entity in self.universe
            if (quote := self.latest(entity, day)) is not None
        }

    def historical_filings(self, as_of: date) -> list[dict[str, Any]]:
        return [row for row in self.filings if row["published_on"] <= as_of]


def _as_date(value: Any) -> date | None:
    if pd.isna(value):
        return None
    try:
        return date.fromisoformat(str(value)[:10])
    except ValueError:
        return None


def _receipt_day(receipt: str) -> date | None:
    return _as_date(receipt[:8]) if len(receipt) == 14 and receipt.isdigit() else None


def _text(value: Any) -> str:
    return str(value).strip() if pd.notna(value) else ""


def load_monthly_data(
    data_dir: Path, first_cutoff: date, *, universe_entity_ids: list[str] | None = None,
) -> MonthlyData:
    repo = LocalFileRepository(data_dir / "state")
    companies, _, holdings, tenures, _, gold_prices, benchmark = repo.load_gold()
    company_by_id = {company.entity_id: company for company in companies if company.stock_code}
    priced_ids = set(gold_prices.loc[gold_prices.trade_date <= first_cutoff, "entity_id"]) & company_by_id.keys()
    if universe_entity_ids is not None:
        requested = set(universe_entity_ids)
        universe = tuple(sorted(requested & priced_ids))
        if not universe:
            raise ValueError(f"지정된 유니버스({len(requested)}개) 중 초기 컷오프({first_cutoff}) 시세가 있는 종목이 없습니다.")
    else:
        universe = tuple(sorted(priced_ids))
        if not universe:
            raise ValueError(f"초기 컷오프({first_cutoff}) 기준 시세가 있는 상장사가 없습니다.")

    by_stock = {company_by_id[entity].stock_code: entity for entity in universe}
    raw_prices = pd.read_parquet(data_dir / "bronze" / "fsc" / "stock_prices.parquet", columns=["srtnCd", "basDt", "fltRt"])
    official_returns: dict[tuple[str, date], float] = {}
    for tick in raw_prices.itertuples(index=False):
        code = _text(tick.srtnCd).removeprefix("A").zfill(6)
        day = _as_date(tick.basDt)
        entity = by_stock.get(code)
        if entity and day:
            try:
                rate = float(tick.fltRt)
            except (TypeError, ValueError):
                continue
            if -100 < rate < 1000:
                official_returns[entity, day] = rate

    quotes: dict[str, list[Quote]] = defaultdict(list)
    personal_prices = gold_prices[gold_prices.entity_id.isin(universe)].sort_values(["entity_id", "trade_date"])
    for row in personal_prices.drop_duplicates(["entity_id", "trade_date"], keep="last").itertuples(index=False):
        if row.adj_close > 0 and row.raw_close > 0:
            quotes[row.entity_id].append(Quote(
                row.trade_date, Decimal(str(row.adj_close)), Decimal(str(row.raw_close)), bool(row.is_tradable),
                official_returns.get((row.entity_id, row.trade_date)),
            ))

    bronze = data_dir / "bronze" / "opendart"
    disclosures = pd.read_parquet(bronze / "disclosures.parquet")
    filings = []
    for row in disclosures.itertuples(index=False):
        receipt = _text(row.rcept_no)
        days = [day for day in (_as_date(row.rcept_dt), _receipt_day(receipt)) if day]
        if not days or not _receipt_day(receipt):
            continue
        filings.append({
            "receipt": receipt, "entity_id": _text(row.corp_code), "published_on": max(days),
            "title": _text(row.report_nm), "company_name": _text(row.corp_name), "stock_code": _text(row.stock_code),
        })
    filings.sort(key=lambda row: (row["published_on"], row["receipt"]))

    industries = []
    profile_path = bronze / "company_overview.parquet"
    if profile_path.exists():
        for row in pd.read_parquet(profile_path).to_dict("records"):
            observed = _as_date(row.get("observed_on"))
            code = _text(row.get("induty_code"))
            if observed and code:
                industries.append({"entity_id": _text(row["corp_code"]), "observed_on": observed, "induty_code": code})

    index = {
        row.trade_date: Decimal(str(row.close_val))
        for row in benchmark.sort_values("trade_date").itertuples(index=False) if row.index_code == "KOSPI" and row.close_val > 0
    }
    return MonthlyData(
        universe=universe, quotes=dict(quotes), index=index, filings=filings,
        company_names={entity: company_by_id[entity].entity_name for entity in universe},
        holdings=holdings, tenures=tenures, credit=repo.load_contracts(), supply=repo.load_supply_contracts(),
        collateral=repo.load_collateral_contracts(), industries=industries,
        financials=repo.load_financials(),
    )


def _market_features(data: MonthlyData, entity: str, as_of: date, market_day: date) -> dict[str, Any]:
    quotes = data.quotes.get(entity, [])
    end = bisect_right(quotes, as_of, key=lambda quote: quote.day)
    latest = quotes[end - 1] if end else None
    out: dict[str, Any] = {
        "entity_id": entity, "last_close_krw": float(latest.raw_close) if latest else None,
        "price_date": latest.day.isoformat() if latest else None,
        "tradable_at_last_market_close": bool(latest and latest.day == market_day and latest.tradable),
    }
    for months in (1, 3):
        watch_start = (pd.Timestamp(as_of) - pd.DateOffset(months=months)).date()
        start = bisect_right(quotes, watch_start, key=lambda quote: quote.day)
        daily = []
        if start and latest and latest.day >= watch_start:
            for i in range(start, end):
                row = quotes[i]
                rate = row.return_pct
                daily.append(rate / 100 if rate is not None else float(row.raw_close / quotes[i - 1].raw_close - 1))
        out[f"return_{months}m_pct"] = round((prod(1 + ret for ret in daily) - 1) * 100, 4) if daily else None
        out[f"vol_{months}m_annualized_pct"] = round(stdev(daily) * sqrt(252) * 100, 4) if len(daily) > 1 else None
    return out


def _eok(val: Any) -> float | None:
    return round(float(val) / 100_000_000, 1) if val is not None else None


def build_decision_input(
    data: MonthlyData, as_of: date, portfolio: dict[str, Any], *,
    with_ontology: bool, initial_decision: bool, fee_pct: float,
    include_financials: bool = False, position_cap_pct: float = 30.0,
) -> dict[str, Any]:
    universe = set(data.universe)
    filings = data.historical_filings(as_of)
    all_receipt_days = {filing["receipt"]: filing["published_on"] for filing in data.filings}
    latest_identities = {row["entity_id"]: row for row in filings if row["company_name"]}
    window_start = (pd.Timestamp(as_of + timedelta(days=1)) - pd.DateOffset(months=1)).date()
    market_day = max(day for day in data.index if day <= as_of)

    market = []
    for entity in data.universe:
        identity = latest_identities.get(entity, {})
        market.append({
            **_market_features(data, entity, as_of, market_day),
            "name": identity.get("company_name") or data.company_names.get(entity),
            "stock_code": identity.get("stock_code") or None,
            "evidence": f"PRICE:{entity}",
        })
    decision: dict[str, Any] = {
        "as_of": as_of.isoformat(),
        "initial_decision": initial_decision, "fee_per_side_pct": fee_pct,
        "single_stock_limit_pct": position_cap_pct,
        "market": market, "portfolio": portfolio,
        "recent_disclosures": [
            {"entity_id": row["entity_id"], "date": row["published_on"].isoformat(), "receipt": row["receipt"], "title": row["title"]}
            for row in filings if row["entity_id"] in universe and row["published_on"] >= window_start
        ],
    }
    if include_financials and data.financials:
        latest_fin: dict[str, dict[str, Any]] = {}
        for rec in data.financials:
            eid = str(rec.get("entity_id") or "")
            disc = _as_date(rec.get("disclosed_date"))
            if eid not in universe or disc is None or disc > as_of:
                continue
            prev = latest_fin.get(eid)
            if prev is None or (disc, rec.get("bsns_year", 0), rec.get("rcept_no", "")) >= (
                _as_date(prev["disclosed_date"]) or date.min, prev["bsns_year"], prev["receipt"]
            ):
                latest_fin[eid] = {
                    "entity_id": eid,
                    "period": rec.get("period_label"),
                    "bsns_year": rec.get("bsns_year"),
                    "fs_div": rec.get("fs_div"),
                    "disclosed_date": disc.isoformat(),
                    "receipt": rec.get("rcept_no"),
                    "revenue_eok": _eok(rec.get("revenue_krw")),
                    "op_inc_eok": _eok(rec.get("operating_income_krw")),
                    "net_inc_eok": _eok(rec.get("net_income_krw")),
                    "equity_eok": _eok(rec.get("equity_krw")),
                    "debt_ratio_pct": rec.get("debt_ratio_pct"),
                    "op_margin_pct": rec.get("op_margin_pct"),
                }
        decision["financials"] = [latest_fin[eid] for eid in data.universe if eid in latest_fin]
    if not with_ontology:
        return decision

    by_type: dict[str, list[dict[str, Any]]] = {kind: [] for kind in RELATIONS}

    def add(kind: str, left: str, right: str, receipts: tuple[str, ...], known_since: date, **fields: Any) -> None:
        if left == right or (left not in universe and right not in universe):
            return
        proof_dates = [all_receipt_days.get(receipt) or _receipt_day(receipt) for receipt in receipts]
        if any(day is None or day > as_of for day in proof_dates):
            return
        published = max(known_since, *[day for day in proof_dates if day])
        if published <= as_of:
            by_type[kind].append({
                "from": left, "to": right, "published_on": published.isoformat(),
                "evidence": list(dict.fromkeys(receipts)), **fields,
            })

    for holding in data.holdings:
        if holding.valid_from <= as_of and (holding.valid_to is None or as_of <= holding.valid_to):
            add("equity", holding.holder_entity_id, holding.target_entity_id, (holding.rcept_no,),
                holding.valid_from, stake_pct=holding.stake_pct)

    executives: dict[str, dict[str, ExecutiveTenureEdge]] = defaultdict(dict)
    for tenure in data.tenures:
        if tenure.valid_from <= as_of and (tenure.valid_to is None or as_of <= tenure.valid_to):
            executives[tenure.person_key][tenure.entity_id] = tenure
    for tenures in executives.values():
        ids = sorted(tenures)
        for i, src in enumerate(ids):
            for dst in ids[i + 1:]:
                a, b = tenures[src], tenures[dst]
                add("shared_executives", src, dst, (a.rcept_no, b.rcept_no), max(a.valid_from, b.valid_from))

    for c in [*data.credit, *data.collateral]:
        if (
            c.parse_status == "OK" and c.disclosed_from <= as_of
            and (c.disclosed_to is None or as_of <= c.disclosed_to)
            and c.valid_from <= as_of and (c.valid_to is None or as_of <= c.valid_to)
        ):
            kind = {"DEBT_GUARANTEE": "debt_guarantees", "MONEY_LOAN": "money_loans", "COLLATERAL": "collateral"}[c.contract_type]
            add(kind, c.provider_entity_id, c.counterparty_entity_id, (c.rcept_no,), c.disclosed_from,
                amount_krw=c.amount_krw, equity_ratio_pct=c.equity_ratio_pct)
    for c in data.supply:
        if c.active_on(as_of):
            add("supply", c.supplier.entity_id, c.buyer.entity_id, (c.rcept_no,), c.disclosed_from,
                amount_krw=c.amount_krw, item=c.item)

    # Keep the five newest facts of each type per universe company; persist counts for the full eligible graph.
    relationship_summary = {}
    for kind, relations in by_type.items():
        selected: dict[tuple, dict] = {}
        newest = sorted(relations, key=lambda row: (row["published_on"], row["evidence"]), reverse=True)
        counts: dict[str, int] = defaultdict(int)
        for row in newest:
            parties = {row["from"], row["to"]} & universe
            if any(counts[entity] < 5 for entity in parties):
                selected[(row["from"], row["to"], tuple(row["evidence"]))] = row
                for entity in parties:
                    counts[entity] += 1
        relationship_summary[kind] = {"eligible_count": len(relations), "facts": list(selected.values())}

    industries = {
        row["entity_id"]: row for row in sorted(data.industries, key=lambda row: row["observed_on"])
        if row["observed_on"] <= as_of
    }
    decision["ontology"] = {
        **relationship_summary,
        "industry": [
            {"entity_id": entity, "induty_code": industries[entity]["induty_code"],
             "observed_on": industries[entity]["observed_on"].isoformat()}
            if entity in industries else {"entity_id": entity, "induty_code": None}
            for entity in data.universe
        ],
    }
    return decision
