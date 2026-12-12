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

from ontology.validator import (
    CollateralContractNode,
    CreditContractNode,
    DisclosureEventNode,
    EquityHoldingNode,
    ExecutiveTenureEdge,
    SupplyContractNode,
)
from src.core.repository import LocalFileRepository
from src.ingestion.opendart import classify_report_nm
from src.lake.parsers.credit import induty_code_to_name
from src.lake.parsers.disclosures import _parse_optional_int, classify_investment_control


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
    entity_directory: dict[str, dict[str, Any]] = field(default_factory=dict)
    events: list[DisclosureEventNode] = field(default_factory=list)
    supply_orders: list[dict[str, Any]] = field(default_factory=list)
    financing_terms: dict[str, dict[str, Any]] = field(default_factory=dict)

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


def _enrich_holdings_from_bronze(
    holdings: list[EquityHoldingNode], bronze_dir: Path,
) -> list[EquityHoldingNode]:
    """Attach control purpose, stock kind, and KRW book/earnings exposure from Bronze Parquet without mutating Gold JSON."""
    if not holdings or all(
        h.control_status is not None and (not h.holding_id.startswith("OTRCPR-") or h.book_value_krw is not None)
        for h in holdings
    ):
        return holdings

    otrcpr_map: dict[str, dict[str, Any]] = {}
    otrcpr_path = bronze_dir / "otrcpr.parquet"
    if otrcpr_path.exists():
        cols = [
            "rcept_no", "invstmnt_purps", "trmend_blce_acntbk_amount",
            "recent_bsns_year_fnnr_sttus_tot_assets", "recent_bsns_year_fnnr_sttus_thstrm_ntpf",
        ]
        df_o = pd.read_parquet(otrcpr_path)
        avail = [c for c in cols if c in df_o.columns]
        for idx, row in enumerate(df_o[avail].to_dict("records")):
            rno = _text(row.get("rcept_no"))
            if rno:
                otrcpr_map[f"OTRCPR-{rno}-{idx}"] = row

    hyslr_map: dict[str, str] = {}
    hyslr_path = bronze_dir / "hyslr.parquet"
    if hyslr_path.exists():
        df_h = pd.read_parquet(hyslr_path)
        if "rcept_no" in df_h.columns and "stock_knd" in df_h.columns:
            for idx, row in enumerate(df_h[["rcept_no", "stock_knd"]].to_dict("records")):
                rno = _text(row.get("rcept_no"))
                sk = _text(row.get("stock_knd"))
                if rno and sk and sk not in ("-", "N/A", "None"):
                    hyslr_map[f"HYSLR-{rno}-{idx}"] = sk

    enriched: list[EquityHoldingNode] = []
    for h in holdings:
        updates: dict[str, Any] = {}
        o_row = otrcpr_map.get(h.holding_id)
        if o_row is not None:
            purp = " ".join(_text(o_row.get("invstmnt_purps")).split())
            purp = purp if purp and purp not in ("-", "N/A", "None") else None
            c_status, c_ev = classify_investment_control(purp)
            if h.investment_purpose is None and purp:
                updates["investment_purpose"] = purp
            if h.control_status is None:
                updates["control_status"] = c_status
            if h.control_evidence is None and c_ev:
                updates["control_evidence"] = c_ev
            if h.book_value_krw is None:
                updates["book_value_krw"] = _parse_optional_int(o_row.get("trmend_blce_acntbk_amount"))
            if h.investee_total_assets_krw is None:
                updates["investee_total_assets_krw"] = _parse_optional_int(
                    o_row.get("recent_bsns_year_fnnr_sttus_tot_assets")
                )
            if h.investee_net_income_krw is None:
                updates["investee_net_income_krw"] = _parse_optional_int(
                    o_row.get("recent_bsns_year_fnnr_sttus_thstrm_ntpf")
                )
        elif h.holding_id in hyslr_map:
            if h.stock_kind is None:
                updates["stock_kind"] = hyslr_map[h.holding_id]
            if h.control_status is None:
                updates["control_status"] = "EQUITY_ONLY"
        enriched.append(h.model_copy(update=updates) if updates else h)
    return enriched


def load_monthly_data(
    data_dir: Path, first_cutoff: date, *, universe_entity_ids: list[str] | None = None,
) -> MonthlyData:
    repo = LocalFileRepository(data_dir / "state")
    companies, _, holdings, tenures, events, gold_prices, benchmark = repo.load_gold()
    company_by_id = {company.entity_id: company for company in companies if company.stock_code}
    entity_directory = {
        e.entity_id: {
            "name": e.entity_name,
            "entity_type": e.entity_type,
            "stock_code": e.stock_code,
            "induty_code": e.induty_code,
            "industry_name": e.industry_name or induty_code_to_name(e.induty_code),
        }
        for e in companies
    }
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
    if "corp_name" in disclosures.columns:
        disclosures = disclosures[disclosures["corp_name"].notna()]
    filings = []
    for row in disclosures.itertuples(index=False):
        receipt = _text(row.rcept_no)
        days = [day for day in (_as_date(row.rcept_dt), _receipt_day(receipt)) if day]
        if not days or not _receipt_day(receipt):
            continue
        filings.append({
            "receipt": receipt, "entity_id": _text(row.corp_code), "published_on": max(days),
            "title": _text(row.report_nm), "company_name": _text(getattr(row, "corp_name", None)),
            "stock_code": _text(getattr(row, "stock_code", None)),
        })
    filings.sort(key=lambda row: (row["published_on"], row["receipt"]))

    # company_overview.parquet 및 gold_entities에서 업종(KSIC 코드 + 한글 업종명) 로드
    # shortcut: OpenDART company.json은 과거 업종 변경 이력을 제공하지 않는 정적 구조 분류
    industries_by_id: dict[str, dict[str, Any]] = {}
    for e in companies:
        if e.induty_code:
            industries_by_id[e.entity_id] = {
                "entity_id": e.entity_id,
                "observed_on": None,
                "induty_code": e.induty_code,
                "industry_name": e.industry_name or induty_code_to_name(e.induty_code),
            }
    profile_path = bronze / "company_overview.parquet"
    if profile_path.exists():
        for row in pd.read_parquet(profile_path).to_dict("records"):
            code = _text(row.get("induty_code"))
            eid = _text(row.get("corp_code"))
            if eid and code:
                industries_by_id[eid] = {
                    "entity_id": eid,
                    "observed_on": None,
                    "induty_code": code,
                    "industry_name": induty_code_to_name(code),
                }
    industries = list(industries_by_id.values())

    index = {
        row.trade_date: Decimal(str(row.close_val))
        for row in benchmark.sort_values("trade_date").itertuples(index=False) if row.index_code == "KOSPI" and row.close_val > 0
    }
    supply_contracts = repo.load_supply_contracts()
    collateral_contracts = repo.load_collateral_contracts()
    for sc in supply_contracts:
        entity_directory.setdefault(sc.supplier.entity_id, {"name": sc.supplier.entity_name, "entity_type": sc.supplier.entity_type, "stock_code": sc.supplier.stock_code})
        entity_directory.setdefault(sc.buyer.entity_id, {"name": sc.buyer.entity_name, "entity_type": sc.buyer.entity_type, "stock_code": sc.buyer.stock_code})
    for cc in collateral_contracts:
        entity_directory.setdefault(cc.provider.entity_id, {"name": cc.provider.entity_name, "entity_type": cc.provider.entity_type, "stock_code": cc.provider.stock_code})
        entity_directory.setdefault(cc.debtor.entity_id, {"name": cc.debtor.entity_name, "entity_type": cc.debtor.entity_type, "stock_code": cc.debtor.stock_code})

    holdings = _enrich_holdings_from_bronze(holdings, bronze)
    financing_terms = repo._read_json("gold_financing_terms.json", {})
    if not isinstance(financing_terms, dict):
        financing_terms = {}
    return MonthlyData(
        universe=universe, quotes=dict(quotes), index=index, filings=filings,
        company_names={entity: company_by_id[entity].entity_name for entity in universe},
        holdings=holdings, tenures=tenures, credit=repo.load_contracts(), supply=supply_contracts,
        collateral=collateral_contracts, industries=industries,
        financials=repo.load_financials(), entity_directory=entity_directory,
        events=events, supply_orders=repo.load_supply_orders(),
        financing_terms=financing_terms,
    )


def _market_features(
    data: MonthlyData, entity: str, as_of: date, market_day: date, kospi_1m_ret: float | None = None,
) -> dict[str, Any]:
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
                daily.append(rate / 100 if rate is not None else float(row.close / quotes[i - 1].close - 1))
        out[f"return_{months}m_pct"] = round((prod(1 + ret for ret in daily) - 1) * 100, 4) if daily else None
        out[f"vol_{months}m_annualized_pct"] = round(stdev(daily) * sqrt(252) * 100, 4) if len(daily) > 1 else None
    # 추세·낙폭·시장상대강도 (수정주가 비율 사용: 분할/권리락 왜곡 방지 및 미래 배율 상쇄로 PIT 무결)
    if latest and end >= 2:
        px_adj = float(latest.close)
        if end >= 20:
            ma20 = sum(float(q.close) for q in quotes[end - 20 : end]) / 20.0
            out["ma20_gap_pct"] = round((px_adj / ma20 - 1) * 100, 2) if ma20 > 0 else None
        if end >= 60:
            ma60 = sum(float(q.close) for q in quotes[end - 60 : end]) / 60.0
            out["ma60_gap_pct"] = round((px_adj / ma60 - 1) * 100, 2) if ma60 > 0 else None
        w3m = (pd.Timestamp(as_of) - pd.DateOffset(months=3)).date()
        s3m = bisect_right(quotes, w3m, key=lambda quote: quote.day)
        win3 = quotes[max(0, s3m - 1) : end]
        if len(win3) >= 2:
            hi3 = max(float(q.close) for q in win3)
            out["drawdown_from_3m_high_pct"] = round((px_adj / hi3 - 1) * 100, 2) if hi3 > 0 else None
    if out.get("return_1m_pct") is not None and kospi_1m_ret is not None:
        out["rel_1m_vs_kospi_pct"] = round(float(out["return_1m_pct"]) - float(kospi_1m_ret), 2)
    return out


def _eok(val: Any) -> float | None:
    return round(float(val) / 100_000_000, 1) if val is not None else None


def _benchmark_context(index: dict[date, Decimal], as_of: date) -> dict[str, Any]:
    days = sorted(day for day in index if day <= as_of)
    if not days:
        return {}
    latest_day = days[-1]
    latest_val = float(index[latest_day])
    out: dict[str, Any] = {"kospi_date": latest_day.isoformat(), "kospi_close": round(latest_val, 2)}
    for months in (1, 3):
        watch_start = (pd.Timestamp(as_of) - pd.DateOffset(months=months)).date()
        start_idx = bisect_right(days, watch_start)
        if start_idx > 0 and latest_day >= watch_start:
            base_val = float(index[days[start_idx - 1]])
            out[f"kospi_return_{months}m_pct"] = round((latest_val / base_val - 1) * 100, 2) if base_val > 0 else None
        else:
            out[f"kospi_return_{months}m_pct"] = None
    recent_days = days[-21:]
    if len(recent_days) >= 3:
        rets = [float(index[recent_days[i]] / index[recent_days[i - 1]] - 1) for i in range(1, len(recent_days))]
        out["kospi_vol_20d_annualized_pct"] = round(stdev(rets) * sqrt(252) * 100, 2) if len(rets) > 1 else None
    return out
