from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from statistics import mean, median
from typing import Any, Literal

from src.core.config import load_settings
from src.strategy.market_data import MonthlyData, _benchmark_context, load_monthly_data
from src.strategy.ontology_context import build_decision_input

MarketRegime = Literal["BULL", "BEAR"]


def market_regime(index: dict[date, Decimal], as_of: date) -> MarketRegime | None:
    """PIT market trend regime using trailing 3-month KOSPI return up to as_of (zero lookahead)."""
    r3 = _benchmark_context(index, as_of).get("kospi_return_3m_pct")
    if r3 is None:
        return None
    return "BULL" if float(r3) >= 0.0 else "BEAR"


def linked_event_families(event: dict) -> list[str]:
    """Return base and quantified economic-impact signal families for a linked event."""
    code = event.get("event_code")
    sig = event.get("signal")
    relation = str(event.get("relation") or "").split(" 지분")[0]
    if relation not in ("피출자사", "출자사") or sig not in ("POSITIVE", "RISK"):
        return []
    impact = event.get("economic_impact") or {}
    families: list[str] = []
    if code:
        families.append(f"{code}:{relation}")
    rev_imp = impact.get("impact_to_target_rev_pct")
    if rev_imp is not None:
        if float(rev_imp) >= 1.0 and code:
            families.append(f"{code}:{relation}:매출노출1%+")
        elif float(rev_imp) <= -1.0:
            families.append(f"CONTRACT_LOSS:{relation}:매출노출1%+")
    eq_exp = impact.get("equity_exposure_to_target_equity_pct")
    if sig == "RISK" and code and eq_exp is not None and float(eq_exp) >= 1.0:
        families.append(f"{code}:{relation}:지분노출1%+")
    return families


def eligible_linked_event_families(
    event: dict,
    *,
    as_of: date,
    originals: dict[str, dict],
    period_start: date | None = None,
    max_age_days: int = 10,
) -> list[str]:
    """Single canonical eligibility check shared identically by historical calibration and live trading."""
    if (
        event.get("signal") not in ("POSITIVE", "RISK")
        or not event.get("edge_evidence")
        or "자회사" in str(event.get("title") or "")
    ):
        return []
    raw_date = event.get("date")
    if not raw_date:
        return []
    try:
        published = date.fromisoformat(str(raw_date)[:10])
    except ValueError:
        return []
    if period_start is not None and published < period_start:
        return []
    if not 0 <= (as_of - published).days <= max_age_days:
        return []
    families = linked_event_families(event)
    if not families:
        return []
    code = event.get("event_code")
    receipt = str(event.get("receipt") or "")
    source = str(event.get("source_entity_id") or "")
    if code == "MAJOR_CONTRACT":
        original = originals.get(receipt)
        if not original or original.get("supplier_entity_id") != source:
            return []
    return families


def filter_verified_linked_events(
    linked_events: list[dict],
    allowed_families: set[str] | list[str] | tuple[str, ...],
    *,
    as_of: date,
    originals: dict[str, dict],
    regime: MarketRegime | None = None,
    regime_allowed: dict[str, list[str]] | None = None,
    max_age_days: int = 10,
) -> list[dict]:
    """Keep only linked events passing BOTH canonical eligibility AND pre-period post-cost validation."""
    base_allowed = set(allowed_families)
    reg_allowed = set((regime_allowed or {}).get(regime or "", ())) if regime else set()
    effective = base_allowed | reg_allowed
    if not effective:
        return []
    kept: list[dict] = []
    for ev in linked_events:
        eligible = eligible_linked_event_families(
            ev, as_of=as_of, originals=originals, max_age_days=max_age_days,
        )
        matched = [fam for fam in eligible if fam in effective]
        if matched:
            item = {**ev, "verified_signal_families": matched}
            if regime and any(fam in reg_allowed for fam in matched):
                item["verified_regime"] = regime
            kept.append(item)
    return kept


def _signals(
    payload: dict, originals: dict[str, dict], as_of: date, period_start: date, next_decision: date,
) -> list[tuple[str, str, str, str, int]]:
    graph = payload["ontology"]
    signals = []
    for event in graph["linked_events"]:
        families = eligible_linked_event_families(
            event, as_of=as_of, originals=originals, period_start=period_start,
        )
        if not families:
            continue
        direction = 1 if event["signal"] == "POSITIVE" else -1
        for family in families:
            signals.append((family, event["target_entity_id"], event["source_entity_id"], event["receipt"], direction))

    for company in graph["company_summaries"]:
        orders = company.get("recent_3m_supply_orders") or {}
        if orders.get("orders_to_annual_rev_pct", 0) < 15 or not orders.get("fresh_30d_eok"):
            continue
        entity = company["entity_id"]
        for receipt in orders["evidence"]:
            original = originals.get(receipt)
            if not original or original["supplier_entity_id"] != entity or not original.get("amount_krw"):
                continue
            disclosed = date.fromisoformat(original["disclosed_from"])
            replaced = original.get("disclosed_to")
            if (disclosed >= period_start and 0 <= (as_of - disclosed).days <= 30
                    and (not replaced or date.fromisoformat(replaced) >= as_of)):
                signals.append(("MAJOR_CONTRACT:자체", entity, entity, receipt, 1))
                start, end = original.get("valid_from"), original.get("valid_to")
                if not start or not end or not orders.get("total_eok"):
                    continue
                first_day, last_day = date.fromisoformat(start), date.fromisoformat(end)
                years = max(1.0, (last_day - first_day).days / 365)
                annualized_ratio = orders["orders_to_annual_rev_pct"] * original["amount_krw"] / (
                    orders["total_eok"] * 100_000_000 * years
                )
                if first_day <= next_decision and last_day >= first_day and last_day > as_of and annualized_ratio >= 15:
                    signals.append(("MAJOR_CONTRACT:자체:개시·연환산충족", entity, entity, receipt, 1))
    return signals


def _summarize_observed(observed: dict[tuple[str, str], list[float]]) -> dict[str, dict[str, Any]]:
    events: dict[str, list[float]] = defaultdict(list)
    for (family, _), effects in observed.items():
        events[family].append(mean(effects))
    return {
        family: {
            "events": len(effects),
            "mean_pct": round(mean(effects), 4),
            "median_pct": round(median(effects), 4),
            "positive_events": sum(effect > 0 for effect in effects),
        }
        for family, effects in sorted(events.items())
    }


def measure(data: MonthlyData, dates: tuple[date, ...], fee_per_side_pct: float) -> dict:
    """Match on trailing momentum within industry before observing the next rebalance close."""
    sessions = sorted(data.index)
    originals = {r["rcept_no"]: r for r in data.supply_orders if r.get("change") == "NEW"}
    observed: dict[tuple[str, str], list[float]] = defaultdict(list)
    seen = set()
    missing_exit = 0
    for due, following in zip(dates, dates[1:]):
        start_i, end_i = bisect_left(sessions, due), bisect_left(sessions, following)
        if start_i >= end_i or end_i >= len(sessions) or sessions[end_i] > dates[-1]:
            continue
        entry, exit_day = sessions[start_i], sessions[end_i]
        as_of = due - timedelta(days=1)
        payload = build_decision_input(data, as_of)
        momentum = {r["entity_id"]: r["return_1m_pct"] for r in payload["market"] if r.get("return_1m_pct") is not None}
        sector = {r["entity_id"]: r["induty_code"][:2] for r in payload["ontology"]["industry"] if r["induty_code"]}
        marks, exit_marks = data.prices_on(entry), data.prices_on(exit_day)
        eligible = {e for e in momentum if e in sector and e in marks and marks[e].day == entry and marks[e].tradable}
        signals = _signals(payload, originals, as_of, dates[0], following)
        affected: dict[str, set[str]] = defaultdict(set)
        for _, target, source, receipt, _ in signals:
            affected[receipt].update((source, target))
        for family, target, _, receipt, direction in signals:
            key = (family, target, receipt)
            if key in seen or target not in eligible:
                continue
            peers = sorted(
                (e for e in eligible - affected[receipt] if sector[e] == sector[target]),
                key=lambda e: (abs(momentum[e] - momentum[target]), e),
            )[:3]
            if not peers:
                continue
            seen.add(key)
            comparison = [target, *peers]
            if any(e not in exit_marks or exit_marks[e].day != exit_day or not exit_marks[e].tradable for e in comparison):
                missing_exit += 1
                continue
            returns = [float(exit_marks[e].close / marks[e].close - 1) * 100 for e in comparison]
            observed[family, receipt].append(direction * (returns[0] - mean(returns[1:])) - 2 * fee_per_side_pct)

    return {
        "families": _summarize_observed(observed),
        "unobservable_exit_pairs": missing_exit,
    }


def measure_by_regime(data: MonthlyData, dates: tuple[date, ...], fee_per_side_pct: float) -> dict[str, Any]:
    """Evaluate peer-matched post-cost signal effects independently for BULL vs BEAR market regimes."""
    sessions = sorted(data.index)
    originals = {r["rcept_no"]: r for r in data.supply_orders if r.get("change") == "NEW"}
    by_regime: dict[str, dict[tuple[str, str], list[float]]] = {"BULL": defaultdict(list), "BEAR": defaultdict(list)}
    rounds_by_regime: dict[str, int] = {"BULL": 0, "BEAR": 0}
    seen: set[tuple[str, str, str, str]] = set()
    missing_exit = 0

    for due, following in zip(dates, dates[1:]):
        start_i, end_i = bisect_left(sessions, due), bisect_left(sessions, following)
        if start_i >= end_i or end_i >= len(sessions) or sessions[end_i] > dates[-1]:
            continue
        entry, exit_day = sessions[start_i], sessions[end_i]
        as_of = due - timedelta(days=1)
        reg = market_regime(data.index, as_of)
        if reg is None:
            continue
        rounds_by_regime[reg] += 1
        payload = build_decision_input(data, as_of)
        momentum = {r["entity_id"]: r["return_1m_pct"] for r in payload["market"] if r.get("return_1m_pct") is not None}
        sector = {r["entity_id"]: r["induty_code"][:2] for r in payload["ontology"]["industry"] if r["induty_code"]}
        marks, exit_marks = data.prices_on(entry), data.prices_on(exit_day)
        eligible = {e for e in momentum if e in sector and e in marks and marks[e].day == entry and marks[e].tradable}
        signals = _signals(payload, originals, as_of, dates[0], following)
        affected: dict[str, set[str]] = defaultdict(set)
        for _, target, source, receipt, _ in signals:
            affected[receipt].update((source, target))
        for family, target, _, receipt, direction in signals:
            key = (reg, family, target, receipt)
            if key in seen or target not in eligible:
                continue
            peers = sorted(
                (e for e in eligible - affected[receipt] if sector[e] == sector[target]),
                key=lambda e: (abs(momentum[e] - momentum[target]), e),
            )[:3]
            if not peers:
                continue
            seen.add(key)
            comparison = [target, *peers]
            if any(e not in exit_marks or exit_marks[e].day != exit_day or not exit_marks[e].tradable for e in comparison):
                missing_exit += 1
                continue
            returns = [float(exit_marks[e].close / marks[e].close - 1) * 100 for e in comparison]
            by_regime[reg][family, receipt].append(direction * (returns[0] - mean(returns[1:])) - 2 * fee_per_side_pct)

    return {
        "BULL": {"decision_rounds": rounds_by_regime["BULL"], "families": _summarize_observed(by_regime["BULL"])},
        "BEAR": {"decision_rounds": rounds_by_regime["BEAR"], "families": _summarize_observed(by_regime["BEAR"])},
        "unobservable_exit_pairs": missing_exit,
    }


def select_families(calibrations: list[dict], min_events: int = 8) -> list[str]:
    if not calibrations:
        return []
    return sorted(
        code for code in calibrations[0]["families"]
        if all((row := period["families"].get(code)) and row["events"] >= min_events
               and row["mean_pct"] > 0 and row["median_pct"] > 0 for period in calibrations)
    )


def calibrate_allowed_families(
    data: MonthlyData,
    cutoff_date: date,
    fee_per_side_pct: float,
    *,
    rebalance_days: list[int] | tuple[int, ...] = (1, 11, 21),
    min_events: int = 8,
    lookback_days: int = 730,
) -> tuple[list[str], list[dict]]:
    """Calibrate signal families on two disjoint historical periods strictly BEFORE cutoff_date."""
    from src.strategy.portfolio_sim import generate_decision_dates

    available = sorted(d for d in data.index if d < cutoff_date)
    if len(available) < 40:
        return [], []
    start = max(available[0], cutoff_date - timedelta(days=lookback_days))
    span_days = (cutoff_date - start).days
    if span_days < 90:
        return [], []
    mid = start + timedelta(days=span_days // 2)
    calibrations = [
        measure(data, generate_decision_dates(start, mid, rebalance_days), fee_per_side_pct),
        measure(data, generate_decision_dates(mid, cutoff_date, rebalance_days), fee_per_side_pct),
    ]
    return select_families(calibrations, min_events=min_events), calibrations


def calibrate_regime_families(
    data: MonthlyData,
    cutoff_date: date,
    fee_per_side_pct: float,
    *,
    rebalance_days: list[int] | tuple[int, ...] = (1, 11, 21),
    min_events: int = 8,
    lookback_days: int = 1825,
) -> tuple[dict[str, list[str]], list[dict]]:
    """Calibrate BULL and BEAR signal families independently across two disjoint pre-periods strictly BEFORE cutoff_date."""
    from src.strategy.portfolio_sim import generate_decision_dates

    available = sorted(d for d in data.index if d < cutoff_date)
    if len(available) < 80:
        return {"BULL": [], "BEAR": []}, []
    # 3개월 KOSPI 추세 산출을 위해 최초 기준일 + 95일 이후부터 시작
    earliest = available[0] + timedelta(days=95)
    start = max(earliest, cutoff_date - timedelta(days=lookback_days))
    span_days = (cutoff_date - start).days
    if span_days < 180:
        return {"BULL": [], "BEAR": []}, []
    mid = start + timedelta(days=span_days // 2)
    calibrations = [
        {
            "period": f"{start.isoformat()}..{mid.isoformat()}",
            **measure_by_regime(data, generate_decision_dates(start, mid, rebalance_days), fee_per_side_pct),
        },
        {
            "period": f"{mid.isoformat()}..{cutoff_date.isoformat()}",
            **measure_by_regime(data, generate_decision_dates(mid, cutoff_date, rebalance_days), fee_per_side_pct),
        },
    ]
    selected: dict[str, list[str]] = {}
    for reg in ("BULL", "BEAR"):
        selected[reg] = select_families([c[reg] for c in calibrations], min_events=min_events)
    return selected, calibrations


def evaluate_regime_validation(
    data: MonthlyData,
    *,
    p1_range: tuple[date, date] = (date(2022, 1, 1), date(2024, 1, 1)),
    p2_range: tuple[date, date] = (date(2024, 1, 1), date(2026, 6, 1)),
    holdout_range: tuple[date, date] = (date(2026, 6, 1), date(2026, 12, 1)),
    fee_per_side_pct: float = 0.25,
    rebalance_days: list[int] | tuple[int, ...] = (1, 11, 21),
    min_events: int = 8,
) -> dict[str, Any]:
    """Run strict 3-period regime-conditional validation (P1 & P2 selection -> Holdout out-of-sample check)."""
    from src.strategy.portfolio_sim import generate_decision_dates

    p1 = measure_by_regime(data, generate_decision_dates(*p1_range, rebalance_days), fee_per_side_pct)
    p2 = measure_by_regime(data, generate_decision_dates(*p2_range, rebalance_days), fee_per_side_pct)
    ho = measure_by_regime(data, generate_decision_dates(*holdout_range, rebalance_days), fee_per_side_pct)

    preperiod_selected: dict[str, list[str]] = {}
    holdout_replicated: dict[str, list[str]] = {}
    for reg in ("BULL", "BEAR"):
        sel = select_families([p1[reg], p2[reg]], min_events=min_events)
        preperiod_selected[reg] = sel
        holdout_replicated[reg] = [
            fam for fam in sel
            if (row := ho[reg]["families"].get(fam))
            and row["events"] >= min_events
            and row["mean_pct"] > 0
            and row["median_pct"] > 0
        ]

    return {
        "regime_definition": "PIT KOSPI trailing 3-month return >= 0% (BULL) vs < 0% (BEAR)",
        "fee_per_side_pct": fee_per_side_pct,
        "rebalance_days": list(rebalance_days),
        "min_events": min_events,
        "periods": {
            "P1": {"range": [p1_range[0].isoformat(), p1_range[1].isoformat()], **p1},
            "P2": {"range": [p2_range[0].isoformat(), p2_range[1].isoformat()], **p2},
            "HOLDOUT": {"range": [holdout_range[0].isoformat(), holdout_range[1].isoformat()], **ho},
        },
        "preperiod_selected_by_regime": preperiod_selected,
        "holdout_replicated_by_regime": holdout_replicated,
    }


if __name__ == "__main__":
    from src.strategy.portfolio_sim import generate_decision_dates

    parser = argparse.ArgumentParser(description="검증 기간 이전에 선별한 관계 신호의 후속 수익을 짝지은 동종 기업으로 검증합니다.")
    parser.add_argument("reference", type=Path)
    parser.add_argument("--by-regime", action="store_true", help="시장 국면(BULL/BEAR)별 독립 검증 수행")
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    settings = load_settings()
    data = load_monthly_data(settings.data_dir, date(2026, 5, 31), universe_entity_ids=reference["universe"])
    fee = reference["fee_per_side_pct"]
    if args.by_regime:
        print(json.dumps(evaluate_regime_validation(data, fee_per_side_pct=fee), ensure_ascii=False, indent=2))
    else:
        date_ranges = [(date(2024, 1, 1), date(2025, 1, 1)), (date(2025, 1, 1), date(2026, 6, 1))]
        calibrations = [measure(data, generate_decision_dates(start, end, [1, 11, 21]), fee) for start, end in date_ranges]
        selected = select_families(calibrations)
        dates = tuple(date.fromisoformat(step["decision_date"]) for step in reference["timeline"])
        holdout = measure(data, dates, fee)
        print(json.dumps({"calibrations": calibrations, "preperiod_selected": selected, "holdout": holdout},
                         ensure_ascii=False, indent=2))
