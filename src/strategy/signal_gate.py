from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from collections import defaultdict
from datetime import date, timedelta
from pathlib import Path
from statistics import mean, median

from src.strategy.market_data import MonthlyData, load_monthly_data
from src.strategy.ontology_context import build_decision_input
from src.strategy.portfolio_sim import generate_decision_dates
from src.core.config import load_settings


def _signals(
    payload: dict, originals: dict[str, dict], as_of: date, period_start: date, next_decision: date,
) -> list[tuple[str, str, str, str, int]]:
    graph = payload["ontology"]
    signals = []
    for event in graph["linked_events"]:
        code = event["event_code"]
        if (not code or event["signal"] not in ("POSITIVE", "RISK") or not event["edge_evidence"]
                or "자회사" in event["title"]):
            continue
        published = date.fromisoformat(event["date"])
        if published < period_start or not 0 <= (as_of - published).days <= 10:
            continue
        relation = event["relation"].split(" 지분")[0]
        if relation not in ("자회사", "모회사"):
            continue
        receipt = event["receipt"]
        source = event["source_entity_id"]
        if code == "MAJOR_CONTRACT":
            original = originals.get(receipt)
            if not original or original["supplier_entity_id"] != source:
                continue
        direction = 1 if event["signal"] == "POSITIVE" else -1
        signals.append((f"{code}:{relation}", event["target_entity_id"], source, receipt, direction))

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
        payload = build_decision_input(
            data, as_of, {}, with_ontology=True, initial_decision=False, fee_pct=fee_per_side_pct,
        )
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

    events: dict[str, list[float]] = defaultdict(list)
    for (family, _), effects in observed.items():
        events[family].append(mean(effects))
    return {
        "families": {family: {"events": len(effects), "mean_pct": round(mean(effects), 4),
                              "median_pct": round(median(effects), 4),
                              "positive_events": sum(effect > 0 for effect in effects)}
                     for family, effects in sorted(events.items())},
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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="검증 기간 이전에 선별한 관계 신호의 후속 수익을 짝지은 동종 기업으로 검증합니다.")
    parser.add_argument("reference", type=Path)
    args = parser.parse_args()
    reference = json.loads(args.reference.read_text(encoding="utf-8"))
    settings = load_settings()
    date_ranges = [(date(2024, 1, 1), date(2025, 1, 1)), (date(2025, 1, 1), date(2026, 6, 1))]
    data = load_monthly_data(settings.data_dir, date(2026, 5, 31), universe_entity_ids=reference["universe"])
    fee = reference["fee_per_side_pct"]
    calibrations = [measure(data, generate_decision_dates(start, end, [1, 11, 21]), fee) for start, end in date_ranges]
    selected = select_families(calibrations)
    dates = tuple(date.fromisoformat(step["decision_date"]) for step in reference["timeline"])
    holdout = measure(data, dates, fee)
    print(json.dumps({"calibrations": calibrations, "preperiod_selected": selected, "holdout": holdout},
                     ensure_ascii=False, indent=2))
