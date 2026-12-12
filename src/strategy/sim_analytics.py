from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.strategy.reporting import ARMS, GPT_ARMS, summarize_traded_pnl, trade_csv_bytes
from src.strategy.web_gpt import SEARCH_LIMIT


def _read_simulation(data_dir: Path, sim_id: str) -> dict | None:
    if Path(sim_id).name != sim_id:
        return None
    path = data_dir / "simulations" / f"{sim_id}.json"
    if not path.is_file() or path.is_symlink():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if (not isinstance(raw, dict) or raw.get("protocol") != "paired-web-v1"
            or raw.get("mode") != "live" or set(raw.get("comparison", ())) != set(GPT_ARMS)):
        return None
    timeline = raw.get("timeline") or []
    if len(timeline) < 2 or any(set(t.get("agents", ())) != set(GPT_ARMS) for t in timeline[:-1]):
        return None
    calls = [step["agents"][arm].get("call", {}) for step in timeline[:-1] for arm in GPT_ARMS]
    seen = {c.get("response_id") for c in calls}
    if (not all(seen) or len(seen) != len(calls) or len({c.get("model") for c in calls}) != 1
            or any(not c.get("urls") or not 1 <= len(c.get("searches") or ()) <= SEARCH_LIMIT for c in calls)):
        return None
    return raw


def _summary(raw: dict, sim_id: str) -> dict:
    comp = raw["comparison"]
    return {
        "sim_id": sim_id,
        "label": f"{raw['start_decision_date']} ~ {raw['final_valuation_date']} · {raw['decision_count']}회",
        "subtitle": f"현재 웹 검색을 사용한 과거 재평가 · 종목 목록 작성일 {raw.get('universe_as_of','미상')}",
        "model": raw["model"], "initial_equity_krw": raw["initial_cash_krw"],
        "final_valuation_date": raw["final_valuation_date"],
        "ontology_return_pct": comp["ontology"]["return_pct"],
        "no_ontology_return_pct": comp["no_ontology"]["return_pct"],
    }


def discover_simulations(data_dir: Path) -> list[dict[str, Any]]:
    return [_summary(raw, p.stem) for p in sorted((data_dir / "simulations").glob("*.json"), reverse=True)
            if (raw := _read_simulation(data_dir, p.stem)) is not None]


def load_simulation_detail(data_dir: Path, sim_id: str) -> dict[str, Any] | None:
    raw = _read_simulation(data_dir, sim_id)
    if raw is None:
        return None
    names = raw["company_names"]
    init_eq = raw["initial_cash_krw"]
    cards = []
    for arm in GPT_ARMS:
        row = raw["comparison"][arm]
        mdd = row["mdd_pct"]
        cards.append({**row, "arm": arm, "label": ARMS[arm], "final_krw": round(row["final_krw"]),
                      "ret_to_mdd": round(row["return_pct"] / abs(mdd), 2) if mdd else None})
    daily = [
        {"date": r["trade_date"], **{a: round((r["asset_krw"][a] / init_eq - 1) * 100, 2) for a in GPT_ARMS}}
        for r in raw["daily_nav"]
    ]
    rounds = []
    wins = 0
    for step in raw["timeline"][:-1]:
        returns = step["period_return_pct"]
        diff = returns["ontology"] - returns["no_ontology"]
        wins += diff > 0
        item = {"decision_date": step["decision_date"], "execution_date": step["execution_date"],
                "diff_pp": round(diff, 2)}
        for arm, key, suffix in (("ontology", "ont", "o"), ("no_ontology", "no", "n")):
            book = step["agents"][arm]["portfolio_after_trade"]
            item[f"{key}_holdings"] = [f"{names.get(p['entity_id'], p['entity_id'])} {p['quantity']}주"
                                       for p in book["positions"]]
            item[f"cash_{suffix}_pct"] = round(book["cash_krw"] / book["asset_krw"] * 100, 1)
            item[f"next_ret_{suffix}_pct"] = round(returns[arm], 2)
        rounds.append(item)
    return {
        **_summary(raw, sim_id), "arm_cards": cards, "daily_series": daily,
        "rounds_count": len(rounds), "ont_monthly_wins": wins, "rounds": rounds,
        "traded_pnl": {a: summarize_traded_pnl(raw, a) for a in GPT_ARMS},
    }


def export_simulation_csv_bytes(data_dir: Path, sim_id: str, arm: str) -> bytes | None:
    raw = _read_simulation(data_dir, sim_id)
    if raw is None or arm not in GPT_ARMS:
        return None
    return trade_csv_bytes(raw, arm)
