from __future__ import annotations

import argparse
import json
from datetime import date
from decimal import Decimal
from math import isclose
from pathlib import Path

from src.backtest.monthly_data import MonthlyData, load_monthly_data
from src.backtest.monthly_sim import Action, ActionPlan, Portfolio, Position, _audit_evidence, max_drawdown, rebalance
from src.config import load_settings


def _fill_quantities(fills: list[dict]) -> list[tuple[str, str, int]]:
    return [(f["entity_id"], f["action"], f["quantity"]) for f in fills]


def compare_at_cutoff(result: dict, cutoff: date) -> dict:
    series = [row for row in result["daily_nav"] if date.fromisoformat(row["trade_date"]) <= cutoff]
    if not series:
        raise ValueError(f"No evaluated sessions on or before {cutoff}.")
    initial = result["initial_cash_krw"]
    last = series[-1]
    return {
        "requested_date": cutoff.isoformat(),
        "valuation_date": last["trade_date"],
        "comparison": {
            arm: {
                "return_pct": (value / initial - 1) * 100,
                "mdd_pct": max_drawdown([row["asset_krw"][arm] for row in series], initial),
            }
            for arm, value in last["asset_krw"].items()
        },
    }


def audit_opportunities(result: dict, data: MonthlyData) -> list[dict]:
    """Replay each reviewed order against its own unmodified proposal through the next execution close."""
    rows = []
    fee = Decimal(str(result["fee_per_side_pct"])) / 100
    cap = Decimal(str(result["position_cap_pct"])) / 100
    universe = set(result["universe"])
    for step, following in zip(result["timeline"], result["timeline"][1:]):
        execution = date.fromisoformat(step["execution_date"])
        marks = data.prices_on(execution)
        next_marks = data.prices_on(date.fromisoformat(following["execution_date"]))
        for arm, agent in step["agents"].items():
            review = agent["call"].get("review_input")
            if review is None:
                continue
            payload = agent["input"]
            snapshot = payload["portfolio"]
            positions = {
                p["entity_id"]: Position(p["quantity"], Decimal(str(p["average_cost_krw"])) * p["quantity"])
                for p in snapshot["positions"]
            }
            cash = Decimal(str(snapshot["cash_krw"]))
            original = Portfolio(cash=cash, positions=positions.copy())
            revised = Portfolio(cash=cash, positions=positions.copy())
            expected = step["pre_trade_asset_krw"][arm]
            if not isclose(float(original.equity(marks)), expected, rel_tol=0, abs_tol=.01):
                raise ValueError(f"체결 전 평가액을 재현할 수 없습니다 ({execution}, {arm}).")
            basic = {k: v for k, v in payload.items() if k not in ("ontology", "relation_facts")}
            baseline, _ = _audit_evidence(ActionPlan(actions=review["baseline_actions"]), basic)
            final = [Action.model_validate(action) for action in agent["evidence_validated_actions"]]
            constraints = {
                "initial": payload["initial_decision"], "cap": cap,
                "market_cap": Decimal(str(payload["market_risk"]["max_stock_weight_pct"])) / 100,
            }
            baseline_fills, _ = rebalance(original, baseline, marks, execution, universe, fee, **constraints)
            revised_fills, _ = rebalance(revised, final, marks, execution, universe, fee, **constraints)
            actual = revised.equity(next_marks)
            if (
                _fill_quantities(revised_fills) != _fill_quantities(agent["fills"])
                or not isclose(float(actual), following["pre_trade_asset_krw"][arm], rel_tol=0, abs_tol=.01)
            ):
                raise ValueError(f"검토 주문의 체결 및 평가액을 재현할 수 없습니다 ({execution}, {arm}).")
            alternative = original.equity(next_marks)
            rows.append({
                "decision_date": step["decision_date"], "arm": arm,
                "valuation_date": following["execution_date"],
                "net_effect_krw": float(actual - alternative),
                "effect_pct_of_starting_book": float((actual - alternative) / Decimal(str(expected)) * 100),
                "baseline_fills": _fill_quantities(baseline_fills), "actual_fills": _fill_quantities(revised_fills),
                "accepted_edits": agent["call"]["accepted_edits"],
            })
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="주문 검토의 개별 회차 손익을 같은 시작 포트폴리오에서 대조합니다.")
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    result = json.loads(args.run.read_text(encoding="utf-8"))
    cutoff = date.fromisoformat(result["timeline"][0]["as_of"])
    data = load_monthly_data(load_settings().data_dir, cutoff, universe_entity_ids=result["universe"])
    print(json.dumps(audit_opportunities(result, data), ensure_ascii=False, indent=2))
