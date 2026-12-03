from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import Decimal
from itertools import combinations
from typing import Any, Callable

import numpy as np
import yaml
from pydantic import BaseModel, ConfigDict

from src.backtest.monthly_data import MonthlyData, Quote, build_decision_input, load_monthly_data
from src.backtest.monthly_sim import (
    ARMS, GPT_ARMS, POSITION_CAP, STARTING_CASH, Portfolio, _atomic_text, _markdown,
    _shares, _tradable, execute_fill, known_evidence, make_live_planner, max_drawdown, write_trade_csvs,
)
from src.config import PROJECT_ROOT, Settings

DECISIONS = tuple(date(2026, month, day) for month in range(6, 11) for day in (1, 15))
FINAL_DAY = date(2026, 11, 1)
CASH_TARGET = Decimal("0.20")
PICK_COUNT = 3
CASH_ROUNDING = 0.000025  # 0.0025 percentage points per portfolio.
RANK_PROMPT = """역사적 한국 주식 포트폴리오 비교 실험입니다. 주어진 JSON의 as_of에 공개된 자료만으로
다음 리밸런싱까지 상대적으로 기대하는 수익과 하방을 검토하세요.
온톨로지(`ontology`)가 제공되면 ① `linked_events`(방향성 계열사·거래처 호재/악재 전이), ② `company_summaries`·`supply`(최근 3개월 신규 수주 모멘텀), ③ `debt_guarantees`·`money_loans`(우발채무 부담), ④ `industry`(업종 피어 대비 상대강도)를 함께 참고하고 활용 접수번호를 인용하세요.
추세(`ma60_gap_pct`, `drawdown_from_3m_high_pct`, `rel_1m_vs_kospi_pct`)와 재무(`financials`)도 함께 검토하세요.
외부 지식, 검색, 기준일 이후 정보를 쓰지 마세요.
현금 목표와 주식 목표는 공통 코드로 정하며 담당하는 일은 종목 선택입니다.
정수주·거래정지 문제에 대비해 매력도순으로 중복 없이 8~12개 종목을 제시하세요. 최근 시세와 체결 가능 여부를 참고하세요.
근거로는 주어진 PRICE:<entity_id> 또는 정확한 공시 접수번호만 인용하세요.
rationale은 한국어 한 문장으로 작성하며 공시 제목은 사실 확인 자료로만 사용하세요."""


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: str
    rationale: str
    cited_evidence: list[str]


class SelectionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selections: list[Selection]


@dataclass(frozen=True)
class Allocation:
    quantities: dict[str, int]
    cash_ratio: Decimal
    rank_cost: int


@dataclass(frozen=True)
class Slot:
    entity: str
    shares: np.ndarray
    value: np.ndarray
    fee: np.ndarray


@dataclass
class AllocationSearch:
    portfolio: Portfolio
    marks: dict[str, Quote]
    day: date
    fee: Decimal
    rankings: list[str]
    pick_count: int = PICK_COUNT
    position_cap: Decimal = POSITION_CAP

    def _estimate(self, quantities: dict[str, int], equity: Decimal) -> Decimal:
        positions = self.portfolio.positions
        gross_change = sum(
            abs(quantities.get(entity, 0) - (positions[entity].quantity if entity in positions else 0))
            * self.marks[entity].close
            for entity in positions.keys() | quantities.keys()
        )
        nav = equity - gross_change * self.fee
        invested = sum(qty * self.marks[entity].close for entity, qty in quantities.items())
        return (nav - invested) / nav

    def proposals(self, target: Decimal = CASH_TARGET):
        equity = self.portfolio.equity(self.marks)
        positions = self.portfolio.positions
        frozen = {
            entity: position.quantity for entity, position in positions.items()
            if not _tradable(self.marks[entity], self.day)
        }
        frozen_value = sum(qty * self.marks[entity].close for entity, qty in frozen.items())
        cap_amount = equity * self.position_cap * (1 - 2 * self.fee)
        k = self.pick_count
        nominal = max(Decimal(0), equity * (1 - target) - frozen_value) / k
        spread = Decimal("0.07") if k <= 3 else Decimal("0.06")
        minimum = max(Decimal(0), nominal - equity * spread)
        slot_max = min(cap_amount, nominal + equity * spread)

        ranked_slots = []
        for rank, entity in enumerate(self.rankings):
            quote = self.marks.get(entity)
            if not _tradable(quote, self.day) or quote is None:
                continue
            low = max(1, _shares(minimum, quote.close))
            high = _shares(slot_max, quote.close)
            if high < low:
                continue
            shares = np.arange(low, high + 1, dtype=np.int64)
            unit = float(quote.close)
            held = positions[entity].quantity if entity in positions else 0
            ranked_slots.append((rank, Slot(entity, shares, shares * unit, np.abs(shares - held) * unit * float(self.fee))))

        if len(ranked_slots) < k:
            raise ValueError(f"{self.day}에 순위 내에서 최소 {k}개 정수주 포지션을 만들 수 없습니다.")

        rank_groups = sorted(combinations(ranked_slots, k), key=lambda group: sum(rank for rank, _ in group))
        max_groups = len(rank_groups) if k <= 3 else min(len(rank_groups), 60)
        for group in rank_groups[:max_groups]:
            slots = [slot for _, slot in group]
            closing_fee = sum(
                self.marks[entity].close * position.quantity * self.fee
                for entity, position in positions.items()
                if entity not in frozen and all(slot.entity != entity for slot in slots)
            )
            if k == 3:
                choice = _solve_slots(slots, float(equity - closing_fee), float(frozen_value), float(target), float(nominal))
            else:
                choice = _solve_general_slots(
                    slots, float(equity - closing_fee), float(frozen_value), float(target), float(nominal), float(self.position_cap),
                )
            if choice is None:
                continue
            quantities = {**frozen, **choice}
            ratio = self._estimate(quantities, equity)
            if ratio >= 0:
                yield Allocation(quantities, ratio, sum(rank for rank, _ in group))


def _solve_general_slots(
    slots: list[Slot], equity: float, frozen: float, target_cash: float, nominal_value: float, cap: float,
) -> dict[str, int] | None:
    """Greedy + local coordinate refinement for K != 3 integer-lot cash matching."""
    idx = [int(np.argmin(np.abs(s.value - nominal_value))) for s in slots]

    def _eval(cur: list[int]) -> tuple[float, float]:
        inv = frozen + sum(float(s.value[i]) for s, i in zip(slots, cur, strict=True))
        fee_s = sum(float(s.fee[i]) for s, i in zip(slots, cur, strict=True))
        nav = equity - fee_s
        if nav <= 0 or inv > nav:
            return float("inf"), -1.0
        if any(float(s.value[i]) > nav * cap for s, i in zip(slots, cur, strict=True)):
            return float("inf"), -1.0
        cash_r = (nav - inv) / nav
        return abs(cash_r - target_cash), cash_r

    best_err, _ = _eval(idx)
    for _ in range(40):
        improved = False
        for pos_k, s in enumerate(slots):
            for step in (-1, 1):
                nxt_i = idx[pos_k] + step
                if 0 <= nxt_i < len(s.shares):
                    cand = list(idx)
                    cand[pos_k] = nxt_i
                    err, _ = _eval(cand)
                    if err + 1e-9 < best_err:
                        idx = cand
                        best_err = err
                        improved = True
        if not improved:
            break
    if not np.isfinite(best_err):
        return None
    return {s.entity: int(s.shares[i]) for s, i in zip(slots, idx, strict=True)}


def _solve_slots(
    slots: list[Slot], equity: float, frozen: float, target_cash: float, nominal_value: float,
) -> dict[str, int] | None:
    """Choose integral lots by comparing the third leg's nearest values for each combination of the first two."""
    left, middle, right = sorted(slots, key=lambda slot: len(slot.shares))
    risk = 1 - target_cash
    required = risk * equity - frozen
    pair_value = left.value[:, None] + middle.value
    pair_fee = left.fee[:, None] + middle.fee
    residual = required - pair_value - risk * pair_fee
    right_target_values = right.value + risk * right.fee
    above = np.searchsorted(right_target_values, residual)
    best: tuple[float, int, int, int] | None = None
    pair_balance = ((left.value[:, None] - nominal_value) ** 2 + (middle.value - nominal_value) ** 2) / equity ** 2
    for nearest in (above - 1, above):
        chosen = np.clip(nearest, 0, len(right.shares) - 1)
        nav = equity - pair_fee - right.fee[chosen]
        invested = frozen + pair_value + right.value[chosen]
        cash = 1 - invested / nav
        shape = pair_balance + (right.value[chosen] - nominal_value) ** 2 / equity ** 2
        gap = np.abs(cash - target_cash)
        score = np.where(gap <= CASH_ROUNDING, shape, 1 + gap)
        max_position = np.maximum(np.maximum(left.value[:, None], middle.value), right.value[chosen])
        score[(cash < 0) | (max_position > nav * float(POSITION_CAP))] = np.inf
        i, j = np.unravel_index(np.argmin(score), score.shape)
        loss = float(score[i, j])
        if np.isfinite(loss) and (best is None or loss < best[0]):
            best = loss, int(i), int(j), int(chosen[i, j])
    if best is None:
        return None
    return {
        slot.entity: int(slot.shares[index])
        for slot, index in zip((left, middle, right), best[1:], strict=True)
    }


def match_cash(searches: dict[str, AllocationSearch], target: Decimal = CASH_TARGET) -> dict[str, Allocation]:
    proposals: dict[str, list[Allocation]] = {arm: [] for arm in GPT_ARMS}
    for arm in GPT_ARMS:
        for candidate in searches[arm].proposals(target):
            proposals[arm].append(candidate)
            if abs(candidate.cash_ratio - target) <= Decimal(str(CASH_ROUNDING)):
                break
        if not proposals[arm]:
            raise ValueError(f"{arm}의 실행 가능한 포트폴리오를 만들 수 없습니다.")

    def closest(t_val: Decimal, max_gap: Decimal) -> tuple[Allocation, Allocation] | None:
        a_options, b_options = (proposals[key] for key in GPT_ARMS)
        matches = [
            (a, b) for a in a_options for b in b_options
            if abs(a.cash_ratio - b.cash_ratio) <= max_gap
            and max(abs(a.cash_ratio - t_val), abs(b.cash_ratio - t_val)) <= Decimal("0.001")
        ]
        if matches:
            return min(matches, key=lambda pair: (
                sum(abs(v.cash_ratio - t_val) for v in pair),
                abs(pair[0].cash_ratio - pair[1].cash_ratio),
                sum(v.rank_cost for v in pair),
            ))
        return None

    match = closest(target, Decimal("0.00005"))
    if match is None:
        for shift in (Decimal("0.0001"), Decimal("-0.0001"), Decimal("0.0003"), Decimal("-0.0003"),
                      Decimal("0.0006"), Decimal("-0.0006")):
            for arm in GPT_ARMS:
                for candidate in searches[arm].proposals(target + shift):
                    proposals[arm].append(candidate)
                    if abs(candidate.cash_ratio - (target + shift)) <= Decimal(str(CASH_ROUNDING)):
                        break
            match = closest(target, Decimal("0.0001"))
            if match:
                break
    if match is None:
        a_options, b_options = (proposals[key] for key in GPT_ARMS)
        match = min(((a, b) for a in a_options for b in b_options), key=lambda pair: (
            max(abs(v.cash_ratio - target) for v in pair) + abs(pair[0].cash_ratio - pair[1].cash_ratio),
            sum(v.rank_cost for v in pair),
        ))
    return dict(zip(GPT_ARMS, match, strict=True))


def _stock_ranking(plan: SelectionPlan, payload: dict) -> list[str]:
    allowed = {row["entity_id"] for row in payload["market"]}
    known = known_evidence(payload)
    return list(dict.fromkeys(
        item.entity_id for item in plan.selections
        if item.entity_id in allowed and any(ref in known for ref in item.cited_evidence)
    ))


def _fill_allocation(search: AllocationSearch, order: Allocation) -> list[dict]:
    portfolio, marks = search.portfolio, search.marks
    before = {entity: pos.quantity for entity, pos in portfolio.positions.items()}
    changes = {
        entity: order.quantities.get(entity, 0) - before.get(entity, 0)
        for entity in sorted(before.keys() | order.quantities.keys())
    }
    fills = []
    for side in ("SELL", "BUY"):
        for entity, delta in changes.items():
            if (side == "SELL" and delta < 0) or (side == "BUY" and delta > 0):
                if not _tradable(marks[entity], search.day):
                    raise AssertionError("체결 불가 종목에 주문이 생성됐습니다.")
                fills.append(execute_fill(portfolio, entity, side, abs(delta), marks[entity].close, search.fee, "cash_matched"))
    equity = portfolio.equity(marks)
    assert portfolio.cash >= 0
    assert abs(portfolio.cash / equity - order.cash_ratio) < Decimal("0.000000001")
    assert all(
        position.quantity * marks[entity].close <= equity * POSITION_CAP
        for entity, position in portfolio.positions.items() if _tradable(marks[entity], search.day)
    )
    return fills


def _mock_selections(payload: dict) -> tuple[SelectionPlan, dict]:
    picks = [row for row in payload["market"] if row["tradable_at_last_market_close"] and row["last_close_krw"]]
    picks.sort(key=lambda row: row["last_close_krw"])
    return SelectionPlan(selections=[
        Selection(entity_id=row["entity_id"], rationale="모의 체결 검증", cited_evidence=[row["evidence"]])
        for row in picks[:10]
    ]), {"model": "mock"}


def simulate_cash_matched(
    data: MonthlyData, planner: Callable[[dict], tuple[SelectionPlan, dict]],
    fee: Decimal, *, model: str, mode: str,
    decision_dates: tuple[date, ...] = (*DECISIONS, FINAL_DAY),
    initial_cash: Decimal = STARTING_CASH,
    target_cash: Decimal = CASH_TARGET,
    pick_count: int = PICK_COUNT,
    position_cap: Decimal = POSITION_CAP,
    include_financials: bool = False,
) -> dict[str, Any]:
    dates = decision_dates
    final_due = dates[-1]
    all_sessions = sorted(day for day in data.index if day >= dates[0])
    if not all_sessions or all_sessions[-1] < final_due:
        raise ValueError("최종 평가일까지 시세가 필요합니다.")
    sessions = [next(day for day in all_sessions if day >= due) for due in dates]
    portfolios = {arm: Portfolio(cash=initial_cash) for arm in GPT_ARMS}
    periods, daily = [], []
    last_session = sessions[0] - timedelta(days=1)
    target_cash_pct = float(target_cash * 100)

    def nav(day: date) -> dict[str, float]:
        quotes = data.prices_on(day)
        return {arm: float(p.equity(quotes)) for arm, p in portfolios.items()}

    with ThreadPoolExecutor(max_workers=2) as pool:
        for i, (decision_day, session) in enumerate(zip(dates, sessions, strict=True)):
            cutoff = decision_day - timedelta(days=1)
            stage: dict[str, Any] = {
                "decision_date": decision_day.isoformat(), "as_of": cutoff.isoformat(),
                "execution_date": session.isoformat(), "agents": {},
            }
            for market_day in all_sessions:
                if last_session < market_day < session:
                    daily.append({"date": market_day.isoformat(), "asset_krw": nav(market_day)})
            marks = data.prices_on(session)
            stage["pre_trade_asset_krw"] = nav(session)
            if i < len(dates) - 1:
                payloads = {}
                for arm in GPT_ARMS:
                    payload = build_decision_input(
                        data, cutoff, {}, with_ontology=arm == "ontology", initial_decision=i == 0,
                        fee_pct=float(fee * 100), include_financials=include_financials,
                        position_cap_pct=float(position_cap * 100),
                    )
                    payload.pop("portfolio")
                    payload["cash_target_pct"] = target_cash_pct
                    payload["target_stock_count"] = pick_count
                    payloads[arm] = payload
                comparable = {key: val for key, val in payloads["ontology"].items() if key != "ontology"}
                assert comparable == payloads["no_ontology"]
                print(f"[{i+1}/{len(dates)-1}] {decision_day} · {cutoff} 컷오프 · 현금통제 종목 선정 2회 요청 (체결 {session})", flush=True)
                responses = dict(zip(GPT_ARMS, pool.map(planner, [payloads[arm] for arm in GPT_ARMS]), strict=True))
                searches = {
                    arm: AllocationSearch(
                        portfolios[arm], marks, session, fee, _stock_ranking(responses[arm][0], payloads[arm]),
                        pick_count=pick_count, position_cap=position_cap,
                    )
                    for arm in GPT_ARMS
                }
                orders = match_cash(searches, target=target_cash)
                for arm, selection in orders.items():
                    response, call = responses[arm]
                    fills = _fill_allocation(searches[arm], selection)
                    stage["agents"][arm] = {
                        "input": payloads[arm], "call": call, "selections": response.model_dump(mode="json")["selections"],
                        "ranked_eligible": searches[arm].rankings, "selection_rank_cost": selection.rank_cost,
                        "fills": fills, "portfolio": portfolios[arm].snapshot(marks, as_of=session),
                    }

            stage["asset_krw"] = nav(session)
            stage["cash_pct"] = {arm: float(book.cash / book.equity(marks) * 100) for arm, book in portfolios.items()}
            stage["cash_gap_pp"] = abs(stage["cash_pct"]["ontology"] - stage["cash_pct"]["no_ontology"])
            if i < len(dates) - 1:
                print(
                    f"  체결 후 현금 {stage['cash_pct']['ontology']:.4f}% / {stage['cash_pct']['no_ontology']:.4f}%"
                    f" · 차이 {stage['cash_gap_pp']:.4f}%p", flush=True,
                )
            periods.append(stage)
            daily.append({"date": session.isoformat(), "asset_krw": stage["asset_krw"]})
            last_session = session

    for i, stage in enumerate(periods[:-1]):
        next_value = periods[i + 1]["pre_trade_asset_krw"]
        stage["next_period_return_pct"] = {
            arm: (next_value[arm] / stage["asset_krw"][arm] - 1) * 100 for arm in GPT_ARMS
        }
    comparison = {}
    for arm, value in periods[-1]["asset_krw"].items():
        comparison[arm] = {
            "final_krw": value, "return_pct": (value / float(initial_cash) - 1) * 100,
            "mdd_pct": max_drawdown([row["asset_krw"][arm] for row in daily], initial_cash=float(initial_cash)),
            "fees_krw": sum(fill["fee_krw"] for stage in periods[:-1] for fill in stage["agents"][arm]["fills"]),
        }
    return {
        "model": model, "mode": mode, "cash_target_pct": target_cash_pct, "pick_count": pick_count,
        "fee_per_side_pct": float(fee * 100), "include_financials": include_financials,
        "industry_observations": len(data.industries),
        "initial_equity_krw": int(initial_cash), "universe": list(data.universe),
        "final_valuation_date": sessions[-1].isoformat(),
        "company_names": data.company_names, "comparison": comparison,
        "gap_pct_point": comparison["ontology"]["return_pct"] - comparison["no_ontology"]["return_pct"],
        "max_rebalance_cash_gap_pp": max(stage["cash_gap_pp"] for stage in periods[:-1]),
        "max_rebalance_cash_target_error_pp": max(
            abs(percentage - target_cash_pct) for stage in periods[:-1] for percentage in stage["cash_pct"].values()
        ),
        "timeline": periods, "daily_nav": daily,
    }


def render_cash_matched_report(result: dict) -> str:
    names = result["company_names"]
    base = result["baseline"]
    metrics = result["comparison"]
    diff = result["gap_pct_point"]
    reduction = result["absolute_gap_reduction_pp"]
    lines = [
        "# 1일·15일 현금 비중 통제 비교",
        "",
        f"- {result['mode']} 실행 · 모델 {result['model']} · 6~10월 1일·15일 10회 결정 · 11월 최종 정산",
        "- 고정 목표 현금 20%, 주식 80%. GPT는 순위만 정하고 공통 코드가 3종목의 목표액과 정수주 수량을 정했습니다.",
        "- 두 GPT 입력은 같은 결정에서 온톨로지 필드 외에 동일합니다. 전략별 보유 상태는 모델 선택에 전달하지 않았습니다.",
        "- 기간·시세·공시·모델·편도 비용은 기존 실험과 같습니다. 기존 대비 리밸런싱 빈도와 비중 결정 방식이 함께 바뀌었습니다.",
        "",
        "| 전략 | 기존 월 1회 최종 자산 | 기존 수익률 | 이번 월 2회 최종 자산 | 이번 수익률 | 이번 MDD |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for arm in GPT_ARMS:
        a, b = base["comparison"][arm], metrics[arm]
        lines.append(
            f"| {ARMS[arm]} | {a['final_krw']:,.0f}원 | {a['return_pct']:+.2f}% | "
            f"{b['final_krw']:,.0f}원 | {b['return_pct']:+.2f}% | {b['mdd_pct']:.2f}% |"
        )
    lines.extend([
        "",
        f"- 포함 − 미포함 격차 **{base['gap_pct_point']:+.2f}%p → {diff:+.2f}%p**",
        f"- 격차 절대값 변화 **{abs(reduction):.2f}%p {'축소' if reduction >= 0 else '확대'}**",
        f"- 10회 리밸런싱 직후 최대 현금 비중 차이 {result['max_rebalance_cash_gap_pp']:.4f}%p"
        f" · 20% 목표 대비 최대 편차 {result['max_rebalance_cash_target_error_pp']:.4f}%p",
        "",
        "## 회차별 편입과 현금 비중",
        "",
        "| 결정일 | 체결·정산일 | 포함 보유 | 미포함 보유 | 현금 포함 / 미포함 | 다음 구간 수익률 포함 / 미포함 |",
        "|---|---|---|---|---:|---:|",
    ])
    for stage in result["timeline"]:
        a, b = (stage["cash_pct"][arm] for arm in GPT_ARMS)
        cash = f"{a:.4f}% / {b:.4f}%"
        if not stage["agents"]:
            lines.append(f"| {stage['decision_date']} | {stage['execution_date']} | 최종 정산 | 최종 정산 | {cash} | — |")
            continue
        picks = [
            ", ".join(f"{_markdown(names[row['entity_id']])} {row['quantity']:,}주"
                      for row in stage["agents"][arm]["portfolio"]["positions"])
            for arm in GPT_ARMS
        ]
        ret = " / ".join(f"{stage['next_period_return_pct'][arm]:+.2f}%" for arm in GPT_ARMS)
        lines.append(f"| {stage['decision_date']} | {stage['execution_date']} | {picks[0]} | {picks[1]} | {cash} | {ret} |")
    lines.extend([
        "",
        "현금 비중은 리밸런싱 직후 실측입니다. 정산일에는 거래하지 않아 종가 움직임에 따라 앞선 목표 비중에서 달라질 수 있습니다.",
        "정수주로 가능한 수량 중 현금과 동일 목표 비중에 가까운 조합을 공통 방식으로 찾았습니다. 체결 불가나 가격 제약 때는 모델 순위 내에서 대체했습니다.",
        "다음 구간 수익률은 이번 체결 직후부터 다음 거래 직전까지입니다. 일별 가격 상승·하락에 따른 비중 변동은 그대로 두었습니다.",
        "",
    ])
    return "\n".join(lines)


def run_cash_matched_simulation(settings: Settings, *, mock: bool = False) -> dict:
    baseline_path = settings.data_dir / "state" / "monthly_agent_sim.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    settings_rules = yaml.safe_load((PROJECT_ROOT / "rules" / "signal_rules.yaml").read_text(encoding="utf-8"))
    fee = Decimal(str(settings_rules["round_trip_cost_pct"])) / 200
    data = load_monthly_data(settings.data_dir, DECISIONS[0] - timedelta(days=1))
    model, planner = ("mock", _mock_selections) if mock else make_live_planner(
        prompt=RANK_PROMPT, response_type=SelectionPlan, schema_name="cash_matched_stock_selection",
    )
    if not mock and (baseline["mode"] != "live" or baseline["model"] != model):
        raise ValueError("기존 실험과 같은 OpenAI 모델이 필요합니다.")
    if set(baseline["universe"]) != set(data.universe) or baseline["fee_per_side_pct"] != float(fee * 100):
        raise ValueError("기존 실험과 같은 종목 집합과 수수료 설정이 필요합니다.")
    result = simulate_cash_matched(data, planner, fee, model=model, mode="mock" if mock else "live")
    base_rows = {arm: baseline["comparison"][arm] for arm in GPT_ARMS}
    gap = base_rows["ontology"]["return_pct"] - base_rows["no_ontology"]["return_pct"]
    result["baseline"] = {"comparison": base_rows, "gap_pct_point": gap}
    result["absolute_gap_reduction_pp"] = abs(gap) - abs(result["gap_pct_point"])
    suffix = "_mock" if mock else ""
    report = PROJECT_ROOT / "reports" / f"cash_matched_sim_202606_202611{suffix}.md"
    detail = settings.data_dir / "state" / f"cash_matched_sim{suffix}.json"
    _atomic_text(detail, json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _atomic_text(report, render_cash_matched_report(result))
    return {"report": report, "detail": detail, **result}


def render_config_cash_matched_report(result: dict) -> str:
    names = result["company_names"]
    metrics = result["comparison"]
    lines = [
        "# 현금 비중 통제 순수 종목 선별 비교 리포트",
        "",
        f"- 실행 모드 **{result['mode']}** · 모델 **{_markdown(result['model'])}** · 초기 자본 **{result['initial_equity_krw']:,}원** · 대상 **{len(result['universe'])}종목**",
        f"- 목표 현금 **{result['cash_target_pct']:.1f}%** · 편입 종목 **{result['pick_count']}종목** · 재무제표 포함 **{'YES' if result.get('include_financials') else 'NO'}**",
        f"- 최대 현금 비중 격차 **{result['max_rebalance_cash_gap_pp']:.4f}%p** · 최종 평가 **{result['final_valuation_date']} 종가**",
        "",
        "| 전략 | 최종 자산 (원) | 총수익률 | 최대낙폭(MDD) | 납부 비용 (원) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in GPT_ARMS:
        row = metrics[arm]
        lines.append(
            f"| {ARMS[arm]} | {row['final_krw']:,.0f} | {row['return_pct']:+.2f}% | {row['mdd_pct']:.2f}% | {row['fees_krw']:,.0f} |"
        )
    lines.extend([
        "",
        f"- 온톨로지 − 비온톨로지 순수 종목 선별 격차: **{result['gap_pct_point']:+.2f}%p**",
        "",
        "## 회차별 편입과 현금 비중",
        "",
        "| 결정일 | 체결일 | 온톨로지 보유 | 비온톨로지 보유 | 현금 O / N | 다음 구간 수익 O / N |",
        "|---|---|---|---|---:|---:|",
    ])
    for stage in result["timeline"]:
        cash = f"{stage['cash_pct']['ontology']:.2f}% / {stage['cash_pct']['no_ontology']:.2f}%"
        if not stage["agents"]:
            lines.append(f"| {stage['decision_date']} | {stage['execution_date']} | 최종 정산 | 최종 정산 | {cash} | — |")
            continue
        picks = [
            ", ".join(f"{_markdown(names[r['entity_id']])} {r['quantity']}주" for r in stage["agents"][arm]["portfolio"]["positions"])
            for arm in GPT_ARMS
        ]
        ret = " / ".join(f"{stage['next_period_return_pct'][arm]:+.2f}%" for arm in GPT_ARMS)
        lines.append(f"| {stage['decision_date']} | {stage['execution_date']} | {picks[0]} | {picks[1]} | {cash} | {ret} |")
    lines.append("")
    return "\n".join(lines)


def run_config_cash_matched(
    settings: Settings,
    *,
    dates: tuple[date, ...],
    uni_ids: list[str] | None,
    initial_cash: Decimal,
    position_cap: Decimal,
    fee: Decimal,
    include_financials: bool,
    target_cash: Decimal,
    pick_count: int,
    output_prefix: str,
    config_path: Path,
    mock: bool = False,
) -> dict[str, Any]:
    """YAML 설정 기반 현금 통제(matched) 순수 종목 선별 시뮬레이션 실행."""
    data = load_monthly_data(settings.data_dir, dates[0] - timedelta(days=1), universe_entity_ids=uni_ids)
    model, planner = ("mock", _mock_selections) if mock else make_live_planner(
        prompt=RANK_PROMPT, response_type=SelectionPlan, schema_name="cash_matched_stock_selection",
    )
    result = simulate_cash_matched(
        data, planner, fee, model=model, mode="mock" if mock else "live",
        decision_dates=dates, initial_cash=initial_cash, target_cash=target_cash,
        pick_count=pick_count, position_cap=position_cap, include_financials=include_financials,
    )
    result["config_file"] = str(config_path)
    suffix = "_mock" if mock else ""
    report = PROJECT_ROOT / "reports" / f"{output_prefix}_matched{suffix}.md"
    detail = settings.data_dir / "state" / f"{output_prefix}_matched{suffix}.json"
    _atomic_text(detail, json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _atomic_text(report, render_config_cash_matched_report(result))
    csv_paths = write_trade_csvs(result, PROJECT_ROOT / "reports", f"{output_prefix}_matched{suffix}")
    return {
        "report": report,
        "detail": detail,
        "csv_paths": csv_paths,
        "comparison": result["comparison"],
        "final_valuation_date": result["final_valuation_date"],
        "universe_count": len(data.universe),
        "decision_count": len(dates) - 1,
    }
