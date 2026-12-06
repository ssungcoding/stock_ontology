from __future__ import annotations

import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

from src.strategy.ontology_context import known_evidence


STARTING_CASH = Decimal("10000000")


ARMS = {
    "ontology": "Ontology GPT", "no_ontology": "No-Ontology GPT",
    "relation_text": "관계 사실 평문 GPT",
    "kospi": "KOSPI 단순 보유", "equal_weight": "36종목 균등 보유",
}


GPT_ARMS = ("ontology", "no_ontology")


def max_drawdown(values: list[float], initial_cash: float = float(STARTING_CASH)) -> float:
    peak = initial_cash
    worst = 0.0
    for value in values:
        peak = max(peak, value)
        worst = min(worst, value / peak - 1)
    return worst * 100


def _markdown(value: Any) -> str:
    return " ".join(str(value).split()).replace("|", r"\|")


def _money(value: float) -> str:
    return f"{value:,.0f}"


ADJUSTMENT_NAMES = {
    "market_exposure_limited": "시장 위험 판단으로 매수 수량 제한",
    "unknown_entity": "유니버스 밖 종목", "duplicate_action": "중복 주문", "initial_sell_forbidden": "최초 매도 차단",
    "no_position_to_sell": "미보유 매도 차단", "target_weight_clamped": "목표 비중 보정",
    "sell_not_tradable": "매도 체결 불가", "buy_not_tradable": "매수 체결 불가",
    "no_whole_share_needed": "추가 매수 1주 미만", "cash_limited": "현금 한도 적용",
    "overweight_untradable": "체결 불가로 초과 비중 잔존", "unavailable_evidence": "입력에 없는 인용 제외",
    "no_verified_evidence": "유효 근거 부족",
    "unrelated_evidence": "주문 종목과 무관한 인용 제외",
}


def summarize_traded_pnl(
    result: dict[str, Any],
    arm: str,
    *,
    final_prices: dict[str, float] | None = None,
) -> list[dict[str, Any]]:
    """보유 종목 + 전량 매도(0주) 포함 전체 거래 종목의 최종 평가일 기준 실현/평가 손익 집계."""
    tl = result.get("timeline") or []
    names = result.get("company_names") or {}
    buy_q: dict[str, int] = defaultdict(int)
    buy_paid: dict[str, float] = defaultdict(float)
    sell_q: dict[str, int] = defaultdict(int)
    sell_net: dict[str, float] = defaultdict(float)
    realized: dict[str, float] = defaultdict(float)
    order_ids: list[str] = []
    for st in tl[:-1]:
        agent = (st.get("agents") or {}).get(arm) or {}
        for fl in agent.get("fills") or ():
            eid = fl["entity_id"]
            if eid not in order_ids:
                order_ids.append(eid)
            if fl["action"] == "BUY":
                buy_q[eid] += int(fl["quantity"])
                buy_paid[eid] += float(fl["gross_krw"]) + float(fl["fee_krw"])
            else:
                sell_q[eid] += int(fl["quantity"])
                sell_net[eid] += float(fl["gross_krw"]) - float(fl["fee_krw"])
                realized[eid] += float(fl.get("realized_pnl_krw") or 0.0)

    pos_map: dict[str, dict[str, Any]] = {}
    nm: dict[str, dict[str, Any]] = {}
    if len(tl) >= 2:
        last_agent = (tl[-2].get("agents") or {}).get(arm) or {}
        pa = last_agent.get("portfolio_after_trade") or last_agent.get("portfolio") or {}
        pos_map = {p["entity_id"]: p for p in pa.get("positions") or ()}
        nm = last_agent.get("next_month") or {}

    rows: list[dict[str, Any]] = []
    for eid in order_ids:
        p = pos_map.get(eid)
        held = int(p["quantity"]) if p else max(0, buy_q[eid] - sell_q[eid])
        avg_b = buy_paid[eid] / buy_q[eid] if buy_q[eid] else 0.0
        avg_s = sell_net[eid] / sell_q[eid] if sell_q[eid] else None
        close_px: float | None = None
        if held > 0:
            close_px = (nm.get(eid) or {}).get("next_close_krw")
            if close_px is None and final_prices is not None:
                close_px = final_prices.get(eid)
            if close_px is None and p and p.get("market_value_krw") is not None:
                close_px = float(p["market_value_krw"]) / held
            val = held * float(close_px) if close_px is not None else 0.0
            cost_unit = float(p["average_cost_krw"]) if (p and p.get("average_cost_krw") is not None) else avg_b
            upnl = val - held * cost_unit if close_px is not None else 0.0
        else:
            val, upnl = 0.0, 0.0
        tpnl = realized[eid] + upnl
        tret = (tpnl / buy_paid[eid] * 100.0) if buy_paid[eid] > 0 else 0.0
        rows.append({
            "entity_id": eid,
            "name": names.get(eid, eid),
            "final_qty": held,
            "bought_qty": buy_q[eid],
            "sold_qty": sell_q[eid],
            "avg_buy_krw": round(avg_b),
            "avg_sell_krw": round(avg_s) if avg_s is not None else None,
            "final_close_krw": round(close_px) if close_px is not None else None,
            "market_value_krw": round(val),
            "realized_pnl_krw": round(realized[eid]),
            "unrealized_pnl_krw": round(upnl),
            "total_pnl_krw": round(tpnl),
            "total_return_pct": round(tret, 2),
        })
    rows.sort(key=lambda r: (r["final_qty"] == 0, -r["total_return_pct"]))
    return rows


def render_monthly_report(result: dict) -> str:
    names = result["company_names"]
    u_cnt = len(result["universe"])
    init_krw = result.get("initial_cash_krw", float(STARTING_CASH))
    start_dt = result.get("start_decision_date", "2026-06-01")
    arm_labels = {key: ARMS[key] for key in result["comparison"]}
    arm_labels["equal_weight"] = f"{u_cnt}종목 균등 보유"
    arms = tuple(result["timeline"][0]["agents"])
    lines = [
        "# 워크포워드 가상투자 시뮬레이션 리포트",
        "",
        f"- 실행 모드 **{result['mode']}** · 모델 **{_markdown(result['model'])}** · 시작 자본 **{_money(init_krw)}원** · 대상 **{u_cnt}종목**",
        f"- **{start_dt} ~ {result['final_decision_date']}** ({result.get('decision_count', len(result['timeline'])-1)}회 결정) · 최종 평가 **{result['final_valuation_date']} 종가**",
        f"- 매수·매도 각각 {result['fee_per_side_pct']:.2f}% · 종목당 상한 {result.get('position_cap_pct', 30.0):.0f}% · 재무제표 포함 **{'YES' if result.get('include_financials') else 'NO'}**",
        "- 각 결정은 전일까지의 저장 데이터만 사용했습니다. 거래일 당일 종가는 체결과 평가에만 사용했습니다.",
        "- 금액은 원 단위 반올림 표기입니다. 평균 취득가는 매수 수수료를 포함하며, 최종 평가는 미청산 상태입니다.",
    ]
    if result.get("shared_market_risk"):
        lines.append("- 세 전략은 회차마다 동일한 시장 위험 판단을 받았고, 각자 매수·매도·보유와 현금 비중을 결정했습니다.")
    lines.extend([
        "",
        "## 최종 비교",
        "",
        "| 전략 | 최종 자산 (원) | 총수익률 | 최대낙폭 | 납부 비용 (원) |",
        "|---|---:|---:|---:|---:|",
    ])
    for key, label in arm_labels.items():
        row = result["comparison"][key]
        lines.append(f"| {label} | {_money(row['final_krw'])} | {row['return_pct']:+.2f}% | {row['mdd_pct']:.2f}% | {_money(row['fees_krw'])} |")
    fills = len(result["timeline"][0]["benchmarks"]["equal_weight"]["fills"])
    # 온톨로지 전용 근거 인용률 집계 (가격·본인공시·재무제표 외 온톨로지/연결이벤트/수주집계 접수번호 인용 비율)
    onto_trades, onto_cited = 0, 0
    for step in result["timeline"][:-1]:
        oa = step.get("agents", {}).get("ontology")
        if not oa:
            continue
        inp = oa["input"]
        base_ev = (
            {r["evidence"] for r in inp.get("market", [])}
            | {r["receipt"] for r in inp.get("recent_disclosures", [])}
            | {r["receipt"] for r in inp.get("financials", []) if r.get("receipt")}
        )
        onto_only = known_evidence(inp) - base_ev
        for act in oa.get("evidence_validated_actions", []):
            if act["action"] in ("BUY", "SELL"):
                onto_trades += 1
                if set(act["cited_evidence"]) & onto_only:
                    onto_cited += 1
    onto_cite_pct = (onto_cited / onto_trades * 100.0) if onto_trades else 0.0
    ew_meta = result["timeline"][0]["benchmarks"]["equal_weight"]
    ew_note = (
        f"- 균등 보유는 첫 체결일 거래 가능한 {fills}종목에 동일 금액(1/N)을 소수점 지수형으로 배정했습니다(편도 비용 적용, 현금 0%)."
        if ew_meta.get("mode") == "fractional_equal_weight"
        else f"- 균등 보유는 {u_cnt}종목에 같은 초기 예산을 배정했고 {fills}종목을 체결했습니다. 미체결 배정액과 정수주 잔액은 현금입니다."
    )
    lines.extend([
        "",
        ew_note,
        "- KOSPI는 지수 종가를 1단위 가격으로 삼은 가상 지수 포지션입니다. 매수 시 편도 비용을 적용했습니다.",
        f"- 최대낙폭은 일별 종가 평가자산과 시작 자본을 사용했습니다. {result.get('position_cap_pct', 30.0):.0f}% 상한은 리밸런싱 체결 기준입니다.",
        f"- Ontology GPT 매수·매도 결정 중 **온톨로지 전용 근거 인용**: **{onto_cited}/{onto_trades}건 ({onto_cite_pct:.1f}%)**.",
        "- 저장된 수정주가의 수집 이전 정정 이력은 확인할 수 없습니다. 업종은 OpenDART 기업개황(KSIC) 최신 구조 분류를 사용했습니다.",
        "",
        "## 회차별 자산 추이",
        "",
        "| 결정일 | 입력 컷오프 | 체결·평가일 | " + " | ".join(arm_labels.values()) + " |",
        "|---|---|---|" + "---:|" * len(arm_labels),
    ])
    for step in result["timeline"]:
        amounts = " | ".join(_money(step["asset_krw"][key]) for key in arm_labels)
        lines.append(f"| {step['decision_date']} | {step['as_of']} | {step['execution_date']} | {amounts} |")
    lines.extend(["", "월별 자산은 해당 종가의 리밸런싱 직후 기준입니다. 마지막 행은 거래 없이 평가한 값입니다."])

    # 전체 거래 종목별 손익 요약표 (보유 종목 + 중도 전량 매도 0주 포함)
    if len(result["timeline"]) >= 2:
        last_trade = result["timeline"][-2]
        final_step = result["timeline"][-1]
        lines.extend(["", "## 전체 거래 종목 손익 요약 (보유 + 전량매도 0주 포함)"])
        for arm in arms:
            pa = last_trade["agents"][arm]["portfolio_after_trade"]
            summary_rows = summarize_traded_pnl(result, arm)
            lines.extend([
                "", f"### {ARMS[arm]}", "",
                "| 종목 | 최종 보유 (매수/매도) | 평균 매수단가 | 최종종가/평균매도 | 평가금액 | 실현손익 | 평가손익 | 총손익 (총수익률) |",
                "|---|---:|---:|---:|---:|---:|---:|---:|",
            ])
            for r in summary_rows:
                if r["final_qty"] > 0:
                    px_lbl = f"종가 {_money(r['final_close_krw'])}원" if r["final_close_krw"] is not None else "—"
                else:
                    px_lbl = f"매도 {_money(r['avg_sell_krw'])}원" if r["avg_sell_krw"] is not None else "—"
                lines.append(
                    f"| {_markdown(r['name'])} | {r['final_qty']}주 ({r['bought_qty']}/{r['sold_qty']}) | "
                    f"{_money(r['avg_buy_krw'])}원 | {px_lbl} | {_money(r['market_value_krw'])}원 | "
                    f"{r['realized_pnl_krw']:+,.0f} | {r['unrealized_pnl_krw']:+,.0f} | "
                    f"{r['total_pnl_krw']:+,.0f} ({r['total_return_pct']:+.2f}%) |"
                )
            lines.append(
                f"| **현금 / 최종자산** | — | — | — | {_money(pa['cash_krw'])}원 / **{_money(final_step['asset_krw'][arm])}원** | "
                f"{sum(r['realized_pnl_krw'] for r in summary_rows):+,.0f} | — | "
                f"{final_step['asset_krw'][arm] - init_krw:+,.0f} ({(final_step['asset_krw'][arm]/init_krw - 1)*100:+.2f}%) |"
            )

    lines.extend(["", "## 월별 GPT 결정과 이후 결과"])
    for step in result["timeline"][:-1]:
        for key in arms:
            agent = step["agents"][key]
            lines.extend([
                "", f"### {step['decision_date']} · {ARMS[key]}",
                "", f"다음 평가일 {step['period_end_date']}까지 포트폴리오 수익률 **{step['period_return_pct'][key]:+.2f}%**",
            ])
            if risk := agent["input"].get("market_risk"):
                book = agent["portfolio_after_trade"]
                cash_pct = book["cash_krw"] / book["asset_krw"] * 100
                lines.extend([
                    "", f"모델이 정한 주식 비중 상한 **{risk['max_stock_weight_pct']:g}%** · 체결 후 현금 **{cash_pct:.2f}%**",
                    "", _markdown(risk["rationale"]),
                ])
            lines.extend([
                "",
                "| 종목 | GPT 결정·목표 | 체결 | 근거 | 다음 달 종가 수익률 |",
                "|---|---|---|---|---:|",
            ])
            fills_by_id: dict[str, list[dict]] = {}
            for fill in agent["fills"]:
                fills_by_id.setdefault(fill["entity_id"], []).append(fill)
            validated_evidence = {
                (item["entity_id"], item["action"]): item["cited_evidence"]
                for item in agent["evidence_validated_actions"]
            }
            for action in agent["actions"]:
                entity = action["entity_id"]
                outcome = agent["next_month"].get(entity, {}).get("next_month_price_return_pct")
                trades = fills_by_id.pop(entity, [])
                trade_label = ", ".join(
                    f"{fill['action']} {fill['quantity']:,}주 × {_money(fill['price_krw'])}원" for fill in trades
                ) or "—"
                rationale = _markdown(action["rationale"])
                receipts = ", ".join(validated_evidence.get((entity, action["action"]), []))
                lines.append(
                    f"| {_markdown(names.get(entity, entity))} | {action['action']} {action['target_weight_pct']:g}% | "
                    f"{trade_label} | {rationale}{f' · {_markdown(receipts)}' if receipts else ''} | "
                    f"{f'{outcome:+.2f}%' if outcome is not None else '—'} |"
                )
            for entity, trades in fills_by_id.items():
                for fill in trades:
                    lines.append(f"| {_markdown(names.get(entity, entity))} | 자동 비중 조정 | {fill['action']} {fill['quantity']:,}주 | 30% 상한 | — |")
            if not agent["actions"] and not agent["fills"]:
                lines.append("| — | 수량 유지 | — | — | — |")
            if agent["adjustments"]:
                flags = ", ".join(
                    f"{_markdown(names.get(item['entity_id'], item['entity_id']))} {_markdown(ADJUSTMENT_NAMES.get(item['reason'], item['reason']))}"
                    for item in agent["adjustments"]
                )
                lines.extend(["", f"체결 보정 · {flags}"])
    lines.append("")
    return "\n".join(lines)


def _atomic_text(path: Path, payload: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as file:
        file.write(payload)
        staged = Path(file.name)
    staged.replace(path)


def write_trade_csvs(result: dict, out_dir: Path, prefix: str) -> dict[str, Path]:
    """Generate Excel-friendly (UTF-8 BOM) date x stock trade quantity CSVs for each strategy."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tl = result["timeline"][:-1]
    arms = tuple(tl[0]["agents"]) if tl else GPT_ARMS
    names = result["company_names"]
    traded_ids: list[str] = []
    for step in tl:
        for arm in arms:
            for fl in step["agents"][arm]["fills"]:
                if fl["entity_id"] not in traded_ids:
                    traded_ids.append(fl["entity_id"])
    traded_names = [names.get(e, e) for e in traded_ids]
    final_date = result.get("final_valuation_date", "")[-5:]
    paths: dict[str, Path] = {}
    for arm in arms:
        path = out_dir / f"{prefix}_{arm}_trades.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f)
            w.writerow(["체결일", *traded_names, "거래후_현금(원)", "거래후_총자산(원)"])
            for step in tl:
                qty_map = {e: 0 for e in traded_ids}
                for fl in step["agents"][arm]["fills"]:
                    sign = 1 if fl["action"] == "BUY" else -1
                    qty_map[fl["entity_id"]] += sign * int(fl["quantity"])
                pa = step["agents"][arm].get("portfolio_after_trade") or step["agents"][arm].get("portfolio") or {}
                w.writerow([
                    step["execution_date"],
                    *[qty_map[e] for e in traded_ids],
                    round(pa.get("cash_krw", 0.0)),
                    round(pa.get("asset_krw", 0.0)),
                ])
            last_pa = (tl[-1]["agents"][arm].get("portfolio_after_trade") or tl[-1]["agents"][arm].get("portfolio") or {}) if tl else {}
            final_pos = {p["entity_id"]: p["quantity"] for p in last_pa.get("positions", [])}
            final_nav = round(result["timeline"][-1]["asset_krw"][arm])
            final_cash = round(last_pa.get("cash_krw", 0.0))
            w.writerow([f"최종보유({final_date})", *[final_pos.get(e, 0) for e in traded_ids], final_cash, final_nav])
        paths[arm] = path
    return paths
