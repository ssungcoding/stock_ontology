from __future__ import annotations

import argparse
import json
import re
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml

from src.backtest.monthly_data import build_decision_input, load_monthly_data
from src.backtest.monthly_sim import (
    ActionPlan,
    MarketRiskPlan,
    PROMPT_FREE_CASH,
    _atomic_text,
    _audit_evidence,
    generate_decision_dates,
    make_live_planner,
    render_monthly_report,
    render_relation_facts,
    simulate_monthly,
    write_trade_csvs,
)
from src.config import PROJECT_ROOT, Settings, load_settings


def build_source_verified_cards(ontology: dict, original_orders: dict) -> dict:
    links = [
        row for row in ontology["linked_events"]
        if row["event_code"] and "자회사의주요경영사항" not in row["title"].replace(" ", "")
    ]
    linked_receipts = {receipt for row in links for receipt in row["edge_evidence"]}
    facts = {}
    for kind, block in ontology.items():
        if not isinstance(block, dict):
            continue
        rows = [
            row for row in block["facts"]
            if linked_receipts.intersection(row["evidence"]) or (
                kind in ("debt_guarantees", "money_loans", "collateral")
                and row.get("counterparty_relation") in ("자회사", "종속회사", "관계없음", "해당 없음", "제3자")
            )
        ]
        if rows:
            facts[kind] = {"facts": rows, "eligible_count": len(rows)}

    summaries = []
    for item in ontology["company_summaries"]:
        row = {k: v for k, v in item.items() if k not in ("linked_risk_events", "linked_positive_events")}
        orders = row.get("recent_3m_supply_orders") or {}
        terms = []
        for receipt in orders.get("evidence", []):
            source = original_orders.get(receipt)
            if not source or source["supplier_entity_id"] != item["entity_id"]:
                continue
            start = date.fromisoformat(source["valid_from"]) if source.get("valid_from") else None
            end = date.fromisoformat(source["valid_to"]) if source.get("valid_to") else None
            amount = source["amount_krw"]
            annualized = round(amount / max(1, (end - start).days / 365)) if start and end and amount else None
            terms.append({
                "receipt": receipt, "start_date": source["valid_from"], "end_date": source["valid_to"],
                "contract_value_krw": amount, "annualized_notional_krw": annualized,
            })
        if terms:
            row["recent_3m_supply_orders"] = {**orders, "disclosed_terms": terms}
        summaries.append(row)
    return {**facts, "company_summaries": summaries, "linked_events": links}


def run(settings: Settings, reference_id: str, output_prefix: str) -> dict[str, Any]:
    for name in (reference_id, output_prefix):
        if not re.fullmatch(r"[a-zA-Z0-9_\-]+", name):
            raise ValueError("시뮬레이션 이름에는 영문, 숫자, 밑줄, 하이픈만 사용할 수 있습니다.")
    state = settings.data_dir / "state"
    if (state / f"{output_prefix}.json").exists() or (PROJECT_ROOT / "reports" / f"{output_prefix}.md").exists():
        raise FileExistsError(f"이미 저장된 백테스트 이름입니다 ({output_prefix}).")
    control = json.loads((state / f"{reference_id}.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((state / f"{reference_id}.yaml").read_text(encoding="utf-8"))
    if not control.get("shared_market_risk") or not config.get("include_relation_text"):
        raise ValueError("공통 시장 판단으로 실행한 자유 운용 세 조건의 기준 로그가 필요합니다.")
    dates = generate_decision_dates(
        date.fromisoformat(config["start_date"]), date.fromisoformat(config["end_date"]), config["rebalance_days"],
    )
    if [d.isoformat() for d in dates] != [s["decision_date"] for s in control["timeline"]]:
        raise ValueError("기준 로그와 설정의 결정일이 다릅니다.")
    reference = {s["as_of"]: s["agents"]["no_ontology"] for s in control["timeline"][:-1]}
    data = load_monthly_data(settings.data_dir, dates[0] - timedelta(days=1), universe_entity_ids=control["universe"])
    cap_pct = float(config["position_cap_pct"])
    fee_pct = float(config["fee_per_side_pct"])
    original_orders = {r["rcept_no"]: r for r in data.supply_orders if r.get("change") == "NEW"}
    cards = {}
    for as_of, agent in reference.items():
        basic = agent["input"]
        payload = build_decision_input(
            data, date.fromisoformat(as_of), basic["portfolio"], with_ontology=True,
            initial_decision=basic["initial_decision"], fee_pct=fee_pct,
            include_financials=bool(config["include_financials"]), position_cap_pct=cap_pct,
        )
        ontology = payload.pop("ontology")
        if payload != {k: v for k, v in basic.items() if k != "market_risk"}:
            raise ValueError(f"기본 정보 입력을 재현할 수 없습니다 ({as_of}).")
        cards[as_of] = build_source_verified_cards(ontology, original_orders)

    days_label = "·".join(f"{d}일" for d in sorted(config["rebalance_days"]))
    prompt = PROMPT_FREE_CASH.replace("매월 1일·11일·21일", f"매월 {days_label}").replace(
        "최초 결정일(6/1)", f"최초 결정일({dates[0].isoformat()})",
    ).replace("0~30", f"0~{cap_pct:g}")
    if config["include_financials"]:
        prompt += "\n제공된 financials(제출일 기준 최신 분기·연간 재무제표)도 함께 참고하고, 인용 시 해당 receipt를 근거에 포함하세요."
    prompt += (
        "\n기업별 요약과 근거 공시를 함께 보세요. 공시 제목만 있는 일반적인 위험 표시는 종목 판단에 사용하지 마세요. "
        "관계 사실은 기본 추세·재무 판단을 보강하거나 명백한 직접 노출을 확인하는 데 쓰세요. "
        "수주 총액이 크더라도 공개된 개시일과 종료일을 확인하세요. 다년 계약 총액을 단기 매출로 해석하지 마세요. "
        "여러 해의 공급계약이면 연환산 명목금액과 지금 이미 가격에 반영되었을 가능성을 함께 평가하세요. "
        "제공된 관계 자료에서 판단에 실제로 활용하는 종목과 공시번호를 명시하세요."
    )
    if settings.openai_model != control["model"]:
        raise ValueError("기준 로그와 같은 모델을 설정하세요.")
    model, planner = make_live_planner(prompt=prompt)

    def replay_market(payload: dict) -> tuple[MarketRiskPlan, dict]:
        old = reference[payload["as_of"]]
        if payload["benchmark_context"] != old["input"]["benchmark_context"]:
            raise ValueError("시장 판단 입력을 재현할 수 없습니다.")
        return MarketRiskPlan.model_validate(old["input"]["market_risk"]), old["market_risk_call"]

    def decide(payload: dict) -> tuple[ActionPlan, dict]:
        as_of = payload["as_of"]
        if "ontology" not in payload and "relation_facts" not in payload:
            old = reference[as_of]
            if payload != old["input"]:
                raise ValueError(f"기준 주문 입력을 재현할 수 없습니다 ({as_of}).")
            return ActionPlan(actions=old["actions"]), {**old["call"], "replayed": True}
        graph = cards[as_of]
        scoped = (
            {**payload, "ontology": graph} if "ontology" in payload
            else {**payload, "relation_facts": render_relation_facts(graph)}
        )
        plan, call = planner(scoped)
        accepted, flags = _audit_evidence(plan, {**scoped, "ontology": graph})
        return ActionPlan(actions=accepted), {
            **call, "focused_graph": graph, "focused_input_errors": flags,
            "original_actions": plan.model_dump(mode="json")["actions"],
        }

    result = simulate_monthly(
        data, decide, Decimal(str(fee_pct)) / 100, model=model, mode="live", decision_dates=dates,
        initial_cash=Decimal(str(config["initial_cash_krw"])), position_cap=Decimal(str(cap_pct)) / 100,
        include_financials=bool(config["include_financials"]), include_relation_text=True, market_risk_planner=replay_market,
    )
    if result["comparison"]["no_ontology"] != control["comparison"]["no_ontology"]:
        raise ValueError("기준 전략의 최종 결과가 달라졌습니다.")
    result.update(replayed_reference=reference_id, rebalance_days=config["rebalance_days"],
                  market_and_baseline_replayed=True, focused_evidence_by_as_of=cards)
    report = render_monthly_report(result).replace(
        "\n## 최종 비교", "\n- 시장 판단과 기본 정보 전략은 저장된 기준 실행을 재현했습니다. "
        "평문과 온톨로지에 동일한 검증 관계 사실과 원공시 계약 조건을 제공했습니다.\n\n## 최종 비교", 1,
    )
    _atomic_text(PROJECT_ROOT / "reports" / f"{output_prefix}.md", report)
    _atomic_text(state / f"{output_prefix}.json", json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    config.update(output_prefix=output_prefix, replayed_reference=reference_id)
    _atomic_text(state / f"{output_prefix}.yaml", yaml.safe_dump(config, allow_unicode=True, sort_keys=False))
    write_trade_csvs(result, PROJECT_ROOT / "reports", output_prefix)
    return result["comparison"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="저장된 기준 주문을 이용해 원문 검증 관계 입력을 비교합니다.")
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output-prefix", required=True)
    args = parser.parse_args()
    comparison = run(load_settings(), args.reference, args.output_prefix)
    for arm in ("no_ontology", "relation_text", "ontology"):
        print(f"{arm:14} {comparison[arm]['return_pct']:+.2f}%", flush=True)
