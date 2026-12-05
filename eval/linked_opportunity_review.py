from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import Future
from datetime import date, timedelta
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from threading import Lock
from typing import Any

import yaml

from eval.opportunity_audit import audit_opportunities, compare_at_cutoff
from src.backtest.monthly_data import build_decision_input, load_monthly_data
from src.backtest.monthly_sim import (
    ActionPlan,
    MarketRiskPlan,
    PROMPT_FREE_CASH,
    _atomic_text,
    generate_decision_dates,
    make_live_planner,
    render_monthly_report,
    render_relation_facts,
    simulate_monthly,
    write_trade_csvs,
)
from src.config import PROJECT_ROOT, Settings, load_settings

_STAKE_RE = re.compile(r"(\d+(?:\.\d+)?)%")
_CROSS_RISK_CODES = {"DILUTIVE_CB_BW", "PAID_IN_CAPITAL", "REHAB_FILING", "AUDIT_NON_CLEAN"}
_CROSS_POS_CAP_CODES = {"TREASURY_BURN", "DIVIDEND"}

REVIEW_PROMPT = """기업 관계 공시(연결 계열사 공시 및 원공시 계약)가 역사적 포트폴리오 초안에 바꿀 부분이 있는지 검토하세요. 근거는 주어진 as_of까지의 시장·재무·공시만 사용하세요.
초안의 주문을 기본값으로 삼습니다. 바꿀 주문만 반환하며 바꿀 이유가 충분하지 않으면 빈 actions를 반환하세요.
1) [연결 계열사 위험(CROSS_COMPANY_RISK)] 보유 종목 또는 매수 초안 종목의 직접 모·자회사에 유상증자·CB/BW 희석·회생·감사의견 악재가 확인되면, 지분율과 공시 당사자 관계를 확인해 비중 축소·전량 매도 또는 매수 보류를 검토하세요.
2) [연결 계열사 호재(CROSS_COMPANY_POSITIVE)] 직접 자회사의 대규모 신규 공급계약(계약 금액·지분 귀속액·개시/종료일·연환산 명목금액 확인)이나 자사주 소각·배당이 확인되면, 모회사의 현재 가격 추세·변동성과 함께 판단해 신규 편입 또는 유지·비중 보강을 검토하세요. 다년 계약 총액을 단기 매출로 과대해석하지 마세요.
3) [자체 대형 수주(SELF_SUPPLY_ORDER)] 자체 신규 계약도 계약 금액·개시/종료일·연매출 비중·연환산 금액·현재 추세를 함께 평가하세요.
초안에 매수가 없더라도 검증된 연결 공시 또는 원공시와 현재 추세로 뒷받침되는 편입 후보가 있으면 한 종목까지 추가할 수 있습니다. 시장 위험 상한과 종목 상한을 고려하여 현금 비중은 스스로 결정하세요.
추가·변경 주문은 반드시 검토 근거의 정확한 공시 접수번호(연결 공시라면 `receipt`와 지분 연결 `edge_evidence` 포함)를 `cited_evidence`에 인용하세요.
매매 target_weight_pct는 목표 비중이고 SELL 0은 전량 매도, HOLD는 기존 수량 유지입니다. rationale은 한국어 한두 문장으로 작성하세요."""


def _extract_stake_pct(relation: str) -> float | None:
    m = _STAKE_RE.search(relation or "")
    return float(m.group(1)) if m else None


def select_linked_review_evidence(
    payload: dict[str, Any],
    ontology: dict[str, Any],
    base: ActionPlan,
    original_orders: dict[str, dict[str, Any]],
    *,
    linked_window_days: int = 20,
    min_linked_contract_krw: int = 50_000_000_000,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, set[str]], dict[str, float], dict[str, int]]:
    """연결 계열사 공시(RISK + POSITIVE)와 자체 원공시 수주를 함께 선별해 주문 검토로 전달."""
    as_of = date.fromisoformat(payload["as_of"])
    asset_krw = max(1.0, float(payload["portfolio"]["asset_krw"]))
    weights = {
        p["entity_id"]: float(p["market_value_krw"]) / asset_krw * 100.0
        for p in payload["portfolio"]["positions"]
    }
    targets = set(weights) | {a.entity_id for a in base.actions if a.action == "BUY"}
    market = {r["entity_id"]: r for r in payload["market"]}

    evidence: dict[str, list[dict[str, Any]]] = {"linked_events": [], "company_summaries": []}
    allowed: dict[str, set[str]] = {}
    stats = {
        "linked_total": len(ontology.get("linked_events") or ()),
        "cross_risk_passed": 0,
        "cross_pos_order_passed": 0,
        "cross_pos_cap_passed": 0,
        "self_order_passed": 0,
    }

    # 1) 연결 계열사 공시 선별 (직접 모·자회사 지분 >=20%, 원공시 기준, 최근 linked_window_days 이내)
    for row in ontology.get("linked_events") or ():
        entity = row["target_entity_id"]
        if entity not in market:
            continue
        compact_title = str(row.get("title") or "").replace(" ", "")
        if row.get("is_correction") or "자회사의주요경영사항" in compact_title or "종속회사의주요경영사항" in compact_title:
            continue
        rel = str(row.get("relation") or "")
        if not rel.startswith(("모회사 지분", "자회사 지분")):
            continue
        days_ago = (as_of - date.fromisoformat(row["date"])).days
        if not (0 <= days_ago <= linked_window_days):
            continue

        code = row.get("event_code")
        sig = row.get("signal")
        rcp = row["receipt"]
        edge_refs = [r for r in (row.get("edge_evidence") or ()) if r]
        row_m = market[entity]

        # 1-A) 연결 RISK (보유 중이거나 기본 매수 후보인 종목의 직접 모·자회사 자본희석/신용 악재)
        if entity in targets and sig == "RISK" and code in _CROSS_RISK_CODES:
            item = {**row, "channel": "CROSS_COMPANY_RISK", "stake_pct": _extract_stake_pct(rel)}
            evidence["linked_events"].append(item)
            allowed.setdefault(entity, set()).add(rcp)
            allowed[entity].update(edge_refs)
            stats["cross_risk_passed"] += 1
            continue

        # 1-B) 연결 POSITIVE (직접 자회사 지분 >=20% → 모회사: 대형 원공시 공급계약 또는 자사주 소각·배당)
        if sig != "POSITIVE" or not rel.startswith("자회사 지분"):
            continue
        new_opp_ok = (
            bool(row_m.get("tradable_at_last_market_close"))
            and (row_m.get("return_1m_pct") or 0.0) < 30.0
            and ((row_m.get("return_3m_pct") or -999.0) > 0.0 or (row_m.get("ma60_gap_pct") or -999.0) > -5.0)
        )
        if entity not in targets and not new_opp_ok:
            continue

        stake_pct = _extract_stake_pct(rel)
        if code == "MAJOR_CONTRACT":
            src_ord = original_orders.get(rcp)
            if (
                not src_ord
                or src_ord.get("supplier_entity_id") != row.get("source_entity_id")
                or (src_ord.get("amount_krw") or 0) < min_linked_contract_krw
            ):
                continue
            if src_ord.get("disclosed_to") and date.fromisoformat(src_ord["disclosed_to"]) < as_of:
                continue
            start_s = src_ord.get("valid_from")
            end_s = src_ord.get("valid_to")
            amt = int(src_ord["amount_krw"])
            annualized = (
                round(amt / max(1.0, (date.fromisoformat(end_s) - date.fromisoformat(start_s)).days / 365.0))
                if (start_s and end_s) else None
            )
            attributed = round(amt * stake_pct / 100.0) if stake_pct is not None else None
            item = {
                **row,
                "channel": "CROSS_COMPANY_POSITIVE",
                "stake_pct": stake_pct,
                "contract_terms": {
                    "item": src_ord.get("item"),
                    "start": start_s,
                    "end": end_s,
                    "amount_krw": amt,
                    "equity_attributed_krw": attributed,
                    "annualized_notional_krw": annualized,
                },
            }
            evidence["linked_events"].append(item)
            allowed.setdefault(entity, set()).add(rcp)
            allowed[entity].update(edge_refs)
            stats["cross_pos_order_passed"] += 1
        elif code in _CROSS_POS_CAP_CODES:
            item = {**row, "channel": "CROSS_COMPANY_POSITIVE", "stake_pct": stake_pct}
            evidence["linked_events"].append(item)
            allowed.setdefault(entity, set()).add(rcp)
            allowed[entity].update(edge_refs)
            stats["cross_pos_cap_passed"] += 1

    # 2) 자체 대형 원공시 수주 선별 (v48과 동일한 원공시 계약 조건 검증 유지)
    for row in ontology.get("company_summaries") or ():
        entity = row["entity_id"]
        order = row.get("recent_3m_supply_orders") or {}
        row_m = market.get(entity)
        if not row_m or order.get("orders_to_annual_rev_pct", 0) < 15 or not order.get("fresh_30d_eok"):
            continue
        if entity not in targets and not (
            row_m.get("tradable_at_last_market_close")
            and (row_m.get("return_3m_pct") or 0) > 0
            and (row_m.get("return_1m_pct") or 0) < 30
        ):
            continue
        contracts = []
        for rcp in order.get("evidence") or ():
            src = original_orders.get(rcp)
            if not src or src["supplier_entity_id"] != entity or (src.get("amount_krw") or 0) <= 0:
                continue
            disc_d = date.fromisoformat(src["disclosed_from"])
            if not (0 <= (as_of - disc_d).days <= 30):
                continue
            if src.get("disclosed_to") and date.fromisoformat(src["disclosed_to"]) < as_of:
                continue
            start_s = src.get("valid_from")
            end_s = src.get("valid_to")
            annualized = (
                round(src["amount_krw"] / max(1.0, (date.fromisoformat(end_s) - date.fromisoformat(start_s)).days / 365.0))
                if (start_s and end_s) else None
            )
            contracts.append({
                "receipt": rcp,
                "item": src.get("item"),
                "date": src["disclosed_from"],
                "start": start_s,
                "end": end_s,
                "amount_krw": src["amount_krw"],
                "annualized_notional_krw": annualized,
            })
        if contracts:
            evidence["company_summaries"].append({
                "entity_id": entity,
                "name": row["name"],
                "channel": "SELF_SUPPLY_ORDER",
                "contracts": contracts,
                "recent_3m_supply_orders": order,
            })
            allowed.setdefault(entity, set()).update(c["receipt"] for c in contracts)
            stats["self_order_passed"] += 1

    return evidence, allowed, weights, stats


def run_linked_opportunity_review(
    settings: Settings,
    *,
    reference_id: str = "kospi50_202606_202612_50m_v44_free_paired_repeat",
    output_prefix: str = "kospi50_202606_202612_50m_v49_free_linked_review",
    linked_window_days: int = 20,
    min_linked_contract_krw: int = 50_000_000_000,
) -> dict[str, Any]:
    """연결 계열사 공시 경로를 개방한 3-way(비온톨로지 · 평문 · 온톨로지) 자유 운용 검토 실행."""
    state = settings.data_dir / "state"
    base_run = json.loads((state / f"{reference_id}.json").read_text(encoding="utf-8"))
    cfg = yaml.safe_load((state / f"{reference_id}.yaml").read_text(encoding="utf-8"))
    cfg["output_prefix"] = output_prefix
    cfg["replayed_reference"] = reference_id

    universe = base_run["universe"]
    schedule = generate_decision_dates(
        date.fromisoformat(cfg["start_date"]), date.fromisoformat(cfg["end_date"]), cfg["rebalance_days"],
    )
    data = load_monthly_data(settings.data_dir, schedule[0] - timedelta(days=1), universe_entity_ids=universe)
    fee_pct = float(cfg["fee_per_side_pct"])
    cap_pct = float(cfg["position_cap_pct"])
    original_orders = {row["rcept_no"]: row for row in data.supply_orders if row.get("change") == "NEW"}

    reference = {t["as_of"]: t for t in base_run["timeline"][:-1]}
    by_day: dict[str, dict[str, Any]] = {}
    for as_of_s, t in reference.items():
        p = t["agents"]["ontology"]["input"]
        rebuilt = build_decision_input(
            data, date.fromisoformat(as_of_s), {}, with_ontology=True,
            initial_decision=p["initial_decision"], fee_pct=fee_pct,
            include_financials=True, position_cap_pct=cap_pct,
        )
        by_day[as_of_s] = rebuilt["ontology"]

    base_prompt = PROMPT_FREE_CASH.replace("최초 결정일(6/1)", f"최초 결정일({cfg['start_date']})").replace(
        "0~30", f"0~{cap_pct:g}",
    )
    base_prompt += "\n제공된 financials(제출일 기준 최신 분기·연간 재무제표)도 함께 참고하고, 인용 시 해당 receipt를 근거에 포함하세요."
    model, live_base = make_live_planner(prompt=base_prompt)
    if model != base_run["model"]:
        raise ValueError(f"기준 모델({base_run['model']})과 현재 모델({model})이 다릅니다.")
    _, live_review = make_live_planner(prompt=REVIEW_PROMPT, schema_name="linked_evidence_order_review")

    ckpt_dir = state / "ontology_goal_checkpoint" / f"{output_prefix}_decisions"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    def checkpointed(planner, prompt: str, kind: str):
        def plan(payload: dict[str, Any]):
            request = json.dumps([model, kind, prompt, payload], ensure_ascii=False)
            receipt = ckpt_dir / f"{payload['as_of']}_{kind}_{sha256(request.encode()).hexdigest()}.json"
            if receipt.exists():
                saved = json.loads(receipt.read_text(encoding="utf-8"))
                return ActionPlan.model_validate(saved["plan"]), saved["metadata"]
            result, metadata = planner(payload)
            _atomic_text(receipt, json.dumps({"plan": result.model_dump(mode="json"), "metadata": metadata}, ensure_ascii=False))
            return result, metadata
        return plan

    live_base = checkpointed(live_base, base_prompt, "base")
    live_review = checkpointed(live_review, REVIEW_PROMPT, "review")
    cache_lock = Lock()
    base_cache: dict[str, Future] = {}
    funnel_totals = {
        "review_invocations": 0,
        "cross_risk_passed": 0,
        "cross_pos_order_passed": 0,
        "cross_pos_cap_passed": 0,
        "self_order_passed": 0,
    }

    def get_market(payload: dict[str, Any]) -> tuple[MarketRiskPlan, dict]:
        ref = reference[payload["as_of"]]["agents"]["no_ontology"]
        assert payload["benchmark_context"] == ref["input"]["benchmark_context"]
        return MarketRiskPlan.model_validate(ref["input"]["market_risk"]), ref["market_risk_call"]

    def get_base(payload: dict[str, Any]) -> tuple[ActionPlan, dict]:
        base_payload = {k: v for k, v in payload.items() if k not in ("ontology", "relation_facts")}
        ref = reference[payload["as_of"]]["agents"]["no_ontology"]
        if base_payload == ref["input"]:
            return ActionPlan(actions=ref["actions"]), {**ref["call"], "replayed": True}
        key = json.dumps(base_payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
        with cache_lock:
            existing = base_cache.get(key)
            ready = existing or Future()
            if existing is None:
                base_cache[key] = ready
        if existing is None:
            try:
                ready.set_result(live_base(base_payload))
            except Exception as ex:
                ready.set_exception(ex)
                raise
        return ready.result()

    def trade(payload: dict[str, Any]) -> tuple[ActionPlan, dict]:
        base, meta = get_base(payload)
        if "ontology" not in payload and "relation_facts" not in payload:
            return base, meta
        is_onto = "ontology" in payload
        selected, allowed, weights, stats = select_linked_review_evidence(
            payload, by_day[payload["as_of"]], base, original_orders,
            linked_window_days=linked_window_days,
            min_linked_contract_krw=min_linked_contract_krw,
        )
        if is_onto:
            for k in ("cross_risk_passed", "cross_pos_order_passed", "cross_pos_cap_passed", "self_order_passed"):
                funnel_totals[k] += stats[k]
        if not allowed:
            return base, {**meta, "review_funnel": stats}
        if is_onto:
            funnel_totals["review_invocations"] += 1

        target_ids = set(allowed) | {a.entity_id for a in base.actions} | set(weights)
        task = {
            k: payload[k]
            for k in ("as_of", "initial_decision", "single_stock_limit_pct", "fee_per_side_pct",
                      "benchmark_context", "portfolio", "market_risk")
        }
        task["market"] = [row for row in payload["market"] if row["entity_id"] in target_ids]
        task["financials"] = [row for row in payload["financials"] if row["entity_id"] in target_ids]
        task["baseline_actions"] = base.model_dump(mode="json")["actions"]
        if is_onto:
            task["ontology"] = selected
        else:
            task["relation_facts"] = render_relation_facts(selected)

        proposal, review_meta = live_review(task)
        revisions = {}
        original = {a.entity_id: a for a in base.actions}
        for a in proposal.actions:
            matching = allowed.get(a.entity_id, set()).intersection(a.cited_evidence)
            if not matching or not (0 <= a.target_weight_pct <= cap_pct) or (a.action == "SELL" and a.entity_id not in weights):
                continue
            revisions.setdefault(a.entity_id, a)
        extra_buys = [
            eid for eid, action in revisions.items()
            if action.action == "BUY" and eid not in weights
            and (eid not in original or original[eid].action != "BUY")
        ]
        merged = {**original, **{eid: a for eid, a in revisions.items() if eid not in extra_buys[1:]}}
        accepted = [a.model_dump(mode="json") for e, a in merged.items() if a != original.get(e)]
        return ActionPlan(actions=list(merged.values())), {
            **meta,
            "review_call": review_meta,
            "review_funnel": stats,
            "review_input": task,
            "review_actions": proposal.model_dump(mode="json")["actions"],
            "accepted_edits": accepted,
        }

    res = simulate_monthly(
        data, trade, Decimal(str(fee_pct)) / 100, model=model, mode="live",
        decision_dates=schedule, initial_cash=Decimal(str(cfg["initial_cash_krw"])),
        position_cap=Decimal(str(cap_pct)) / 100, include_financials=True,
        include_relation_text=True, market_risk_planner=get_market,
    )
    if res["comparison"]["no_ontology"] != base_run["comparison"]["no_ontology"]:
        raise ValueError("기준 비온톨로지 대조군 결과가 일치하지 않습니다.")

    res["replayed_reference"] = reference_id
    res["rebalance_days"] = cfg["rebalance_days"]
    res["market_and_baseline_replayed"] = True
    res["linked_review_funnel"] = funnel_totals
    res["opportunity_audit"] = audit_opportunities(res, data)
    res["decision_cutoff_comparison"] = compare_at_cutoff(res, schedule[-2])
    res["last_trade_comparison"] = compare_at_cutoff(res, date.fromisoformat(res["timeline"][-2]["execution_date"]))

    note = (
        f"\n- 시장 판단과 기본 주문은 `{reference_id}`를 재현했습니다. "
        f"연결 계열사 공시(55/57 활성 외부상장사 커버)를 주문 검토까지 개방했습니다: "
        f"검토 호출 {funnel_totals['review_invocations']}회 · 연결 RISK {funnel_totals['cross_risk_passed']}건 · "
        f"연결 자회사 수주 {funnel_totals['cross_pos_order_passed']}건 · 연결 자사주/배당 {funnel_totals['cross_pos_cap_passed']}건 · "
        f"자체 대형수주 {funnel_totals['self_order_passed']}건.\n\n## 최종 비교"
    )
    report_md = render_monthly_report(res).replace("\n## 최종 비교", note, 1)
    _atomic_text(PROJECT_ROOT / "reports" / f"{output_prefix}.md", report_md)
    _atomic_text(state / f"{output_prefix}.json", json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _atomic_text(state / f"{output_prefix}.yaml", yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    write_trade_csvs(res, PROJECT_ROOT / "reports", output_prefix)
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="연결 계열사 공시 경로를 개방한 3-way 자유 운용 기회 검토 실행")
    parser.add_argument("--reference", default="kospi50_202606_202612_50m_v44_free_paired_repeat")
    parser.add_argument("--output-prefix", default="kospi50_202606_202612_50m_v49_free_linked_review")
    args = parser.parse_args()
    out = run_linked_opportunity_review(load_settings(persist_salt=False), reference_id=args.reference, output_prefix=args.output_prefix)
    print("FUNNEL:", out["linked_review_funnel"], flush=True)
    for arm in ("no_ontology", "relation_text", "ontology"):
        row = out["comparison"][arm]
        print(f"  {arm:14s}: {row['return_pct']:+.2f}% (MDD {row['mdd_pct']:.2f}%)", flush=True)
