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

from src.strategy.opportunity_audit import audit_opportunities, compare_at_cutoff
from src.strategy.ontology_context import build_decision_input
from src.strategy.market_data import load_monthly_data
from src.strategy.portfolio_sim import (
    Action,
    ActionPlan,
    MarketRiskPlan,
    PROMPT_FREE_CASH,
    generate_decision_dates,
    make_live_planner,
    render_relation_facts,
    simulate_monthly,
)
from src.strategy.reporting import _atomic_text, render_monthly_report, write_trade_csvs
from src.core.config import PROJECT_ROOT, Settings, load_settings
from src.core.repository import LocalFileRepository

_STAKE_RE = re.compile(r"(\d+(?:\.\d+)?)%")
_CROSS_RISK_CODES = {"DILUTIVE_CB_BW", "PAID_IN_CAPITAL", "REHAB_FILING", "AUDIT_NON_CLEAN", "MERGER_SPLIT"}
_CROSS_POS_CAP_CODES = {"TREASURY_BURN", "DIVIDEND"}
_CROSS_RISK_REL_PREFIXES = (
    "모회사 지분", "자회사 지분", "2홉 손자회사", "2홉 동일그룹",
    "debt_guarantees", "money_loans", "collateral",
)

REVIEW_PROMPT = """기업 관계 온톨로지 근거(연결 계열사 악재·자금조달 조건·외부보증 노출·업종/계열사 동반 선도주·자회사 검증 호재)가 포트폴리오 초안에 바꿀 부분이 있는지 검토하세요. 근거는 주어진 as_of까지의 시장·재무·공시만 사용하세요.
초안의 주문을 기본값으로 삼습니다. 바꿀 주문만 반환하며 바꿀 이유가 충분하지 않으면 빈 actions를 반환하세요.
1) [연결·신용 위험(CROSS_COMPANY_RISK / SELF_CREDIT_RISK)] 보유 종목 또는 매수 초안 종목의 직접 모·자회사·보증거래처·2홉 그룹사에 유상증자·CB/BW 발행(financing_terms의 발행금액·희석비율·자금용도·발행방식 확인)·합병/분할·회생·감사의견 악재가 있거나 자체 외부 채무보증(external_credit_eq_pct ≥ 15%)이 과도하면, 지분 경로·계열사 피어 흐름·현재 주가 약세를 종합해 보유 비중을 명확히 축소하거나 전량 매도(SELL 0)하고, 초안의 신규 BUY는 취소(HOLD 0)하세요.
2) [온톨로지 검증 기회(ONTOLOGY_GROUP_LEADER / CROSS_COMPANY_POSITIVE)]
   - `ONTOLOGY_GROUP_LEADER`: 동일 KSIC 업종 대비 압도적 상대강도(rel_vs_sector_1m_pct ≥ +8%p) + 지분·공급망 연결 계열사 피어 동반 상승(affiliate_peer_1m_ret_pct ≥ +3%) + 외부 채무보증 0%·계열사 악재 0건이 동시에 확인된 상승장 선도 후보입니다. 재무 건전성과 과열 여부를 확인해 현금 여력 안에서 소규모(5~8%) 신규 편입을 적극 검토하세요.
   - `CROSS_COMPANY_POSITIVE`: 직접 자회사의 신선한 대형 공급계약(모회사 연매출 대비 지분 귀속 비중·연환산 명목금액 확인)이나 자사주 소각·배당입니다. 다년 계약을 단기 매출로 과대해석하지 말고 상승장·추세 확인 시에만 선별 편입하세요.
3) [기존 검토 편입 종목 관리(overlay_positions)] overlay_positions 종목의 수익률(mark_return_pct)·고점 대비 낙폭(drawdown_from_peak_pct)·20일선 이격도(ma20_gap_pct)·시장 변동성(kospi_vol_20d_annualized_pct)·시장 국면을 점검하세요.
   - 추세가 훼손(ma20_gap_pct < -5% 또는 drawdown_from_peak_pct ≤ -10%)되거나 하락장(KOSPI 3개월 음수)으로 전환되면 SELL 0으로 정리하세요.
   - 단기 급등(mark_return_pct ≥ +25% 또는 return_1m_pct ≥ +30%) 상태에서 시장·종목 변동성이 과열(kospi_vol_20d_annualized_pct ≥ 35% 또는 vol_1m_annualized_pct ≥ 45%)되면 전술적 수익을 확정하기 위해 전량 익절(SELL 0) 또는 절반 이상 축소하세요. 그 외 견조한 추세는 유지하세요.
초안에 매수가 없더라도 검증된 온톨로지 후보가 있으면 한 종목까지 추가할 수 있습니다.
중요: portfolio.positions의 current_weight_pct를 반드시 확인하세요. SELL은 target_weight_pct가 current_weight_pct보다 명확히 작아야 합니다(전량 매도는 SELL 0, 초안 BUY 취소는 HOLD 0).
추가·변경 주문은 반드시 검토 근거의 정확한 공시 접수번호(연결 공시라면 `receipt`와 `edge_evidence`, ONTOLOGY_GROUP_LEADER라면 `relation_evidence`, overlay_positions 정리라면 `PRICE:<entity_id>`)를 `cited_evidence`에 인용하세요. rationale은 한국어 한두 문장으로 작성하세요."""


def _extract_stake_pct(relation: str) -> float | None:
    m = _STAKE_RE.search(relation or "")
    return float(m.group(1)) if m else None


def _parent_annual_revenue_krw(payload: dict[str, Any]) -> dict[str, float]:
    """payload.financials에서 모회사 연환산 매출액(원)을 추정."""
    out: dict[str, float] = {}
    for row in payload.get("financials") or ():
        eid = row.get("entity_id")
        rev_eok = row.get("revenue_eok")
        if not eid or not rev_eok or float(rev_eok) <= 0:
            continue
        period = str(row.get("period") or "")
        scale = 1.0
        if "1Q" in period:
            scale = 4.0
        elif "2Q" in period or "반기" in period:
            scale = 2.0
        elif "3Q" in period:
            scale = 4.0 / 3.0
        out[eid] = float(rev_eok) * 100_000_000.0 * scale
    return out


def select_linked_review_evidence(
    payload: dict[str, Any],
    ontology: dict[str, Any],
    base: ActionPlan,
    original_orders: dict[str, dict[str, Any]],
    *,
    financing_terms: dict[str, dict[str, Any]] | None = None,
    linked_window_days: int = 20,
    min_linked_contract_krw: int = 50_000_000_000,
    min_parent_rev_pct: float = 1.0,
    min_external_credit_eq_pct: float = 15.0,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, set[str]], dict[str, float], dict[str, int]]:
    """연결 계열사 공시(직접/2홉/보증 RISK + XML 자금조달조건 + 모회사 매출 정규화 POSITIVE), 자체 외부보증 RISK, 자체 원공시 수주를 선별."""
    as_of = date.fromisoformat(payload["as_of"])
    asset_krw = max(1.0, float(payload["portfolio"]["asset_krw"]))
    weights = {
        p["entity_id"]: float(p["market_value_krw"]) / asset_krw * 100.0
        for p in payload["portfolio"]["positions"]
    }
    targets = set(weights) | {a.entity_id for a in base.actions if a.action == "BUY"}
    market = {r["entity_id"]: r for r in payload["market"]}
    parent_rev_krw = _parent_annual_revenue_krw(payload)
    fin_terms = financing_terms or {}
    cs_by_id = {r["entity_id"]: r for r in (ontology.get("company_summaries") or ())}

    def _onto_ctx(eid: str) -> dict[str, Any]:
        cs = cs_by_id.get(eid) or {}
        ctx: dict[str, Any] = {}
        for k in (
            "external_credit_eq_pct", "subsidiary_credit_eq_pct", "active_credit_exposure_eok",
            "affiliate_peer_1m_ret_pct", "affiliate_peers_count", "rel_vs_sector_1m_pct",
            "recent_3m_supply_revisions",
        ):
            if cs.get(k) is not None:
                ctx[k] = cs[k]
        return ctx

    evidence: dict[str, list[dict[str, Any]]] = {"linked_events": [], "company_summaries": [], "credit_risks": []}
    allowed: dict[str, set[str]] = {}
    bench = payload.get("benchmark_context") or {}
    k3m = bench.get("kospi_return_3m_pct")
    max_stock_w = float((payload.get("market_risk") or {}).get("max_stock_weight_pct", 100.0))
    bull_regime = (k3m is None or float(k3m) > 0.0) and max_stock_w > 40.0
    stats = {
        "linked_total": len(ontology.get("linked_events") or ()),
        "cross_risk_passed": 0,
        "self_credit_risk_passed": 0,
        "cross_pos_order_passed": 0,
        "cross_pos_cap_passed": 0,
        "group_leader_passed": 0,
    }

    # 1) 연결 계열사 공시 선별 (직접 지분 + 보증/대여/담보 + 2홉 그룹 RISK, 원공시 기준, 최근 linked_window_days 이내)
    for row in ontology.get("linked_events") or ():
        entity = row["target_entity_id"]
        if entity not in market:
            continue
        compact_title = str(row.get("title") or "").replace(" ", "")
        if row.get("is_correction") or "자회사의주요경영사항" in compact_title or "종속회사의주요경영사항" in compact_title:
            continue
        rel = str(row.get("relation") or "")
        if not rel.startswith(_CROSS_RISK_REL_PREFIXES):
            continue
        days_ago = (as_of - date.fromisoformat(row["date"])).days
        if not (0 <= days_ago <= linked_window_days):
            continue

        code = row.get("event_code")
        sig = row.get("signal")
        rcp = row["receipt"]
        edge_refs = [r for r in (row.get("edge_evidence") or ()) if r]
        row_m = market[entity]

        # 1-A) 연결 RISK (직접 모·자회사, 채무보증·금전대여·담보, 2홉 그룹 계열사의 자본희석·신용 악재 + XML 발행조건)
        if entity in targets and sig == "RISK" and code in _CROSS_RISK_CODES:
            item: dict[str, Any] = {
                **row,
                "channel": "CROSS_COMPANY_RISK",
                "hop": 2 if "2홉" in rel else 1,
                "stake_pct": _extract_stake_pct(rel),
            }
            if rcp in fin_terms:
                ft = fin_terms[rcp]
                item["financing_terms"] = {
                    k: ft[k] for k in ("issue_amount_eok", "dilution_pct", "issue_method", "purposes_eok", "discount_pct", "maturity_rate_pct")
                    if k in ft and ft[k] is not None
                }
            ctx = _onto_ctx(entity)
            if ctx:
                item["target_ontology_context"] = ctx
            evidence["linked_events"].append(item)
            allowed.setdefault(entity, set()).add(rcp)
            allowed[entity].update(edge_refs)
            stats["cross_risk_passed"] += 1
            continue

        # 1-B) 연결 POSITIVE (직접 자회사 지분 >=20% → 모회사: 상승장·비과열·신선 대형수주 또는 자사주 소각·배당)
        if sig != "POSITIVE" or not rel.startswith("자회사 지분"):
            continue
        r1m = row_m.get("return_1m_pct")
        r3m = row_m.get("return_3m_pct")
        rel_k = row_m.get("rel_1m_vs_kospi_pct")
        new_opp_ok = (
            bull_regime
            and bool(row_m.get("tradable_at_last_market_close"))
            and (r1m is None or -2.0 <= float(r1m) < 20.0)
            and (r3m is None or 0.0 < float(r3m) < 60.0)
            and (rel_k is None or float(rel_k) >= 0.0)
        )
        if entity not in targets and not new_opp_ok:
            continue

        stake_pct = _extract_stake_pct(rel)
        if code == "MAJOR_CONTRACT":
            if entity not in targets and days_ago > 10:
                continue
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
            years = max(1.0, (date.fromisoformat(end_s) - date.fromisoformat(start_s)).days / 365.0) if (start_s and end_s) else None
            annualized = round(amt / years) if years is not None else None
            attributed = round(amt * stake_pct / 100.0) if stake_pct is not None else None
            ann_attributed = round(annualized * stake_pct / 100.0) if (annualized is not None and stake_pct is not None) else None
            p_rev = parent_rev_krw.get(entity)
            attr_rev_pct = round(attributed / p_rev * 100.0, 2) if (attributed and p_rev and p_rev > 0) else None
            ann_attr_rev_pct = round(ann_attributed / p_rev * 100.0, 2) if (ann_attributed and p_rev and p_rev > 0) else None
            # 모회사 연매출을 알 때 귀속 수주 비중이 min_parent_rev_pct 미만인 초소형 노이즈는 제외
            if attr_rev_pct is not None and attr_rev_pct < min_parent_rev_pct:
                continue
            item = {
                **row,
                "channel": "CROSS_COMPANY_POSITIVE",
                "hop": 1,
                "stake_pct": stake_pct,
                "contract_terms": {
                    "item": src_ord.get("item"),
                    "start": start_s,
                    "end": end_s,
                    "amount_krw": amt,
                    "equity_attributed_krw": attributed,
                    "annualized_notional_krw": annualized,
                    "attributed_to_parent_rev_pct": attr_rev_pct,
                    "annualized_attributed_to_parent_rev_pct": ann_attr_rev_pct,
                },
            }
            ctx = _onto_ctx(entity)
            if ctx:
                item["target_ontology_context"] = ctx
            evidence["linked_events"].append(item)
            allowed.setdefault(entity, set()).add(rcp)
            allowed[entity].update(edge_refs)
            stats["cross_pos_order_passed"] += 1
        elif code in _CROSS_POS_CAP_CODES:
            if entity not in targets and days_ago > 14:
                continue
            item = {**row, "channel": "CROSS_COMPANY_POSITIVE", "hop": 1, "stake_pct": stake_pct}
            ctx = _onto_ctx(entity)
            if ctx:
                item["target_ontology_context"] = ctx
            evidence["linked_events"].append(item)
            allowed.setdefault(entity, set()).add(rcp)
            allowed[entity].update(edge_refs)
            stats["cross_pos_cap_passed"] += 1

    # 1-C) 보유·매수 초안 종목의 자체 외부 채무보증·금전대여 과다 노출 (SELF_CREDIT_RISK)
    credit_refs_by_prov: dict[str, list[dict[str, Any]]] = {}
    for kind in ("debt_guarantees", "money_loans"):
        for fact in (ontology.get(kind) or {}).get("facts") or ():
            prov = fact.get("from")
            if prov in targets:
                credit_refs_by_prov.setdefault(prov, []).append({**fact, "credit_kind": kind})
    for entity in sorted(targets):
        cs = cs_by_id.get(entity) or {}
        ext_eq = float(cs.get("external_credit_eq_pct") or 0.0)
        if ext_eq < min_external_credit_eq_pct:
            continue
        c_facts = credit_refs_by_prov.get(entity) or []
        c_ev = [r for f in c_facts for r in (f.get("evidence") or ()) if r]
        if not c_ev:
            continue
        evidence["credit_risks"].append({
            "entity_id": entity,
            "name": cs.get("name") or market.get(entity, {}).get("name") or entity,
            "channel": "SELF_CREDIT_RISK",
            "external_credit_eq_pct": ext_eq,
            "subsidiary_credit_eq_pct": float(cs.get("subsidiary_credit_eq_pct") or 0.0),
            "active_credit_exposure_eok": cs.get("active_credit_exposure_eok"),
            "contracts": [
                {
                    "kind": f["credit_kind"],
                    "counterparty": f.get("to_name") or f.get("to"),
                    "relation": f.get("counterparty_relation"),
                    "amount_eok": round(float(f["amount_krw"]) / 100_000_000, 1) if f.get("amount_krw") else None,
                    "equity_ratio_pct": f.get("equity_ratio_pct"),
                    "evidence": f.get("evidence"),
                }
                for f in c_facts
            ],
            "evidence": list(dict.fromkeys(c_ev)),
        })
        allowed.setdefault(entity, set()).update(c_ev)
        stats["self_credit_risk_passed"] += 1

    # 2) 온톨로지 업종·계열사 동반 선도주 (2024~2026.05 사전 검증 신호: 승률 55.2%, 비용후 평균 +0.98% / 중앙 +0.29%)
    # 자체 공시 수주(SELF_SUPPLY_ORDER) 추격 매수는 사전 검증 전 구간 음의 중앙값으로 신규 진입 트리거에서 제외
    if bull_regime:
        rel_ev_by_ent: dict[str, list[str]] = {}
        rel_peers_by_ent: dict[str, list[str]] = {}
        for kind in ("equity", "supply"):
            for fact in (ontology.get(kind) or {}).get("facts") or ():
                evs = [r for r in (fact.get("evidence") or ()) if r]
                if not evs:
                    continue
                for side, other_name_key in (("from", "to_name"), ("to", "from_name")):
                    eid = fact.get(side)
                    if eid in market:
                        rel_ev_by_ent.setdefault(eid, []).extend(evs)
                        other_nm = fact.get(other_name_key)
                        if other_nm:
                            rel_peers_by_ent.setdefault(eid, []).append(f"{kind}:{other_nm}")

        leader_cands: list[tuple[float, dict[str, Any], list[str]]] = []
        for row in ontology.get("company_summaries") or ():
            entity = row["entity_id"]
            if entity in targets:
                continue
            row_m = market.get(entity)
            if not row_m or not row_m.get("tradable_at_last_market_close"):
                continue
            rel_sec = row.get("rel_vs_sector_1m_pct")
            aff_ret = row.get("affiliate_peer_1m_ret_pct")
            r1m = row_m.get("return_1m_pct")
            r3m = row_m.get("return_3m_pct")
            ext_c = float(row.get("external_credit_eq_pct") or 0.0)
            risk_c = int(row.get("linked_risk_events") or 0)
            if (
                rel_sec is None or aff_ret is None or r1m is None or r3m is None
                or float(rel_sec) < 8.0 or float(aff_ret) < 3.0
                or not (0.0 < float(r1m) < 25.0) or not (0.0 < float(r3m) < 60.0)
                or ext_c > 0.0 or risk_c > 0
            ):
                continue
            r_evs = list(dict.fromkeys(rel_ev_by_ent.get(entity) or ()))[:4]
            if not r_evs:
                continue
            score = float(rel_sec) + float(aff_ret)
            entry_l: dict[str, Any] = {
                "entity_id": entity,
                "name": row["name"],
                "channel": "ONTOLOGY_GROUP_LEADER",
                "industry_name": row.get("industry_name"),
                "rel_vs_sector_1m_pct": rel_sec,
                "sector_peer_1m_ret_pct": row.get("sector_peer_1m_ret_pct"),
                "affiliate_peer_1m_ret_pct": aff_ret,
                "affiliate_peers_count": row.get("affiliate_peers_count"),
                "connected_peers_sample": list(dict.fromkeys(rel_peers_by_ent.get(entity) or ()))[:4],
                "external_credit_eq_pct": 0.0,
                "linked_risk_events": 0,
                "relation_evidence": r_evs,
            }
            leader_cands.append((score, entry_l, r_evs))

        leader_cands.sort(key=lambda x: x[0], reverse=True)
        for _, entry_l, r_evs in leader_cands[:2]:
            evidence["company_summaries"].append(entry_l)
            allowed.setdefault(entry_l["entity_id"], set()).update(r_evs)
            stats["group_leader_passed"] += 1

    if not evidence["credit_risks"]:
        evidence.pop("credit_risks")
    return evidence, allowed, weights, stats


def run_linked_opportunity_review(
    settings: Settings,
    *,
    reference_id: str = "kospi50_202606_202612_50m_v44_free_paired_repeat",
    output_prefix: str = "kospi50_202606_202612_50m_v51_free_linked_overlay",
    linked_window_days: int = 20,
    min_linked_contract_krw: int = 50_000_000_000,
    min_parent_rev_pct: float = 1.0,
    min_external_credit_eq_pct: float = 15.0,
    overlay_mode: bool = True,
    base_planner: Any | None = None,
    review_planner: Any | None = None,
    reports_dir: Path | None = None,
    mode: str = "live",
) -> dict[str, Any]:
    """연결 계열사 공시·자금조달 조건·외부보증 경로를 개방한 3-way(비온톨로지 · 평문 · 온톨로지) 자유 운용 검토 실행."""
    state = settings.data_dir / "state"
    out_reports = reports_dir or (PROJECT_ROOT / "reports")
    base_run = json.loads((state / f"{reference_id}.json").read_text(encoding="utf-8"))
    yaml_path = state / f"{reference_id}.yaml"
    if yaml_path.exists():
        cfg = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    else:
        cfg = {
            "start_date": base_run["start_decision_date"],
            "end_date": base_run["final_decision_date"],
            "rebalance_days": base_run.get("rebalance_days") or sorted({date.fromisoformat(t["decision_date"]).day for t in base_run["timeline"][:-1]}),
            "fee_per_side_pct": base_run["fee_per_side_pct"],
            "position_cap_pct": base_run["position_cap_pct"],
            "initial_cash_krw": base_run["initial_cash_krw"],
        }
    cfg["output_prefix"] = output_prefix
    cfg["replayed_reference"] = reference_id
    cfg["overlay_mode"] = overlay_mode

    universe = base_run["universe"]
    schedule = tuple(date.fromisoformat(t["decision_date"]) for t in base_run["timeline"])
    data = load_monthly_data(settings.data_dir, schedule[0] - timedelta(days=1), universe_entity_ids=universe)
    fee_pct = float(cfg["fee_per_side_pct"])
    cap_pct = float(cfg["position_cap_pct"])
    original_orders = {row["rcept_no"]: row for row in data.supply_orders if row.get("change") == "NEW"}
    financing_terms: dict[str, dict[str, Any]] = LocalFileRepository(state)._read_json("gold_financing_terms.json", {})

    reference = {t["as_of"]: t for t in base_run["timeline"][:-1]}
    has_market_risk = "market_risk" in base_run["timeline"][0]["agents"]["no_ontology"]["input"]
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
    if base_planner is not None and review_planner is not None:
        model = base_run["model"]
        live_base = base_planner
        live_review = review_planner
    else:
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
        "self_credit_risk_passed": 0,
        "cross_pos_order_passed": 0,
        "cross_pos_cap_passed": 0,
        "group_leader_passed": 0,
        "overlay_position_reviews": 0,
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
        if overlay_mode:
            # 순수 Overlay 모드: 경로 분기 시 비온톨로지 기본 GPT를 새로 호출하지 않고 기준 주문을 그대로 적용(미보유 SELL/HOLD만 제외)
            held_ids = {p["entity_id"] for p in payload["portfolio"]["positions"]}
            replayed_actions = [
                Action.model_validate(a) for a in ref["actions"]
                if not (a["action"] in ("SELL", "HOLD") and a["entity_id"] not in held_ids)
            ]
            return ActionPlan(actions=replayed_actions), {**ref["call"], "replayed": True, "overlay_replayed": True}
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
            financing_terms=financing_terms,
            linked_window_days=linked_window_days,
            min_linked_contract_krw=min_linked_contract_krw,
            min_parent_rev_pct=min_parent_rev_pct,
            min_external_credit_eq_pct=min_external_credit_eq_pct,
        )
        # Overlay 전용 보유 종목(대조군에 없는 별도 편입 종목) 생애주기 관리: 추세 훼손 시 정리 가능하도록 검토 대상에 포함
        ref_no_onto = reference[payload["as_of"]]["agents"]["no_ontology"]
        ref_held = {p["entity_id"] for p in ref_no_onto["input"]["portfolio"]["positions"]}
        base_ids = {a.entity_id for a in base.actions}
        overlay_positions: list[dict[str, Any]] = []
        overlay_sell_allowed: dict[str, set[str]] = {}
        if overlay_mode:
            for p in payload["portfolio"]["positions"]:
                eid = p["entity_id"]
                if eid not in ref_held and eid not in base_ids:
                    overlay_positions.append({
                        **p,
                        "name": data.company_names.get(eid, eid),
                        "current_weight_pct": round(weights[eid], 2),
                    })
                    overlay_sell_allowed[eid] = {f"PRICE:{eid}"} | allowed.get(eid, set())

        if is_onto:
            for k in ("cross_risk_passed", "self_credit_risk_passed", "cross_pos_order_passed", "cross_pos_cap_passed", "group_leader_passed"):
                funnel_totals[k] += stats[k]
            if overlay_positions:
                funnel_totals["overlay_position_reviews"] += len(overlay_positions)
        if not allowed and not overlay_positions:
            return base, {**meta, "review_funnel": stats}
        if is_onto:
            funnel_totals["review_invocations"] += 1

        target_ids = set(allowed) | set(overlay_sell_allowed) | base_ids | set(weights)
        port_view = {
            **payload["portfolio"],
            "positions": [
                {**p, "current_weight_pct": round(weights[p["entity_id"]], 2)}
                for p in payload["portfolio"]["positions"]
            ],
        }
        task: dict[str, Any] = {
            k: payload[k]
            for k in ("as_of", "initial_decision", "single_stock_limit_pct", "fee_per_side_pct", "benchmark_context")
        }
        task["portfolio"] = port_view
        if "market_risk" in payload:
            task["market_risk"] = payload["market_risk"]
        task["market"] = [row for row in payload["market"] if row["entity_id"] in target_ids]
        task["financials"] = [row for row in (payload.get("financials") or ()) if row["entity_id"] in target_ids]
        task["baseline_actions"] = base.model_dump(mode="json")["actions"]
        if overlay_positions:
            task["overlay_positions"] = overlay_positions
        if is_onto:
            task["ontology"] = selected
        else:
            task["relation_facts"] = render_relation_facts(selected)

        proposal, review_meta = live_review(task)
        revisions = {}
        original = {a.entity_id: a for a in base.actions}
        for a in proposal.actions:
            if not (0 <= a.target_weight_pct <= cap_pct):
                continue
            eid = a.entity_id
            if a.action == "SELL":
                if eid not in weights:
                    continue
                # 현재 비중 이상을 목표 비중으로 주는 무체결(no-op) SELL 차단
                if a.target_weight_pct >= weights[eid] - 0.1:
                    continue
                valid_refs = allowed.get(eid, set()) | overlay_sell_allowed.get(eid, set())
                if not valid_refs.intersection(a.cited_evidence):
                    continue
            elif a.action == "HOLD":
                # 초안 BUY 취소(HOLD 0) 또는 overlay 보유 유지 시 검증된 근거 필수
                valid_refs = allowed.get(eid, set()) | overlay_sell_allowed.get(eid, set())
                if not valid_refs.intersection(a.cited_evidence):
                    continue
            else:  # BUY
                if not allowed.get(eid, set()).intersection(a.cited_evidence):
                    continue
            revisions.setdefault(eid, a)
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
        data, trade, Decimal(str(fee_pct)) / 100, model=model, mode=mode,
        decision_dates=schedule, initial_cash=Decimal(str(cfg["initial_cash_krw"])),
        position_cap=Decimal(str(cap_pct)) / 100, include_financials=True,
        include_relation_text=True, market_risk_planner=(get_market if has_market_risk else None),
    )
    if res["comparison"]["no_ontology"] != base_run["comparison"]["no_ontology"]:
        raise ValueError("기준 비온톨로지 대조군 결과가 일치하지 않습니다.")

    audit_rows = audit_opportunities(res, data)
    path_div: dict[str, dict[str, int]] = {}
    audit_sum: dict[str, dict[str, Any]] = {}
    for arm in ("ontology", "relation_text"):
        replayed_cnt = sum(1 for st in res["timeline"][:-1] if st["agents"][arm]["call"].get("replayed"))
        diverged_cnt = (len(res["timeline"]) - 1) - replayed_cnt
        path_div[arm] = {"replayed_base_rounds": replayed_cnt, "diverged_base_rounds": diverged_cnt}
        edited = [r for r in audit_rows if r["arm"] == arm and r["accepted_edits"]]
        audit_sum[arm] = {
            "edited_rounds": len(edited),
            "sum_1round_effect_krw": round(sum(r["net_effect_krw"] for r in edited)),
            "sum_to_final_effect_krw": round(sum(r.get("to_final_effect_krw", 0.0) for r in edited)),
        }

    res["replayed_reference"] = reference_id
    res["rebalance_days"] = cfg["rebalance_days"]
    res["market_and_baseline_replayed"] = True
    res["overlay_mode"] = overlay_mode
    res["linked_review_funnel"] = funnel_totals
    res["path_divergence_summary"] = path_div
    res["opportunity_audit"] = audit_rows
    res["opportunity_audit_summary"] = audit_sum
    res["decision_cutoff_comparison"] = compare_at_cutoff(res, schedule[-2])
    res["last_trade_comparison"] = compare_at_cutoff(res, date.fromisoformat(res["timeline"][-2]["execution_date"]))

    onto_as = audit_sum["ontology"]
    onto_pd = path_div["ontology"]
    mode_tag = "순수 Overlay 재현(경로분기 분산 0)" if overlay_mode else "경로분기 기본주문 재호출"
    note = (
        f"\n- 시장 판단과 기본 주문은 `{reference_id}`를 재현했습니다({mode_tag}). "
        f"연결 계열사 공시(55/57 활성 외부상장사 · 2홉/보증 RISK · XML 발행조건 · 외부보증 15%+ · 모회사 매출대비 정규화)를 주문 검토까지 개방했습니다: "
        f"검토 호출 {funnel_totals['review_invocations']}회 · 연결 RISK {funnel_totals['cross_risk_passed']}건 · "
        f"외부보증 RISK {funnel_totals['self_credit_risk_passed']}건 · 연결 자회사 수주 {funnel_totals['cross_pos_order_passed']}건 · "
        f"연결 자사주/배당 {funnel_totals['cross_pos_cap_passed']}건 · 업종/계열사 선도주 {funnel_totals['group_leader_passed']}건 · "
        f"편입종목 점검 {funnel_totals['overlay_position_reviews']}건.\n"
        f"- 직접 수정 역사실 감사(Ontology {onto_as['edited_rounds']}회): 1회차 순효과 **{onto_as['sum_1round_effect_krw']:+,}원** · "
        f"만기 유지 환산 **{onto_as['sum_to_final_effect_krw']:+,}원** · "
        f"기본주문 재현 {onto_pd['replayed_base_rounds']}회 / 경로분기 신규호출 {onto_pd['diverged_base_rounds']}회.\n\n## 최종 비교"
    )
    report_md = render_monthly_report(res).replace("\n## 최종 비교", note, 1)
    _atomic_text(out_reports / f"{output_prefix}.md", report_md)
    _atomic_text(state / f"{output_prefix}.json", json.dumps(res, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    _atomic_text(state / f"{output_prefix}.yaml", yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False))
    write_trade_csvs(res, out_reports, output_prefix)
    return res


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="연결 계열사 공시 경로를 개방한 3-way 자유 운용 기회 검토 실행")
    parser.add_argument("--reference", default="kospi50_202606_202612_50m_v44_free_paired_repeat")
    parser.add_argument("--output-prefix", default="kospi50_202606_202612_50m_v51_free_linked_overlay")
    parser.add_argument("--no-overlay", action="store_true", help="순수 Overlay 대신 기존 경로분기 기본주문 재호출 모드 사용")
    args = parser.parse_args()
    out = run_linked_opportunity_review(
        load_settings(persist_salt=False),
        reference_id=args.reference,
        output_prefix=args.output_prefix,
        overlay_mode=not args.no_overlay,
    )
    print("FUNNEL:", out["linked_review_funnel"], flush=True)
    print("PATH_DIV:", out["path_divergence_summary"], flush=True)
    print("AUDIT:", out["opportunity_audit_summary"], flush=True)
    for arm in ("no_ontology", "relation_text", "ontology"):
        row = out["comparison"][arm]
        print(f"  {arm:14s}: {row['return_pct']:+.2f}% (MDD {row['mdd_pct']:.2f}%)", flush=True)
