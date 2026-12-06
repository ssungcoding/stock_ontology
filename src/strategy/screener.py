from __future__ import annotations

from collections import defaultdict
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from src.core.config import PROJECT_ROOT
from src.strategy.market_data import MonthlyData
from src.strategy.ontology_context import (
    build_candidate_ontology_dossier,
    build_decision_input,
    known_evidence,
)
from src.strategy.portfolio_sim import make_live_planner


RANK_PROMPT = """역사적 한국 주식 포트폴리오 비교 실험입니다. 주어진 JSON의 as_of에 공개된 자료만으로
다음 리밸런싱까지 기대 수익이 높고 하방 위험이 제한적인 종목을 우선순위로 선별하세요.
1) 추세·상대강도(`return_1m_pct`, `return_3m_pct`, `ma20_gap_pct`, `ma60_gap_pct`, `drawdown_from_3m_high_pct`, `rel_1m_vs_kospi_pct`, 변동성)와 2) 재무·밸류에이션(`financials`의 영업이익률·ROE·PER·PBR·부채비율) 및 최근 공시(`recent_disclosures`)를 기본 판단 축으로 삼으세요.
외부 지식, 검색, 기준일 이후 정보를 쓰지 마세요.
정수주·거래정지 문제에 대비해 매력도순으로 중복 없이 8~12개 종목을 제시하세요. 최근 시세와 체결 가능 여부를 참고하세요.
근거로는 주어진 PRICE:<entity_id> 또는 정확한 공시 접수번호만 인용하세요.
rationale은 한국어 한 문장으로 작성하며 공시 제목은 사실 확인 자료로만 사용하세요."""


RERANK_PROMPT = """역사적 한국 주식 포트폴리오 2단계 온톨로지 그래프 감사·리랭킹 실험입니다.
주어진 JSON의 `base_candidates`는 1단계 기본 모델이 추세·재무 기준으로 선별한 상위 후보(base_rank 1~10위)입니다.
당신의 임무는 `as_of` 기준 기업관계 온톨로지(`ontology_summary`, `candidate_relations`, `candidate_linked_events`)로 이 후보들의 순위를 정밀 감사해 최종 매력도순(중복 없이 전원 재배열)으로 반환하는 것입니다.
[리랭킹 규율]
1) 기본 순위(`base_rank`)를 기본값으로 강하게 존중하세요. **한 회차에 상위 5위권 교체는 최대 1~2종목 이내의 확실한 온톨로지 근거가 있을 때만** 수행하고, 불확실하면 기존 순위를 그대로 유지하세요.
2) [지뢰 제거/강등] 상위(1~5위) 후보 중 ① `candidate_linked_events`에 `signal: "RISK"`(직접 자회사·계열사의 유상증자·CB·회생·감사의견·횡령배임 등 실질 자본희석/신용 악재)가 있거나, ② `external_credit_eq_pct >= 15%`의 과도한 외부·제3자·PF 우발채무 부담이 있는 종목만 하위(6~10위)로 강등하세요. 50% 이상 종속·해외생산법인 정상 운영보증(`subsidiary_credit_eq_pct`)이나 단순 1개월 변동성 차이만으로 기본 상위 종목을 강등하지 마세요.
3) [촉매 승격] 하위(6~10위) 후보 중 ① 연매출 대비 실질·신선한 대형 수주(`orders_to_annual_rev_pct >= 15%` 및 `fresh_30d_eok > 0`, 단 이미 1개월 +30% 이상 급등 과열 종목 제외), ② `signal: "POSITIVE"` 자회사 호재(수주·자사주 소각·배당), ③ 업종·계열사 내 뚜렷한 주도력(`rel_vs_sector_1m_pct > 5%`, `affiliate_peer_1m_ret_pct > 0`)과 무결한 신용상태가 겹치는 종목만 최대 1~2건 상위(1~5위)로 승격하세요.
4) 금융·보험·소비재·IT 등 비수주 업종은 수주 항목이 없어도 불리하게 평가하지 마세요.
5) 외부 지식·검색·기준일 이후 정보를 쓰지 말고, 주어진 PRICE:<entity_id> 또는 정확한 공시·온톨로지 접수번호만 `cited_evidence`에 인용하세요.
6) rationale은 한국어 한 문장으로 작성하며 순위 유지/승격/강등 사유를 명확히 적으세요."""


class Selection(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: str
    rationale: str
    cited_evidence: list[str]


class SelectionPlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selections: list[Selection]


def _stock_ranking(plan: SelectionPlan, payload: dict) -> list[str]:
    allowed = {row["entity_id"] for row in payload["market"]}
    return list(dict.fromkeys(
        item.entity_id for item in plan.selections
        if item.entity_id in allowed and known_evidence(payload, item.entity_id).intersection(item.cited_evidence)
    ))


def load_universe_ids(universe_file: str | Path | None = None) -> list[str]:
    path = Path(universe_file) if universe_file else (PROJECT_ROOT / "config" / "universe_kospi50.yaml")
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    cfg = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return [str(item["corp_code"]).zfill(8) for item in cfg.get("watch_universe", []) if item.get("corp_code")]


def _pct_rank_score(values: dict[str, float | None], *, higher_better: bool = True) -> dict[str, float]:
    valid = [(k, v) for k, v in values.items() if v is not None]
    if len(valid) <= 1:
        return {k: 50.0 for k in values}
    valid.sort(key=lambda pair: pair[1], reverse=not higher_better)
    n = len(valid) - 1
    ranked = {k: (idx / n) * 100.0 for idx, (k, _) in enumerate(valid)}
    return {k: ranked.get(k, 50.0) for k in values}


def build_universe_screener(data: MonthlyData, as_of: date) -> dict[str, Any]:
    """기준일(as_of) 이하 확정 데이터만으로 50종목 온톨로지 인텔리전스 스크리너를 생성."""
    payload = build_decision_input(
        data, as_of, {}, with_ontology=True, initial_decision=True, fee_pct=0.25, include_financials=True,
    )
    market_rows = payload.get("market") or []
    fin_map = {r["entity_id"]: r for r in payload.get("financials") or ()}
    onto = payload.get("ontology") or {}
    cs_map = {r["entity_id"]: r for r in onto.get("company_summaries") or ()}
    linked_events = onto.get("linked_events") or []
    le_by_target: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for le in linked_events:
        le_by_target[le["target_entity_id"]].append(le)

    # 1) 투명한 결정론적 추세·재무 기본 점수 (0~100)
    r_rel_kospi = _pct_rank_score({m["entity_id"]: m.get("rel_1m_vs_kospi_pct") for m in market_rows})
    r_ret3m = _pct_rank_score({m["entity_id"]: m.get("return_3m_pct") for m in market_rows})
    r_ma60 = _pct_rank_score({m["entity_id"]: m.get("ma60_gap_pct") for m in market_rows})
    r_low_vol = _pct_rank_score({m["entity_id"]: m.get("vol_3m_annualized_pct") for m in market_rows}, higher_better=False)
    r_opm = _pct_rank_score({m["entity_id"]: fin_map.get(m["entity_id"], {}).get("op_margin_pct") for m in market_rows})
    r_roe = _pct_rank_score({m["entity_id"]: fin_map.get(m["entity_id"], {}).get("roe_pct") for m in market_rows})
    r_pbr = _pct_rank_score(
        {m["entity_id"]: (p if (p := fin_map.get(m["entity_id"], {}).get("pbr")) and p > 0 else None) for m in market_rows},
        higher_better=False,
    )

    rows: list[dict[str, Any]] = []
    for m in market_rows:
        eid = m["entity_id"]
        fin = fin_map.get(eid, {})
        cs = cs_map.get(eid, {})
        ords = cs.get("recent_3m_supply_orders") or {}
        base_score = (
            0.25 * r_rel_kospi[eid]
            + 0.20 * r_ret3m[eid]
            + 0.15 * r_ma60[eid]
            + 0.10 * r_low_vol[eid]
            + 0.12 * r_opm[eid]
            + 0.10 * r_roe[eid]
            + 0.08 * r_pbr[eid]
        )
        # 과열 추격 패널티 (1개월 +45% 이상 급등 시 기본점수 소폭 절제)
        if (m.get("return_1m_pct") or 0.0) >= 45.0:
            base_score -= 6.0

        # 2) 온톨로지 정량 보정 점수 & 근거 태그
        onto_delta = 0.0
        onto_flags: list[dict[str, str]] = []
        ev_refs: list[str] = [m["evidence"]]
        if fin.get("receipt"):
            ev_refs.append(fin["receipt"])

        risk_cnt = int(cs.get("linked_risk_events") or 0)
        pos_cnt = int(cs.get("linked_positive_events") or 0)
        ext_cred = float(cs.get("external_credit_eq_pct") or 0.0)
        sub_cred = float(cs.get("subsidiary_credit_eq_pct") or 0.0)
        ord_rev = ords.get("orders_to_annual_rev_pct")
        fresh_30d = float(ords.get("fresh_30d_eok") or 0.0)
        rel_sec = cs.get("rel_vs_sector_1m_pct")
        aff_ret = cs.get("affiliate_peer_1m_ret_pct")

        if risk_cnt > 0:
            onto_delta -= 22.0
            onto_flags.append({"tone": "risk", "label": f"계열사 악재 {risk_cnt}건"})
            for le in le_by_target.get(eid, []):
                if le.get("signal") == "RISK":
                    ev_refs.append(le["receipt"])
        if ext_cred >= 15.0:
            onto_delta -= 18.0
            onto_flags.append({"tone": "risk", "label": f"외부보증 {ext_cred:.1f}%"})
        elif sub_cred >= 10.0:
            onto_flags.append({"tone": "neutral", "label": f"종속법인 보증 {sub_cred:.1f}%"})

        if ord_rev is not None and ord_rev >= 15.0 and fresh_30d > 0 and (m.get("return_1m_pct") or 0.0) < 30.0:
            onto_delta += 12.0
            onto_flags.append({"tone": "positive", "label": f"신선 수주 매출대비 {ord_rev:.0f}%"})
            ev_refs.extend(ords.get("evidence") or [])
        elif ord_rev is not None and ord_rev >= 10.0:
            onto_flags.append({"tone": "neutral", "label": f"3M 수주 {ord_rev:.0f}%"})
            ev_refs.extend(ords.get("evidence") or [])

        if pos_cnt > 0:
            onto_delta += 8.0
            onto_flags.append({"tone": "positive", "label": f"자회사 호재 {pos_cnt}건"})
            for le in le_by_target.get(eid, []):
                if le.get("signal") == "POSITIVE":
                    ev_refs.append(le["receipt"])

        if rel_sec is not None and rel_sec >= 5.0 and (aff_ret is None or aff_ret > 0):
            onto_delta += 5.0
            onto_flags.append({"tone": "positive", "label": f"업종대비 +{rel_sec:.1f}%p"})

        rows.append({
            "entity_id": eid,
            "name": m.get("name") or data.company_names.get(eid, eid),
            "stock_code": m.get("stock_code") or "",
            "industry_name": cs.get("industry_name") or "",
            "last_close_krw": m.get("last_close_krw"),
            "price_date": m.get("price_date"),
            "tradable": bool(m.get("tradable_at_last_market_close")),
            "return_1m_pct": m.get("return_1m_pct"),
            "return_3m_pct": m.get("return_3m_pct"),
            "ma20_gap_pct": m.get("ma20_gap_pct"),
            "ma60_gap_pct": m.get("ma60_gap_pct"),
            "drawdown_from_3m_high_pct": m.get("drawdown_from_3m_high_pct"),
            "rel_1m_vs_kospi_pct": m.get("rel_1m_vs_kospi_pct"),
            "vol_3m_annualized_pct": m.get("vol_3m_annualized_pct"),
            "sector_peer_1m_ret_pct": cs.get("sector_peer_1m_ret_pct"),
            "rel_vs_sector_1m_pct": rel_sec,
            "affiliate_peer_1m_ret_pct": aff_ret,
            "affiliate_peers_count": cs.get("affiliate_peers_count") or 0,
            "per": fin.get("per"),
            "pbr": fin.get("pbr"),
            "roe_pct": fin.get("roe_pct"),
            "op_margin_pct": fin.get("op_margin_pct"),
            "debt_ratio_pct": fin.get("debt_ratio_pct"),
            "market_cap_eok": fin.get("market_cap_eok"),
            "fin_period": fin.get("period"),
            "orders_3m_eok": ords.get("total_eok"),
            "orders_fresh_30d_eok": ords.get("fresh_30d_eok"),
            "orders_to_annual_rev_pct": ord_rev,
            "external_credit_eq_pct": ext_cred,
            "subsidiary_credit_eq_pct": sub_cred,
            "active_credit_eq_pct": float(cs.get("active_credit_equity_ratio_sum_pct") or 0.0),
            "linked_risk_events": risk_cnt,
            "linked_positive_events": pos_cnt,
            "linked_events": le_by_target.get(eid, []),
            "base_score": round(base_score, 1),
            "onto_delta": round(onto_delta, 1),
            "total_score": round(base_score + onto_delta, 1),
            "onto_flags": onto_flags,
            "evidence_refs": list(dict.fromkeys(ev_refs)),
        })

    rows.sort(key=lambda r: (r["tradable"], r["total_score"]), reverse=True)
    all_days = sorted(data.index)
    return {
        "as_of": as_of.isoformat(),
        "date_min": all_days[0].isoformat() if all_days else as_of.isoformat(),
        "date_max": all_days[-1].isoformat() if all_days else as_of.isoformat(),
        "benchmark_context": payload.get("benchmark_context") or {},
        "universe_count": len(rows),
        "linked_events": linked_events,
        "stocks": rows,
        "_payload": payload,
    }


def allocate_equal_shares(
    picks: list[dict[str, Any]],
    *,
    capital_krw: int,
    target_cash_pct: float = 20.0,
    fee_pct: float = 0.25,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """추천 상위 K종목에 대해 목표 현금 비중을 남기고 정수주 균등 매수 배분을 계산."""
    cap = Decimal(str(capital_krw))
    fee_rate = Decimal(str(fee_pct)) / Decimal("100")
    invest_budget = cap * (Decimal("100") - Decimal(str(target_cash_pct))) / Decimal("100")
    k = max(1, len(picks))
    per_slot = invest_budget / Decimal(k)

    allocated: list[dict[str, Any]] = []
    remaining_cash = cap
    total_invested = Decimal(0)
    total_fee = Decimal(0)

    for row in picks:
        px = Decimal(str(row.get("last_close_krw") or 0))
        if px <= 0:
            qty = 0
        else:
            unit_cost = px * (Decimal(1) + fee_rate)
            qty = int(min(per_slot, remaining_cash) // unit_cost)
        gross = qty * px
        fee_amt = gross * fee_rate
        remaining_cash -= (gross + fee_amt)
        total_invested += gross
        total_fee += fee_amt
        allocated.append({
            **row,
            "shares": qty,
            "allocated_krw": round(float(gross)),
            "fee_krw": round(float(fee_amt)),
            "weight_pct": round(float(gross / cap * 100), 2) if cap > 0 else 0.0,
        })

    nav = total_invested + remaining_cash
    summary = {
        "capital_krw": capital_krw,
        "invested_krw": round(float(total_invested)),
        "estimated_fee_krw": round(float(total_fee)),
        "cash_remaining_krw": round(float(remaining_cash)),
        "cash_ratio_pct": round(float(remaining_cash / nav * 100), 2) if nav > 0 else 100.0,
    }
    return allocated, summary


def run_recommendation(
    data: MonthlyData,
    as_of: date,
    *,
    capital_krw: int = 50_000_000,
    target_cash_pct: float = 20.0,
    pick_count: int = 5,
    live: bool = False,
    fee_pct: float = 0.25,
) -> dict[str, Any]:
    """2단계(Base Top-10 → Ontology 그래프 리랭킹) 실전 포트폴리오 추천 실행."""
    screener = build_universe_screener(data, as_of)
    full_payload = screener.pop("_payload")
    no_ont_payload = {k: v for k, v in full_payload.items() if k != "ontology"}
    no_ont_payload.pop("portfolio", None)
    no_ont_payload["cash_target_pct"] = target_cash_pct
    no_ont_payload["target_stock_count"] = pick_count
    stock_by_id = {r["entity_id"]: r for r in screener["stocks"]}

    base_rationale: dict[str, str] = {}
    ont_rationale: dict[str, str] = {}
    ont_evidence: dict[str, list[str]] = {}
    model_used = "deterministic-ontology-v4.1"

    if live:
        model_used, base_planner = make_live_planner(
            prompt=RANK_PROMPT, response_type=SelectionPlan, schema_name="stock_ranking_selection",
        )
        _, rerank_planner = make_live_planner(
            prompt=RERANK_PROMPT, response_type=SelectionPlan, schema_name="ontology_graph_rerank",
        )
        base_plan, _ = base_planner(no_ont_payload)
        base_ranked = [
            e for e in _stock_ranking(base_plan, no_ont_payload)
            if e in stock_by_id and stock_by_id[e]["tradable"]
        ]
        for s in base_plan.selections:
            base_rationale[s.entity_id] = s.rationale

        dossier = build_candidate_ontology_dossier(full_payload, base_ranked[: max(10, pick_count * 2)])
        ont_plan, _ = rerank_planner(dossier)
        ont_ranked = [
            e for e in _stock_ranking(ont_plan, full_payload)
            if e in stock_by_id and stock_by_id[e]["tradable"]
        ]
        for eid in base_ranked:
            if eid not in ont_ranked:
                ont_ranked.append(eid)
        for s in ont_plan.selections:
            ont_rationale[s.entity_id] = s.rationale
            known = known_evidence(full_payload, s.entity_id)
            ont_evidence[s.entity_id] = [ref for ref in s.cited_evidence if ref in known]
    else:
        tradable_rows = [r for r in screener["stocks"] if r["tradable"]]
        base_sorted = sorted(tradable_rows, key=lambda r: r["base_score"], reverse=True)
        base_top10 = base_sorted[: max(10, pick_count * 2)]
        base_ranked = [r["entity_id"] for r in base_top10]
        for r in base_top10:
            base_rationale[r["entity_id"]] = (
                f"기본 추세·재무 점수 {r['base_score']:.1f}점 "
                f"(KOSPI대비 {r['rel_1m_vs_kospi_pct'] or 0:+.1f}%p, 3M {r['return_3m_pct'] or 0:+.1f}%, PBR {r['pbr'] or '—'})"
            )
        # 결정론적 2단계 리랭커: Base Top-10 안에서 온톨로지 보정(악재 강등 · 촉매 승격) 반영
        reranked = sorted(base_top10, key=lambda r: (r["total_score"], r["base_score"]), reverse=True)
        ont_ranked = [r["entity_id"] for r in reranked]
        for r in reranked:
            flags_txt = ", ".join(f["label"] for f in r["onto_flags"]) or "특이 악재 없음(기본 순위 존중)"
            ont_rationale[r["entity_id"]] = f"온톨로지 보정 {r['onto_delta']:+.1f}점 ({flags_txt})"
            ont_evidence[r["entity_id"]] = r["evidence_refs"][:5]

    base_top_k = base_ranked[:pick_count]
    final_top_k = ont_ranked[:pick_count]
    base_rank_map = {eid: idx + 1 for idx, eid in enumerate(base_ranked)}
    final_rank_map = {eid: idx + 1 for idx, eid in enumerate(ont_ranked)}

    pick_rows = []
    for eid in final_top_k:
        row = dict(stock_by_id[eid])
        row["base_rank"] = base_rank_map.get(eid)
        row["final_rank"] = final_rank_map.get(eid)
        row["status"] = "PROMOTED" if eid not in base_top_k else "KEPT"
        row["rationale"] = ont_rationale.get(eid) or base_rationale.get(eid, "")
        row["cited_evidence"] = ont_evidence.get(eid) or row["evidence_refs"][:3]
        pick_rows.append(row)

    allocated, alloc_summary = allocate_equal_shares(
        pick_rows, capital_krw=capital_krw, target_cash_pct=target_cash_pct, fee_pct=fee_pct,
    )

    promoted = [
        {
            "entity_id": eid,
            "name": stock_by_id[eid]["name"],
            "base_rank": base_rank_map.get(eid),
            "final_rank": final_rank_map.get(eid),
            "rationale": ont_rationale.get(eid, ""),
            "cited_evidence": ont_evidence.get(eid) or stock_by_id[eid]["evidence_refs"][:3],
            "onto_flags": stock_by_id[eid]["onto_flags"],
        }
        for eid in final_top_k
        if eid not in base_top_k
    ]
    demoted = [
        {
            "entity_id": eid,
            "name": stock_by_id[eid]["name"],
            "base_rank": base_rank_map.get(eid),
            "final_rank": final_rank_map.get(eid),
            "rationale": ont_rationale.get(eid, ""),
            "cited_evidence": ont_evidence.get(eid) or stock_by_id[eid]["evidence_refs"][:3],
            "onto_flags": stock_by_id[eid]["onto_flags"],
        }
        for eid in base_top_k
        if eid not in final_top_k
    ]

    return {
        "mode": "live_gpt_2stage" if live else "deterministic_2stage",
        "model": model_used,
        "as_of": as_of.isoformat(),
        "benchmark_context": screener["benchmark_context"],
        "allocation": alloc_summary,
        "final_picks": allocated,
        "base_top_k": [
            {
                "rank": idx + 1,
                "entity_id": eid,
                "name": stock_by_id[eid]["name"],
                "kept": eid in final_top_k,
                "rationale": base_rationale.get(eid, ""),
            }
            for idx, eid in enumerate(base_top_k)
        ],
        "swaps": {"promoted": promoted, "demoted": demoted},
    }


def render_recommendation_markdown(rec: dict[str, Any]) -> str:
    alloc = rec["allocation"]
    bc = rec.get("benchmark_context") or {}
    lines = [
        f"# DART 온톨로지 2단계 AI 투자 브리프 ({rec['as_of']})",
        "",
        f"- 모드: **{rec['mode']}** · 모델: **{rec['model']}** · KOSPI: **{bc.get('kospi_close', '—')}** (1M {bc.get('kospi_return_1m_pct', '—')}%, 3M {bc.get('kospi_return_3m_pct', '—')}%)",
        f"- 자본금: **{alloc['capital_krw']:,}원** · 주식 배정: **{alloc['invested_krw']:,}원** · 잔여 현금: **{alloc['cash_remaining_krw']:,}원 ({alloc['cash_ratio_pct']:.2f}%)** · 예상 수수료: **{alloc['estimated_fee_krw']:,}원**",
        "",
        "## 최종 편입 포트폴리오",
        "",
        "| 순위 | 종목 | 상태 | 종가 | 매수 주수 | 배정 금액 | 비중 | 온톨로지 감사 사유 |",
        "|---:|---|---|---:|---:|---:|---:|---|",
    ]
    for p in rec["final_picks"]:
        st = f"승격 (#{p['base_rank']}→#{p['final_rank']})" if p["status"] == "PROMOTED" else f"유지 (#{p['base_rank']})"
        lines.append(
            f"| {p['final_rank']} | {p['name']} ({p['stock_code']}) | {st} | {p['last_close_krw']:,.0f}원 | "
            f"{p['shares']:,}주 | {p['allocated_krw']:,}원 | {p['weight_pct']:.1f}% | {p['rationale']} |"
        )
    if rec["swaps"]["demoted"] or rec["swaps"]["promoted"]:
        lines.extend(["", "## 온톨로지 그래프 감사 교체 내역", ""])
        for d in rec["swaps"]["demoted"]:
            lines.append(f"- **[강등/제외]** {d['name']} (#{d['base_rank']} → #{d['final_rank']}): {d['rationale']} · 근거 `{', '.join(d['cited_evidence'][:3])}`")
        for p in rec["swaps"]["promoted"]:
            lines.append(f"- **[승격/편입]** {p['name']} (#{p['base_rank']} → #{p['final_rank']}): {p['rationale']} · 근거 `{', '.join(p['cited_evidence'][:3])}`")
    lines.append("")
    return "\n".join(lines)
