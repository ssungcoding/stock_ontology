from __future__ import annotations

import csv
import io
import json
from collections import defaultdict
from datetime import date, timedelta
from decimal import Decimal
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict

from src.backtest.monthly_data import (
    MonthlyData,
    build_candidate_ontology_dossier,
    build_decision_input,
    load_monthly_data,
)
from src.backtest.monthly_sim import ARMS, GPT_ARMS, known_evidence, make_live_planner, summarize_traded_pnl
from src.config import PROJECT_ROOT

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

ALL_AGENT_ARMS = ("ontology", "relation_text", "no_ontology")
_SIM_CATALOG_CACHE: dict[Path, tuple[int, int, dict[str, Any] | None]] = {}

SIM_CATALOG_LABELS: dict[str, tuple[str, str]] = {
    "kospi50_202606_202612_50m_v53_free_linked_final": (
        "v5.3 최종 · 하락장 6개월 순수 Overlay 온톨로지 (5,000만 원)",
        "경로분기 0 · Ontology -6.96% (MDD -9.73%) 전 비교군 1위 · No-Ontology 대비 +1.09%p",
    ),
    "kospi50_202511_202612_1y_v53_free_linked_final": (
        "v5.3 최종 · 1년 풀사이클(상승+하락) 순수 Overlay 온톨로지 (5,000만 원)",
        "경로분기 0 · Ontology +31.13% vs No-Ontology +30.62% · 직접 수정 1회차 합계 +273만 원",
    ),
    "kospi50_202606_202612_50m_v49_free_linked_review": (
        "v4.9 · 연결 공시 경로 개방 3-way 자유 운용 (5,000만 원)",
        "55/57 활성 외부상장사 공시 완결 · 자회사 수주/소각/희석 연결 공시가 실제 주문 검토까지 도달",
    ),
    "kospi50_202606_202612_50m_v48_free_opportunity_review": (
        "v4.8 · 기회 검토 3-way 자유 운용 (5,000만 원)",
        "공통 시장위험 판단 · 관계 사실 평문 대비 온톨로지 +4.02%p · 최저 MDD -10.4%",
    ),
    "kospi50_202606_202612_50m_v47_free_source_verified_cards": (
        "v4.7 · 원문 검증 카드 3-way 자유 운용 (5,000만 원)",
        "원공시 계약기간·연환산 명목금액 검증 · Ontology -5.62% 1위 (MDD -7.1%)",
    ),
    "kospi50_202606_202612_50m_v44_free_paired": (
        "v4.4 · 페어드 3-way 자유 운용 (5,000만 원)",
        "공통 시장 판단 · Ontology -7.42% 1위 vs No-Ontology -10.14% vs 평문 -12.48%",
    ),
    "kospi50_202606_202612_50m_v42_free_market_risk": (
        "v4.2 · 시장위험 판단 도입 자유 운용 (5,000만 원)",
        "공통 MarketRiskPlan 도입 → 폭락장 손실 -5.49% / MDD -6.8% 방어",
    ),
    "kospi50_202606_202612_50m_v41_free": (
        "v4.1 · 2026.06~11/21 월 3회 자유 운용 (5,000만 원)",
        "외부/종속 보증 분리 · 50종목 균형 요약 · 단일손절 규율 · 상한 20%",
    ),
    "kospi50_202511_202612_1y_v41_rerank_matched": (
        "v4.1 · 1년 풀사이클 2단계 온톨로지 리랭커 (현금 20%)",
        "Base Top-10 → 12KB 후보 전용 온톨로지 감사(자본희석·신용 필터 + 신선 수주)",
    ),
    "kospi50_202511_202612_1y_v4_matched": (
        "v4 · 1년 풀사이클 단일프롬프트 현금통제 (현금 20%)",
        "전 50종목 균형 요약 · Top-5 원안 100% 체결 · 월별 승률 8/13(61.5%)",
    ),
    "kospi50_202511_202612_1y_v4_free": (
        "v4 · 1년 풀사이클 자유 현금 운용 (상한 20%)",
        "0~100% 자유 현금 운용 · 시장 대비 MDD 1/3 방어 (-16.0%)",
    ),
    "kospi50_202606_202612_50m_v3": (
        "v3 · 6개월 폭락장 월 3회 자유 운용 (5,000만 원)",
        "KOSPI -40% 하락장 실증 · 온톨로지 인용률 90.5% · 50균등 대비 +15.6%p",
    ),
}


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


def build_company_dossier(data: MonthlyData, entity_id: str, as_of: date) -> dict[str, Any] | None:
    """단일 기업의 PIT 재무·추세·수주·외부/종속 보증·연결 이벤트를 반환."""
    if entity_id not in data.universe:
        return None
    scr = build_universe_screener(data, as_of)
    for row in scr["stocks"]:
        if row["entity_id"] == entity_id:
            return {
                "as_of": scr["as_of"],
                "benchmark_context": scr["benchmark_context"],
                **row,
            }
    return None


def _final_prices_for_sim(data_dir: Path, raw: dict[str, Any]) -> dict[str, float] | None:
    """next_month 종가가 없는 cash-matched 실행용 최종 평가일 종가 맵."""
    tl = raw.get("timeline") or []
    if len(tl) < 2:
        return None
    sample_agent = next(iter((tl[-2].get("agents") or {}).values()), {})
    if sample_agent.get("next_month"):
        return None
    final_dt = str(raw.get("final_valuation_date") or tl[-1].get("execution_date") or "")[:10]
    px_path = data_dir / "state" / "gold_prices.parquet"
    if not final_dt or not px_path.exists():
        return None
    import pandas as pd

    df = pd.read_parquet(px_path, columns=["entity_id", "trade_date", "adj_close"])
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.strftime("%Y-%m-%d")
    sub = df[df["trade_date"] <= final_dt].sort_values("trade_date").drop_duplicates("entity_id", keep="last")
    return {str(r.entity_id): float(r.adj_close) for r in sub.itertuples(index=False) if r.adj_close > 0}


def _compute_traded_pnl_summary(
    raw: dict[str, Any], *, final_prices: dict[str, float] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """보유 종목 + 전량 매도(0주) 포함 전체 거래 종목 실현/평가 손익 집계(monthly_sim 단일 기준 공유)."""
    comp = raw.get("comparison") or {}
    return {
        arm: summarize_traded_pnl(raw, arm, final_prices=final_prices)
        for arm in ALL_AGENT_ARMS
        if arm in comp
    }


def _parse_sim_catalog_entry(p: Path) -> dict[str, Any] | None:
    sim_id = p.stem
    if sim_id.endswith("_mock"):
        return None
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None
    if raw.get("mode") != "live" or "comparison" not in raw or "timeline" not in raw:
        return None
    comp = raw["comparison"]
    label, subtitle = SIM_CATALOG_LABELS.get(sim_id, (sim_id, f"{raw.get('model', '')} 실전 시뮬레이션"))
    tl = raw["timeline"]
    return {
        "sim_id": sim_id,
        "label": label,
        "subtitle": subtitle,
        "model": raw.get("model", ""),
        "start_date": tl[0]["decision_date"] if tl else "",
        "end_date": raw.get("final_valuation_date") or (tl[-1]["execution_date"] if tl else ""),
        "rounds": max(0, len(tl) - 1),
        "initial_equity_krw": raw.get("initial_equity_krw") or raw.get("initial_cash_krw") or 0,
        "cash_mode": "matched" if "cash_target_pct" in raw else "free",
        "ontology_rerank": bool(raw.get("ontology_rerank", False)),
        "has_relation_text": "relation_text" in comp,
        "ontology_return_pct": round(float(comp["ontology"]["return_pct"]), 2),
        "no_ontology_return_pct": round(float(comp["no_ontology"]["return_pct"]), 2),
        "relation_text_return_pct": round(float(comp["relation_text"]["return_pct"]), 2) if "relation_text" in comp else None,
        "ontology_mdd_pct": round(float(comp["ontology"]["mdd_pct"]), 2),
        "no_ontology_mdd_pct": round(float(comp["no_ontology"]["mdd_pct"]), 2),
    }


def discover_simulations(data_dir: Path) -> list[dict[str, Any]]:
    """저장된 워크포워드 시뮬레이션 결과 목록을 최신·대표 순으로 반환(mtime 캐싱)."""
    state_dir = data_dir / "state"
    if not state_dir.exists():
        return []
    priority = list(SIM_CATALOG_LABELS.keys())
    found: list[dict[str, Any]] = []
    for p in sorted(state_dir.glob("kospi50_*.json")):
        try:
            st = p.stat()
        except OSError:
            continue
        resolved = p.resolve()
        cached = _SIM_CATALOG_CACHE.get(resolved)
        if cached is not None and cached[0] == st.st_mtime_ns and cached[1] == st.st_size:
            entry = cached[2]
        else:
            entry = _parse_sim_catalog_entry(p)
            _SIM_CATALOG_CACHE[resolved] = (st.st_mtime_ns, st.st_size, entry)
        if entry is not None:
            found.append({**entry, "_order": priority.index(entry["sim_id"]) if entry["sim_id"] in priority else 999})
    found.sort(key=lambda x: (x["_order"], x["sim_id"]))
    for item in found:
        item.pop("_order", None)
    return found


def load_simulation_detail(data_dir: Path, sim_id: str) -> dict[str, Any] | None:
    """특정 시뮬레이션의 4~5전략 일별 곡선·교체 인과·전체 종목 손익·회차 타임라인을 로드."""
    safe_id = Path(sim_id).name
    path = data_dir / "state" / f"{safe_id}.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    names = raw.get("company_names") or {}
    tl = raw.get("timeline") or []
    comp = raw.get("comparison") or {}
    init_eq = float(raw.get("initial_equity_krw") or raw.get("initial_cash_krw") or 50_000_000)
    is_matched = "cash_target_pct" in raw
    label, subtitle = SIM_CATALOG_LABELS.get(safe_id, (safe_id, ""))

    # 전략 비교표 + 위험조정비(Ret/|MDD|) (3-way relation_text 자동 포함)
    arm_order = (*ALL_AGENT_ARMS, "kospi", "equal_weight")
    arm_cards = []
    for arm in arm_order:
        if arm not in comp:
            continue
        c = comp[arm]
        ret = float(c["return_pct"])
        mdd = float(c["mdd_pct"])
        arm_cards.append({
            "arm": arm,
            "label": f"{len(raw.get('universe') or [])}종목 균등" if arm == "equal_weight" else ARMS.get(arm, arm),
            "final_krw": round(float(c["final_krw"])),
            "return_pct": round(ret, 2),
            "mdd_pct": round(mdd, 2),
            "ret_to_mdd": round(ret / abs(mdd), 2) if mdd else 0.0,
            "fees_krw": round(float(c.get("fees_krw") or 0)),
        })

    # 일별 수익률 곡선 (%) — free(trade_date) & matched(date) 모두 호환
    daily_series = []
    for row in raw.get("daily_nav") or ():
        dt_str = row.get("date") or row.get("trade_date")
        if not dt_str:
            continue
        assets = row.get("asset_krw") or {}
        pt: dict[str, Any] = {"date": dt_str}
        for arm in arm_order:
            if arm in assets and init_eq > 0:
                pt[arm] = round((float(assets[arm]) / init_eq - 1.0) * 100.0, 2)
        daily_series.append(pt)
    if daily_series and all("kospi" not in pt for pt in daily_series):
        bench_path = data_dir / "state" / "gold_benchmark.parquet"
        if bench_path.exists():
            import pandas as pd

            bdf = pd.read_parquet(bench_path)
            kdf = bdf[bdf["index_code"] == "KOSPI"].sort_values("trade_date")
            kmap = {str(r.trade_date)[:10]: float(r.close_val) for r in kdf.itertuples(index=False) if r.close_val > 0}
            base_k = kmap.get(daily_series[0]["date"])
            if base_k and base_k > 0:
                for pt in daily_series:
                    kv = kmap.get(pt["date"])
                    if kv:
                        pt["kospi"] = round((kv / base_k - 1.0) * 100.0, 2)

    # 회차별 타임라인 & 2단계/연결공시 교체 인과표 (3-way relation_text 포함)
    has_txt = "relation_text" in comp
    audit_by_round: dict[tuple[str, str], dict[str, Any]] = {
        (row["decision_date"], row["arm"]): row for row in raw.get("opportunity_audit") or ()
    }
    rounds_out = []
    swaps_out = []
    ont_wins = 0
    for i, step in enumerate(tl[:-1]):
        agents = step.get("agents") or {}
        rt: float | None = None
        pos_t: list[dict[str, Any]] = []
        cash_t: float | None = None
        if is_matched:
            ro = float((step.get("next_period_return_pct") or {}).get("ontology", 0.0))
            rn = float((step.get("next_period_return_pct") or {}).get("no_ontology", 0.0))
            pos_o = (agents.get("ontology", {}).get("portfolio") or {}).get("positions") or []
            pos_n = (agents.get("no_ontology", {}).get("portfolio") or {}).get("positions") or []
            cash_o = float((step.get("cash_pct") or {}).get("ontology", 0.0))
            cash_n = float((step.get("cash_pct") or {}).get("no_ontology", 0.0))
        else:
            nxt = tl[i + 1].get("pre_trade_asset_krw") or tl[i + 1].get("asset_krw") or {}
            cur = step.get("asset_krw") or {}
            ro = (float(nxt.get("ontology", 0)) / float(cur.get("ontology", 1)) - 1.0) * 100.0
            rn = (float(nxt.get("no_ontology", 0)) / float(cur.get("no_ontology", 1)) - 1.0) * 100.0
            pa_o = agents.get("ontology", {}).get("portfolio_after_trade") or {}
            pa_n = agents.get("no_ontology", {}).get("portfolio_after_trade") or {}
            pos_o = pa_o.get("positions") or []
            pos_n = pa_n.get("positions") or []
            cash_o = float(pa_o.get("cash_krw", 0)) / max(1.0, float(pa_o.get("asset_krw", 1))) * 100.0
            cash_n = float(pa_n.get("cash_krw", 0)) / max(1.0, float(pa_n.get("asset_krw", 1))) * 100.0
            if has_txt and "relation_text" in cur:
                rt = (float(nxt.get("relation_text", 0)) / float(cur.get("relation_text", 1)) - 1.0) * 100.0
                pa_t = agents.get("relation_text", {}).get("portfolio_after_trade") or {}
                pos_t = pa_t.get("positions") or []
                cash_t = float(pa_t.get("cash_krw", 0)) / max(1.0, float(pa_t.get("asset_krw", 1))) * 100.0
        if ro > rn:
            ont_wins += 1

        ids_o = [p["entity_id"] for p in pos_o]
        ids_n = [p["entity_id"] for p in pos_n]
        round_row: dict[str, Any] = {
            "decision_date": step["decision_date"],
            "execution_date": step["execution_date"],
            "ont_holdings": [f"{names.get(p['entity_id'], p['entity_id'])} {p['quantity']}주" for p in pos_o],
            "no_holdings": [f"{names.get(p['entity_id'], p['entity_id'])} {p['quantity']}주" for p in pos_n],
            "cash_o_pct": round(cash_o, 1),
            "cash_n_pct": round(cash_n, 1),
            "next_ret_o_pct": round(ro, 2),
            "next_ret_n_pct": round(rn, 2),
            "diff_pp": round(ro - rn, 2),
        }
        if has_txt and rt is not None and cash_t is not None:
            round_row["txt_holdings"] = [f"{names.get(p['entity_id'], p['entity_id'])} {p['quantity']}주" for p in pos_t]
            round_row["cash_t_pct"] = round(cash_t, 1)
            round_row["next_ret_t_pct"] = round(rt, 2)
            round_row["diff_o_vs_t_pp"] = round(ro - rt, 2)
        rounds_out.append(round_row)

        if is_matched:
            added = [e for e in ids_o if e not in ids_n]
            dropped = [e for e in ids_n if e not in ids_o]
            sel_map = {s["entity_id"]: s for s in agents.get("ontology", {}).get("selections") or ()}
            swaps_out.append({
                "decision_date": step["decision_date"],
                "promoted": [
                    {"entity_id": e, "name": names.get(e, e), "rationale": sel_map.get(e, {}).get("rationale", "")}
                    for e in added
                ],
                "demoted": [
                    {"entity_id": e, "name": names.get(e, e), "rationale": sel_map.get(e, {}).get("rationale", "")}
                    for e in dropped
                ],
                "diff_pp": round(ro - rn, 2),
                "unchanged": not (added or dropped),
            })
        else:
            edits = ((agents.get("ontology") or {}).get("call") or {}).get("accepted_edits") or []
            if edits:
                audit_row = audit_by_round.get((step["decision_date"], "ontology"))
                promoted_e = []
                demoted_e = []
                for ed in edits:
                    eid = ed["entity_id"]
                    cite = ", ".join(ed.get("cited_evidence") or [])
                    detail_txt = f"목표 {ed['target_weight_pct']:g}% · {ed.get('rationale', '')}" + (f" ({cite})" if cite else "")
                    entry_e = {"entity_id": eid, "name": names.get(eid, eid), "rationale": detail_txt}
                    if ed["action"] == "SELL":
                        demoted_e.append(entry_e)
                    else:
                        promoted_e.append(entry_e)
                swaps_out.append({
                    "decision_date": step["decision_date"],
                    "promoted": promoted_e,
                    "demoted": demoted_e,
                    "diff_pp": round(ro - rn, 2),
                    "net_effect_krw": round(float(audit_row["net_effect_krw"])) if audit_row else None,
                    "unchanged": False,
                })

    final_prices = _final_prices_for_sim(data_dir, raw)
    return {
        "sim_id": safe_id,
        "label": label,
        "subtitle": subtitle,
        "model": raw.get("model", ""),
        "cash_mode": "matched" if is_matched else "free",
        "ontology_rerank": bool(raw.get("ontology_rerank", False)),
        "has_relation_text": has_txt,
        "initial_equity_krw": round(init_eq),
        "final_valuation_date": raw.get("final_valuation_date", ""),
        "rounds_count": max(0, len(tl) - 1),
        "ont_monthly_wins": ont_wins,
        "exact_topk_rounds": raw.get("exact_topk_rounds"),
        "ontology_citation": raw.get("ontology_citation"),
        "arm_cards": arm_cards,
        "daily_series": daily_series,
        "rounds": rounds_out,
        "swaps": swaps_out,
        "traded_pnl": _compute_traded_pnl_summary(raw, final_prices=final_prices),
    }


def export_simulation_csv_bytes(data_dir: Path, sim_id: str, arm: str) -> bytes | None:
    """저장된 시뮬레이션 JSON에서 엑셀 호환 UTF-8 BOM 거래내역 CSV를 즉석 생성."""
    if arm not in ALL_AGENT_ARMS:
        return None
    safe_id = Path(sim_id).name
    path = data_dir / "state" / f"{safe_id}.json"
    if not path.exists():
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    if arm not in (raw.get("comparison") or {}):
        return None
    tl = (raw.get("timeline") or [])[:-1]
    names = raw.get("company_names") or {}
    present_arms = [a for a in ALL_AGENT_ARMS if a in (raw.get("comparison") or {})]
    traded_ids: list[str] = []
    for step in tl:
        for a in present_arms:
            for fl in (step.get("agents") or {}).get(a, {}).get("fills") or ():
                if fl["entity_id"] not in traded_ids:
                    traded_ids.append(fl["entity_id"])
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["체결일", *[names.get(e, e) for e in traded_ids], "거래후_현금(원)", "거래후_총자산(원)"])
    for step in tl:
        qty_map = {e: 0 for e in traded_ids}
        agent = (step.get("agents") or {}).get(arm) or {}
        for fl in agent.get("fills") or ():
            qty_map[fl["entity_id"]] += int(fl["quantity"]) * (1 if fl["action"] == "BUY" else -1)
        pa = agent.get("portfolio_after_trade") or agent.get("portfolio") or {}
        w.writerow([
            step["execution_date"],
            *[qty_map[e] for e in traded_ids],
            round(pa.get("cash_krw", 0.0)),
            round(pa.get("asset_krw", 0.0)),
        ])
    if tl:
        last_pa = ((tl[-1].get("agents") or {}).get(arm, {}).get("portfolio_after_trade")
                   or (tl[-1].get("agents") or {}).get(arm, {}).get("portfolio") or {})
        final_pos = {p["entity_id"]: p["quantity"] for p in last_pa.get("positions") or ()}
        final_nav = round(raw["timeline"][-1]["asset_krw"][arm])
        final_cash = round(last_pa.get("cash_krw", 0.0))
        final_dt = str(raw.get("final_valuation_date", ""))[-5:]
        w.writerow([f"최종보유({final_dt})", *[final_pos.get(e, 0) for e in traded_ids], final_cash, final_nav])
    return buf.getvalue().encode("utf-8-sig")
