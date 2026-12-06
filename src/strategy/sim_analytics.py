from __future__ import annotations

import csv
import io
import json
from datetime import date
from pathlib import Path
from typing import Any

from src.strategy.market_data import MonthlyData
from src.strategy.reporting import ARMS, GPT_ARMS, summarize_traded_pnl
from src.strategy.screener import build_universe_screener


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
