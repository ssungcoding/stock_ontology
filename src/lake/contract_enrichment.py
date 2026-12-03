from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from ontology.validator import CreditContractNode, DisclosureEventNode, EntityNode
from src.config import PROJECT_ROOT, Settings
from src.db_repo import LocalFileRepository
from src.graph.neo4j_sync import InMemoryGraphStore, is_contract_active
from src.ingestion.opendart import OpenDartClient, save_bronze_parquet
from src.lake.contract_parser import (
    apply_bitemporal_contract_revisions,
    classify_credit_contract_title,
    induty_code_to_name,
    parse_credit_contract_xml,
)
from src.lake.entity_linking import EntityLinker


def _calc_20d_return_pct(prices_df: pd.DataFrame, entity_id: str, event_date: date) -> float | None:
    """프로젝트 백테스트 기준과 동일하게 공시 다음 체결 가능일(T+1 유예) 진입 후 정확히 20거래일 수익률 계산."""
    if prices_df.empty:
        return None
    sub = prices_df[prices_df["entity_id"] == entity_id].sort_values("trade_date").reset_index(drop=True)
    if sub.empty:
        return None
    after = sub[sub["trade_date"] > event_date].reset_index(drop=True)
    if after.empty:
        return None
    has_tradable = "is_tradable" in after.columns
    entry_pos: int | None = None
    for idx in range(len(after)):
        if not has_tradable or bool(after.iloc[idx]["is_tradable"]):
            entry_pos = idx
            break
    if entry_pos is None or entry_pos + 20 >= len(after):
        return None
    entry = float(after.iloc[entry_pos]["adj_close"])
    exit_px = float(after.iloc[entry_pos + 20]["adj_close"])
    if entry <= 0:
        return None
    return round((exit_px / entry - 1.0) * 100.0, 2)


def build_credit_contract_poc(
    graph: InMemoryGraphStore,
    events: list[DisclosureEventNode],
    prices_df: pd.DataFrame,
    as_of_date: date,
    parse_stats: dict[str, Any],
) -> dict[str, Any]:
    """1홉 채무보증·금전대여 실증 비교: 확정(OK) 계약만 집계하고 NEEDS_REVIEW는 별도 분리."""
    active_contracts = [c for c in graph.contracts.values() if is_contract_active(c, as_of_date, require_verified=True)]
    active_review_contracts = [
        c
        for c in graph.contracts.values()
        if c.parse_status != "OK" and is_contract_active(c, as_of_date, require_verified=False)
    ]
    unique_active_keys = len({c.contract_key for c in active_contracts})

    # 1) 모든 활성 계약의 채무자/차입자에 대해 1홉 리스크 전이 비교 (지분·임원만 vs 보증·대여 포함)
    counterparties = sorted({c.counterparty_entity_id for c in active_contracts})
    equity_only_pairs: set[tuple[str, str]] = set()
    with_credit_pairs: set[tuple[str, str]] = set()
    newly_discovered: list[dict[str, Any]] = []
    quantified_existing: list[dict[str, Any]] = []

    best_contract_by_pair: dict[tuple[str, str], CreditContractNode] = {}
    for c in active_contracts:
        pair = (c.counterparty_entity_id, c.provider_entity_id)
        prev = best_contract_by_pair.get(pair)
        if prev is None or (c.amount_krw or 0) > (prev.amount_krw or 0):
            best_contract_by_pair[pair] = c

    for cp_id in counterparties:
        base_hits = {
            e.target_entity_id
            for e in graph.query_multihop_exposure(cp_id, as_of_date=as_of_date, max_hops=1, include_contracts=False)
        }
        full_hits = graph.query_multihop_exposure(cp_id, as_of_date=as_of_date, max_hops=1, include_contracts=True)
        for tid in base_hits:
            equity_only_pairs.add((cp_id, tid))
        for exp in full_hits:
            tid = exp.target_entity_id
            with_credit_pairs.add((cp_id, tid))
            c = best_contract_by_pair.get((cp_id, tid))
            if c is None:
                continue
            prov_ent = graph.entities.get(tid)
            cp_ent = graph.entities.get(cp_id)
            rec = {
                "contract_type": c.contract_type,
                "contract_type_kr": "채무보증" if c.contract_type == "DEBT_GUARANTEE" else "금전대여",
                "counterparty_id": cp_id,
                "counterparty_name": cp_ent.entity_name if cp_ent else c.counterparty_raw_name,
                "counterparty_type": cp_ent.entity_type if cp_ent else "UnlistedEntity",
                "provider_id": tid,
                "provider_name": prov_ent.entity_name if prov_ent else c.provider_raw_name,
                "provider_stock_code": prov_ent.stock_code if prov_ent else None,
                "provider_industry": prov_ent.industry_name if prov_ent else None,
                "creditor_name": c.creditor_name or "",
                "amount_krw": c.amount_krw,
                "amount_eok": round(c.amount_krw / 100_000_000, 1) if c.amount_krw else None,
                "equity_ratio_pct": c.equity_ratio_pct,
                "valid_from": c.valid_from.isoformat(),
                "valid_to": c.valid_to.isoformat() if c.valid_to else None,
                "disclosed_from": c.disclosed_from.isoformat(),
                "rcept_no": c.rcept_no,
                "match_stage": c.match_stage,
                "path_str": exp.path_str,
            }
            if tid not in base_hits:
                newly_discovered.append(rec)
            else:
                quantified_existing.append(rec)

    newly_discovered.sort(key=lambda x: -(x["amount_krw"] or 0))
    quantified_existing.sort(key=lambda x: -(x["amount_krw"] or 0))

    # 2) 실제 악재 공시(회생·감사의견·유증·합병분할) 발생 시점 기준 1홉 보증/대여 노출 vs 동일 업종 미연결 기업 수익률 비교
    adverse_codes = {"REHAB_FILING", "AUDIT_NON_CLEAN", "PAID_IN_CAPITAL", "MERGER_SPLIT", "DILUTIVE_CB_BW"}
    event_comparisons: list[dict[str, Any]] = []
    by_industry: dict[str, list[EntityNode]] = {}
    for ent in graph.entities.values():
        if ent.entity_type == "Company" and ent.stock_code and ent.induty_code:
            by_industry.setdefault(ent.induty_code[:2], []).append(ent)

    for ev in events:
        if ev.event_code not in adverse_codes:
            continue
        base_exps = {
            e.target_entity_id
            for e in graph.query_multihop_exposure(ev.entity_id, as_of_date=ev.disclosed_date, max_hops=1, include_contracts=False)
        }
        full_exps = graph.query_multihop_exposure(ev.entity_id, as_of_date=ev.disclosed_date, max_hops=1, include_contracts=True)
        full_exp_ids = {e.target_entity_id for e in full_exps} | {ev.entity_id}
        credit_hits = [e for e in full_exps if ("채무보증" in e.path_str or "금전대여" in e.path_str)]
        if not credit_hits:
            continue
        src_ent = graph.entities.get(ev.entity_id)
        for hit in credit_hits:
            tgt_ent = graph.entities.get(hit.target_entity_id)
            if tgt_ent is None or not tgt_ent.stock_code:
                continue
            tgt_ret = _calc_20d_return_pct(prices_df, tgt_ent.entity_id, ev.disclosed_date)
            peer_rets: list[float] = []
            if tgt_ent.induty_code:
                for peer in by_industry.get(tgt_ent.induty_code[:2], []):
                    # 지분·임원·보증·대여 어느 경로로든 해당 사건에 노출된 기업은 '미연결' 비교군에서 제외
                    if peer.entity_id in full_exp_ids or peer.entity_id in base_exps:
                        continue
                    pr = _calc_20d_return_pct(prices_df, peer.entity_id, ev.disclosed_date)
                    if pr is not None:
                        peer_rets.append(pr)
            peer_avg = round(sum(peer_rets) / len(peer_rets), 2) if peer_rets else None
            event_comparisons.append(
                {
                    "rcept_no": ev.rcept_no,
                    "disclosed_date": ev.disclosed_date.isoformat(),
                    "event_code": ev.event_code,
                    "source_name": src_ent.entity_name if src_ent else ev.entity_id,
                    "target_name": tgt_ent.entity_name,
                    "target_industry": tgt_ent.industry_name or "미분류",
                    "newly_found_by_credit": hit.target_entity_id not in base_exps,
                    "path_str": hit.path_str,
                    "target_20d_ret_pct": tgt_ret,
                    "industry_peer_20d_ret_pct": peer_avg,
                    "industry_peer_count": len(peer_rets),
                }
            )

    # 3) 업종 분포 요약
    sector_counts: dict[str, int] = {}
    for ent in graph.entities.values():
        if ent.entity_type == "Company" and ent.stock_code and ent.industry_name:
            sector_counts[ent.industry_name] = sector_counts.get(ent.industry_name, 0) + 1

    review_samples = [
        {
            "contract_type_kr": "채무보증" if c.contract_type == "DEBT_GUARANTEE" else "금전대여",
            "provider_raw_name": c.provider_raw_name,
            "counterparty_raw_name": c.counterparty_raw_name,
            "rcept_no": c.rcept_no,
            "match_stage": c.match_stage,
            "parse_status": c.parse_status,
            "is_amendment": c.is_amendment,
        }
        for c in active_review_contracts[:15]
    ]

    return {
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
        "as_of_date": as_of_date.isoformat(),
        "parse_stats": parse_stats,
        "summary": {
            "total_contract_versions": len(graph.contracts),
            "active_contract_versions": len(active_contracts),
            "active_unique_contracts": unique_active_keys,
            "active_needs_review_count": len(active_review_contracts),
            "active_guarantees": sum(1 for c in active_contracts if c.contract_type == "DEBT_GUARANTEE"),
            "active_loans": sum(1 for c in active_contracts if c.contract_type == "MONEY_LOAN"),
            "equity_only_1hop_pairs": len(equity_only_pairs),
            "with_credit_1hop_pairs": len(with_credit_pairs),
            "newly_discovered_by_credit_count": len(newly_discovered),
            "quantified_existing_equity_count": len(quantified_existing),
            "historical_event_matches": len(event_comparisons),
        },
        "sector_counts": dict(sorted(sector_counts.items(), key=lambda kv: -kv[1])),
        "newly_discovered_top": newly_discovered[:20],
        "quantified_existing_top": quantified_existing[:20],
        "needs_review_samples": review_samples,
        "event_industry_comparisons": event_comparisons[:20],
    }


def _flat(s: Any) -> str:
    return " ".join(str(s or "").split())


def _write_poc_markdown(poc: dict[str, Any], out_path: Path) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ps = poc["parse_stats"]
    sm = poc["summary"]
    lines = [
        "# 채무보증·금전대여 1홉 확장 & 동일 업종 비교 실증 리포트",
        "",
        f"- **생성 시각**: {poc['generated_at']} (기준일 `{poc['as_of_date']}`)",
        f"- **Bronze 후보 공시**: 총 {ps['candidates_total']}건 (채무보증 {ps['guarantee_candidates']}건 · 금전대여 {ps['loan_candidates']}건)",
        f"- **원문 XML 추출 결과**: 정상 확정(`OK`) **{ps['parsed_ok']}건 ({ps.get('parse_ok_rate_pct', 0.0):.1f}%)** · 검수 필요(`NEEDS_REVIEW`) {ps['parsed_needs_review']}건 · 미파싱 {ps['parse_failed']}건 (검수 포함 추출률 {ps['parse_success_rate_pct']:.1f}%)",
        f"- **정정공시 병합 후 계약 이력**: 총 {sm['total_contract_versions']}개 버전 → 기준일 확정(`OK`) 유효 계약 **{sm['active_unique_contracts']}건** (채무보증 {sm['active_guarantees']}건 · 금전대여 {sm['active_loans']}건) · 검수 대기(집계 제외) {sm.get('active_needs_review_count', 0)}건",
        f"- **업종(`induty_code`) 부여 상장사**: {ps['companies_with_industry']}개사",
        "",
        "## 1. 기준일 1홉 연결 비교 (지분·임원 그래프만 vs 확정 보증·대여 추가)",
        "",
        f"- **기존(지분·임원만) 1홉 연결 쌍**: {sm['equity_only_1hop_pairs']}쌍",
        f"- **확장(확정 보증·대여 추가) 1홉 연결 쌍**: **{sm['with_credit_1hop_pairs']}쌍**",
        f"  - 기존 지분·임원 그래프에서 미확인 → **보증·대여로 새로 연결된 노출**: **{sm['newly_discovered_by_credit_count']}쌍**",
        f"  - 기존 지분 연결에 **구체적 보증·대여 금액·자기자본비율이 추가된 노출**: **{sm['quantified_existing_equity_count']}쌍**",
        "",
        "### 기존 지분·임원 그래프에서 미확인 → 보증·대여로 추가 연결된 확정(`OK`) Top 10",
        "",
        "| 구분 | 채무자/차입자 | 노출 보증인/대여자 | 업종 | 금액(억원) | 자기자본대비(%) | 계약기간 | 공시번호 |",
        "|---|---|---|---|---:|---:|---|---|",
    ]
    if poc["newly_discovered_top"]:
        for r in poc["newly_discovered_top"][:10]:
            amt = f"{r['amount_eok']:,.1f}" if r["amount_eok"] is not None else "-"
            eqr = f"{r['equity_ratio_pct']:.2f}%" if r["equity_ratio_pct"] is not None else "-"
            period = f"{r['valid_from']}~{r['valid_to'] or '진행중'}"
            lines.append(
                f"| {r['contract_type_kr']} | {_flat(r['counterparty_name'])} | {_flat(r['provider_name'])} | "
                f"{_flat(r['provider_industry'] or '-')} | {amt} | {eqr} | {period} | `{r['rcept_no']}` |"
            )
    else:
        lines.append("| - | 신규 단독 노출 없음 (모든 보증·대여가 기존 지분 연결 위에서 금액 정량화됨) | - | - | - | - | - | - |")

    lines.extend(
        [
            "",
            "### 기존 지분 연결 위 금액·계약 근거가 추가된 핵심 노출 Top 10",
            "",
            "| 구분 | 채무자/차입자 | 보증인/대여자 | 채권자 | 금액(억원) | 자기자본대비(%) | 계약기간 | 공시번호 |",
            "|---|---|---|---|---:|---:|---|---|",
        ]
    )
    for r in poc["quantified_existing_top"][:10]:
        amt = f"{r['amount_eok']:,.1f}" if r["amount_eok"] is not None else "-"
        eqr = f"{r['equity_ratio_pct']:.2f}%" if r["equity_ratio_pct"] is not None else "-"
        period = f"{r['valid_from']}~{r['valid_to'] or '진행중'}"
        cred = _flat(r["creditor_name"] or "-")[:28]
        lines.append(
            f"| {r['contract_type_kr']} | {_flat(r['counterparty_name'])} | {_flat(r['provider_name'])} | "
            f"{cred} | {amt} | {eqr} | {period} | `{r['rcept_no']}` |"
        )

    lines.extend(
        [
            "",
            "## 2. 실제 악재 공시 × 보증/대여 노출 기업 vs 동일 업종 미연결 기업 비교 (T+1 체결 가능일 진입 · 정확히 20거래일)",
            "",
            "| 공시일 | 사건 | 공시 기업 | 노출 보증인/대여자 | 업종 | 노출기업 20일 수익률 | 동일업종 미연결 평균(N) | 연결 경로 |",
            "|---|---|---|---|---|---:|---:|---|",
        ]
    )
    if poc["event_industry_comparisons"]:
        for r in poc["event_industry_comparisons"][:15]:
            t_ret = f"{r['target_20d_ret_pct']:+.2f}%" if r["target_20d_ret_pct"] is not None else "N/A"
            p_ret = (
                f"{r['industry_peer_20d_ret_pct']:+.2f}% ({r['industry_peer_count']}사)"
                if r["industry_peer_20d_ret_pct"] is not None
                else "비교표본 없음"
            )
            lines.append(
                f"| {r['disclosed_date']} | `{r['event_code']}` | {r['source_name']} | {r['target_name']} | "
                f"{r['target_industry']} | {t_ret} | {p_ret} | {r['path_str']} |"
            )
    else:
        lines.append("| - | 현재 수집된 상장사 악재 공시 중 1홉 보증·대여 채무자와 직접 일치한 과거 사건 0건 (해외/비상장 자회사 채무자 비중이 높음) | - | - | - | - | - | - |")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def run_contract_enrichment(
    settings: Settings,
    max_docs: int = 400,
    data_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """Bronze 공시 목록에서 채무보증·금전대여 원문 XML + 기업개황(induty_code)을 수집·파싱해 온톨로지 확장."""
    base_data = data_dir or settings.data_dir
    base_reports = reports_dir or (PROJECT_ROOT / "reports")
    bronze_dir = base_data / "bronze" / "opendart"
    docs_cache_dir = bronze_dir / "documents"
    local_repo = LocalFileRepository(base_data / "state")

    entities, persons, holdings, tenures, events, gold_prices, bench_df = local_repo.load_gold()
    if not entities:
        raise RuntimeError("Gold 상태가 비어 있습니다. 먼저 `backfill --mode live`를 실행하세요.")

    disc_path = bronze_dir / "disclosures.parquet"
    corp_master_path = bronze_dir / "corp_master.parquet"
    if not disc_path.exists() or not corp_master_path.exists():
        raise RuntimeError("Bronze disclosures.parquet 또는 corp_master.parquet이 없습니다.")

    disc_df = pd.read_parquet(disc_path)
    if "corp_name" in disc_df.columns:
        disc_df = disc_df[disc_df["corp_name"].notna()]
    corp_master = pd.read_parquet(corp_master_path).to_dict(orient="records")
    linker = EntityLinker(corp_master)
    client = OpenDartClient(settings.opendart_api_key)

    # 1) 상장사 기업개황(company.json) 수집 (로컬 Bronze 캐시 우선) → induty_code/industry_name 부여
    overview_path = bronze_dir / "company_overview.parquet"
    overview_map: dict[str, dict[str, Any]] = {}
    if overview_path.exists():
        for row in pd.read_parquet(overview_path).to_dict(orient="records"):
            overview_map[str(row.get("corp_code") or "")] = row

    listed_ids = [e.entity_id for e in entities if e.entity_type == "Company" and e.stock_code]
    missing_ov = [cid for cid in listed_ids if cid not in overview_map]
    if missing_ov:
        print(f"[1/3] 상장사 {len(missing_ov)}개사 기업개황(induty_code) 수집 중...", flush=True)
        new_ov_rows: list[dict[str, Any]] = []

        def _fetch_ov(cid: str) -> dict[str, Any]:
            try:
                return client.fetch_company_overview(cid)
            except Exception:
                return {}

        with ThreadPoolExecutor(max_workers=6) as pool:
            for res in pool.map(_fetch_ov, missing_ov):
                if res and res.get("corp_code"):
                    overview_map[str(res["corp_code"])] = res
                    new_ov_rows.append(res)
        if new_ov_rows:
            save_bronze_parquet(new_ov_rows, overview_path, ["corp_code"])

    entity_map: dict[str, EntityNode] = {}
    companies_with_industry = 0
    for e in entities:
        ov = overview_map.get(e.entity_id)
        if ov and ov.get("induty_code"):
            ic = str(ov["induty_code"]).strip()
            e = e.model_copy(update={"induty_code": ic, "industry_name": induty_code_to_name(ic)})
            companies_with_industry += 1
        entity_map[e.entity_id] = e

    # 2) Bronze 공시 목록에서 채무보증·금전대여 후보 선별 및 document.xml 병렬 수집(캐시 활용)
    cand_rows: list[dict[str, Any]] = []
    g_cnt = 0
    l_cnt = 0
    for row in disc_df.to_dict(orient="records"):
        ctype = classify_credit_contract_title(str(row.get("report_nm") or ""))
        if ctype == "DEBT_GUARANTEE":
            g_cnt += 1
            cand_rows.append(row)
        elif ctype == "MONEY_LOAN":
            l_cnt += 1
            cand_rows.append(row)

    cand_rows.sort(key=lambda r: (str(r.get("rcept_dt") or ""), str(r.get("rcept_no") or "")), reverse=True)
    target_rows = cand_rows[:max_docs]
    print(
        f"[2/3] 채무보증 {g_cnt}건 + 금전대여 {l_cnt}건 중 {len(target_rows)}건 원문 XML 수집/파싱 중...",
        flush=True,
    )

    xml_map: dict[str, str] = {}

    def _fetch_one(rcept_no: str) -> tuple[str, str]:
        try:
            return rcept_no, client.fetch_document_xml(rcept_no, cache_dir=docs_cache_dir)
        except Exception:
            return rcept_no, ""

    with ThreadPoolExecutor(max_workers=6) as pool:
        futs = [pool.submit(_fetch_one, str(r["rcept_no"])) for r in target_rows]
        for done_idx, fut in enumerate(as_completed(futs), 1):
            rno, txt = fut.result()
            if txt:
                xml_map[rno] = txt
            if done_idx % 100 == 0 or done_idx == len(target_rows):
                print(f"  원문 XML 확보: {done_idx}/{len(target_rows)}건 (성공 {len(xml_map)}건)", flush=True)

    # 3) XML → CreditContractNode 파싱 + 이중시점 정정공시 병합 + Silver/Gold 저장
    raw_contracts: list[CreditContractNode] = []
    parsed_ok = 0
    parsed_review = 0
    parse_failed = 0
    corp_lookup = {str(c["corp_code"]): c for c in corp_master}

    for row in target_rows:
        rno = str(row["rcept_no"])
        xml_text = xml_map.get(rno, "")
        node, new_unlisted, _ = parse_credit_contract_xml(xml_text, row, linker)
        if node is None:
            parse_failed += 1
            continue
        raw_contracts.append(node)
        if node.parse_status == "OK":
            parsed_ok += 1
        else:
            parsed_review += 1
        for u in new_unlisted:
            entity_map.setdefault(u.entity_id, u)
        for cid in (node.provider_entity_id, node.counterparty_entity_id):
            if cid not in entity_map and cid in corp_lookup:
                cinfo = corp_lookup[cid]
                entity_map[cid] = EntityNode(
                    entity_id=cid,
                    entity_type="Company",
                    entity_name=cinfo["corp_name"],
                    stock_code=cinfo.get("stock_code") or None,
                )

    # Silver 원문 파싱 개별 기록(credit_contracts_raw.json)을 rcept_no 단위로 영구 보존하고,
    # Gold 계약 이력은 항상 전체 Silver 기록에서 결정적으로 재계산해 부분 재실행 시 상태 변이를 원천 차단
    silver_dir = base_data / "silver"
    silver_dir.mkdir(parents=True, exist_ok=True)
    raw_silver_path = silver_dir / "credit_contracts_raw.json"
    raw_by_rcept: dict[str, CreditContractNode] = {}
    if raw_silver_path.exists():
        for rec in json.loads(raw_silver_path.read_text(encoding="utf-8")):
            node_old = CreditContractNode(**rec)
            raw_by_rcept[node_old.rcept_no] = node_old
    else:
        for c_old in local_repo.load_contracts():
            raw_by_rcept[c_old.rcept_no] = c_old.model_copy(update={"disclosed_to": None})

    for nc in raw_contracts:
        raw_by_rcept[nc.rcept_no] = nc

    ordered_raw = sorted(raw_by_rcept.values(), key=lambda c: (c.disclosed_from, c.rcept_no))
    raw_silver_path.write_text(
        json.dumps([c.model_dump(mode="json") for c in ordered_raw], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    earliest_disc = None
    if not disc_df.empty and "rcept_dt" in disc_df.columns:
        valid_dts = [str(x)[:8] for x in disc_df["rcept_dt"].dropna() if len(str(x)) >= 8 and str(x)[:8].isdigit()]
        if valid_dts:
            s_min = min(valid_dts)
            earliest_disc = date(int(s_min[:4]), int(s_min[4:6]), int(s_min[6:8]))
    contracts = apply_bitemporal_contract_revisions(ordered_raw, collection_start_date=earliest_disc)

    # Silver 정제 계약 Parquet 저장 + Gold 상태 갱신
    if contracts:
        save_bronze_parquet(
            [c.model_dump(mode="json") for c in contracts],
            silver_dir / "credit_contracts_clean.parquet",
            ["contract_id"],
        )
    local_repo.save_gold(list(entity_map.values()), persons, holdings, tenures, events, gold_prices, bench_df)
    local_repo.save_contracts(contracts)

    # 1홉 실증 비교 리포트 및 Semantic 뷰 생성
    graph = InMemoryGraphStore()
    graph.sync_all(list(entity_map.values()), persons, holdings, tenures, events, contracts=contracts)

    as_of_dt = (
        max(gold_prices["trade_date"])
        if not gold_prices.empty
        else max((c.disclosed_from for c in contracts), default=date.today())
    )
    total_attempted = len(target_rows)
    parse_stats = {
        "candidates_total": len(cand_rows),
        "guarantee_candidates": g_cnt,
        "loan_candidates": l_cnt,
        "attempted_docs": total_attempted,
        "xml_fetched": len(xml_map),
        "parsed_ok": parsed_ok,
        "parsed_needs_review": parsed_review,
        "parse_failed": parse_failed,
        "parse_ok_rate_pct": round(parsed_ok / total_attempted * 100.0, 1) if total_attempted else 0.0,
        "parse_success_rate_pct": round((parsed_ok + parsed_review) / total_attempted * 100.0, 1)
        if total_attempted
        else 0.0,
        "companies_with_industry": companies_with_industry,
    }
    poc = build_credit_contract_poc(graph, events, gold_prices, as_of_dt, parse_stats)

    semantic_dir = base_data / "semantic"
    semantic_dir.mkdir(parents=True, exist_ok=True)
    (semantic_dir / "v_credit_contract_poc.json").write_text(
        json.dumps(poc, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    report_path = _write_poc_markdown(poc, base_reports / "credit_contract_poc.md")
    print(f"[3/3] 채무보증·금전대여 실증 리포트 저장 완료: {report_path}", flush=True)
    return {
        "candidates_total": len(cand_rows),
        "attempted_docs": total_attempted,
        "parsed_contracts": len(raw_contracts),
        "consolidated_versions": len(contracts),
        "active_unique_contracts": poc["summary"]["active_unique_contracts"],
        "newly_discovered_1hop": poc["summary"]["newly_discovered_by_credit_count"],
        "quantified_existing_1hop": poc["summary"]["quantified_existing_equity_count"],
        "companies_with_industry": companies_with_industry,
        "report_path": str(report_path),
    }
