from __future__ import annotations

import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from ontology.validator import EntityNode
from src.core.config import PROJECT_ROOT, Settings
from src.core.fixtures import generate_realistic_5y_raw_dataset
from src.core.repository import LocalFileRepository, try_postgres_repo
from src.graph.neo4j_sync import InMemoryGraphStore, Neo4jGraphStore
from src.ingestion.fsc_prices import FscPriceClient
from src.ingestion.opendart import OpenDartClient, save_bronze_parquet
from src.lake.entity_linking import (
    EntityLinker,
    build_cross_verified_pairs,
    enrich_corp_master_with_overview,
)
from src.lake.parsers.disclosures import (
    parse_disclosure_list,
    parse_executives,
    parse_fsc_market_index,
    parse_fsc_stock_prices,
    parse_major_shareholders,
    parse_other_corp_investments,
    parse_stake_reports,
)
from src.lake.silver_to_gold import (
    apply_pit_executive_revisions,
    apply_pit_revisions,
    build_gold_prices,
)
from src.pipelines.ops import EVENT_DIRECTION_MAP, _load_universe_config, _tcp_open
from src.strategy.event_backtest import (
    EventBacktestRow,
    RuleGateSummary,
    evaluate_go_nogo,
    run_event_backtest,
)


def _write_backtest_report(
    summaries: list[RuleGateSummary], total_rows: int, mode: str, out_path: Path
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cutoff = next((s.split_cutoff_date for s in summaries if s.split_cutoff_date), None)
    split_note = (
        f" · 규칙 확정(In-Sample: ~{cutoff}) / 성과 검증(Out-of-Sample: {cutoff} 이후) 기간 분리"
        if cutoff
        else ""
    )
    lines = [
        f"# 5개년 Point-in-Time 백테스트 리포트 ({mode.upper()} 모드)",
        "",
        f"- **생성 시각**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **총 이벤트-종목 노출 행**: {total_rows}행 (독립 원공시 `rcept_no` 단위 동일가중 집계, `[기재정정]` 중복 제외)",
        f"- **적용 규칙**: 수정주가 보정 · 거래정지/점하한가 `T+1` 체결 유예 · 왕복 비용 `0.50%` 차감 · 유효 독립 사건 `15건` 관문{split_note}",
        "",
        "| 이벤트 코드 | 방향 | 학습 독립 사건(노출쌍) | 학습 20일 CAR(%) | 학습 순효과(% / %p) | 검증(OOS) 사건 | 검증(OOS) 순효과 | Go/No-Go |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for s in summaries:
        car_s = f"{s.mean_car_20d_pct:+.2f}" if s.mean_car_20d_pct is not None else "N/A (<15)"
        is_val = s.mean_avoided_loss_20d_pctp if s.direction == "SELL_AVOID" else s.mean_net_ret_pct
        is_s = f"{is_val:+.2f}" if is_val is not None else "N/A (<15)"
        oos_val = s.oos_mean_avoided_loss_pctp if s.direction == "SELL_AVOID" else s.oos_mean_net_ret_pct
        oos_s = f"{oos_val:+.2f}" if oos_val is not None else ("-" if s.oos_event_count == 0 else "N/A (<5)")
        status = "GO (활성화)" if s.go_live else "NO-GO (차단)"
        lines.append(
            f"| `{s.event_code}` | {s.direction} | {s.sample_count}건 ({s.exposure_pairs}쌍) | {car_s} | {is_s} | {s.oos_event_count}건 | {oos_s} | **{status}** |"
        )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def _tag_corp_code(rows: list[dict[str, Any]], corp_code: str) -> list[dict[str, Any]]:
    return [{**r, "corp_code": r.get("corp_code") or corp_code} for r in rows]


def run_backfill(
    settings: Settings,
    mode: str = "auto",
    start_year: int = 2021,
    end_year: int = 2026,
    data_dir: Path | None = None,
    reports_dir: Path | None = None,
    universe_path: Path | None = None,
    max_1hop_affiliates: int = 120,
) -> dict[str, Any]:
    """Run Bronze -> Silver -> Gold -> Graph -> 5Y Backtest -> Go/No-Go report."""
    resolved_mode = mode
    if mode == "auto":
        resolved_mode = (
            "live" if (settings.opendart_api_key and settings.data_go_kr_api_key) else "fixture"
        )
    # 기본 경로에서 fixture 실행 시 실데이터 Bronze(data/bronze) 오염을 방지하기 위해 fixture 하위 디렉터리로 격리
    base_data = data_dir or (settings.data_dir / "fixture" if resolved_mode == "fixture" else settings.data_dir)
    base_reports = reports_dir or (base_data / "reports" if resolved_mode == "fixture" else PROJECT_ROOT / "reports")
    cfg = _load_universe_config()
    if universe_path is not None:
        custom_uni = yaml.safe_load(universe_path.read_text(encoding="utf-8")) or {}
        if custom_uni.get("watch_universe"):
            cfg = {**cfg, "watch_universe": custom_uni["watch_universe"]}
    trading_cfg = cfg["trading"]

    if resolved_mode == "fixture":
        raw = generate_realistic_5y_raw_dataset()
        corp_master = raw.corp_master
        raw_disclosures = raw.disclosures
        raw_hyslr = raw.hyslr_rows
        raw_otrcpr = raw.otrcpr_rows
        raw_exctv = raw.exctv_rows
        raw_majorstock = raw.majorstock_rows
        raw_prices = raw.fsc_stock_rows
        raw_index = raw.fsc_index_rows
    else:
        dart = OpenDartClient(settings.opendart_api_key)
        fsc = FscPriceClient(settings.data_go_kr_api_key)
        print("[1/5] OpenDART 전체 회사 마스터(corpCode.xml) 수집 중...", flush=True)
        corp_master = dart.fetch_corp_master()
        corp_by_code = {c["corp_code"]: c for c in corp_master}
        corp_by_stock = {
            str(c["stock_code"]).zfill(6): c for c in corp_master if str(c.get("stock_code", "")).strip()
        }
        # stock_code 기준으로 corp_master에서 공식 corp_code를 자동 교차 보정
        watch = []
        for item in cfg["watch_universe"]:
            sc = str(item["stock_code"]).zfill(6)
            resolved_cc = corp_by_stock[sc]["corp_code"] if sc in corp_by_stock else item["corp_code"]
            watch.append({**item, "corp_code": resolved_cc, "stock_code": sc})
        bgn = f"{start_year}0101"
        end = min(f"{end_year}1231", date.today().strftime("%Y%m%d"))
        periodic_end = min(end_year, date.today().year)

        raw_disclosures: list[dict[str, Any]] = []
        raw_hyslr: list[dict[str, Any]] = []
        raw_otrcpr: list[dict[str, Any]] = []
        raw_exctv: list[dict[str, Any]] = []
        raw_majorstock: list[dict[str, Any]] = []
        raw_prices: list[dict[str, Any]] = []

        print(f"[2/5] 감시 유니버스 {len(watch)}개사 병렬 수집 중 ({bgn}~{end})...", flush=True)
        seed_codes: set[str] = {item["corp_code"] for item in watch}
        # 풀 진입 전 1회 지수 워밍업으로 공공데이터포털 code 30 여부 확정
        raw_index = fsc.fetch_market_index("코스피", bgn, end)
        cur_year = date.today().year

        def _collect_seed(item: dict[str, Any]) -> tuple[list, list, list, list, list, list]:
            cc, sc, nm = item["corp_code"], item["stock_code"], item["name"]
            d_r, m_r, h_r, o_r, e_r, p_r = [], [], [], [], [], []
            try:
                d_r.extend(dart.fetch_disclosures(cc, bgn, end))
                m_r.extend(_tag_corp_code(dart.fetch_stake_report("majorstock.json", cc), cc))
                for yr in range(start_year, periodic_end + 1):
                    codes = ("11011", "11014", "11012") if yr == cur_year else ("11011",)
                    for reprt_code in codes:
                        h_rows = dart.fetch_periodic("hyslrSttus.json", cc, str(yr), reprt_code)
                        o_rows = dart.fetch_periodic("otrCprInvstmntSttus.json", cc, str(yr), reprt_code)
                        e_rows = dart.fetch_periodic("exctvSttus.json", cc, str(yr), reprt_code)
                        if h_rows or o_rows or e_rows:
                            h_r.extend(_tag_corp_code(h_rows, cc))
                            o_r.extend(_tag_corp_code(o_rows, cc))
                            e_r.extend(_tag_corp_code(e_rows, cc))
                            break
                p_r.extend(fsc.fetch_stock_prices(sc, bgn, end))
            except Exception as exc:
                print(f"  [WARN] {nm}({cc}) 일부 수집 건너뜀: {exc}", flush=True)
            return d_r, m_r, h_r, o_r, e_r, p_r

        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_collect_seed, item) for item in watch]
            for done_i, fut in enumerate(as_completed(futs), start=1):
                d_r, m_r, h_r, o_r, e_r, p_r = fut.result()
                raw_disclosures.extend(d_r)
                raw_majorstock.extend(m_r)
                raw_hyslr.extend(h_r)
                raw_otrcpr.extend(o_r)
                raw_exctv.extend(e_r)
                raw_prices.extend(p_r)
                if done_i % 8 == 0 or done_i == len(watch):
                    print(f"  진행률: {done_i}/{len(watch)}개사 완료", flush=True)

        # 1홉 연결 상장 계열사를 지분율 중요도 순으로 정렬해 최대 max_1hop_affiliates개 자동 확장
        ov_path = base_data / "bronze" / "opendart" / "company_overview.parquet"
        enriched_master = (
            enrich_corp_master_with_overview(corp_master, pd.read_parquet(ov_path).to_dict("records"))
            if ov_path.exists()
            else corp_master
        )
        cross_pairs = build_cross_verified_pairs(raw_hyslr, raw_otrcpr, enriched_master)
        linker = EntityLinker(enriched_master, cross_verified_pairs=cross_pairs)
        _, pre_h1, _ = parse_major_shareholders(raw_hyslr, linker)
        _, pre_h2, _ = parse_other_corp_investments(raw_otrcpr, "", linker)
        connected_stake: dict[str, float] = {}
        for h in pre_h1 + pre_h2:
            if h.stake_pct < float(trading_cfg["min_stake_pct"]):
                continue
            for cand in (h.holder_entity_id, h.target_entity_id):
                if (
                    cand not in seed_codes
                    and cand in corp_by_code
                    and corp_by_code[cand].get("stock_code")
                ):
                    connected_stake[cand] = max(connected_stake.get(cand, 0.0), float(h.stake_pct))
        connected_listed = [
            cid for cid, _ in sorted(connected_stake.items(), key=lambda kv: (-kv[1], kv[0]))
        ]
        # 20% 이상 직접 연결 상장 계열사는 누락 없이 전원 포함 + 나머지는 max_1hop_affiliates까지 확장
        core_20 = [cid for cid in connected_listed if connected_stake[cid] >= 20.0]
        extra_targets = list(dict.fromkeys([*core_20, *connected_listed[:max_1hop_affiliates]]))
        if extra_targets:
            print(f"[3/5] 1홉 연결 상장 계열사 {len(extra_targets)}개사 병렬 추가 수집 중...", flush=True)

            def _collect_extra(cc: str) -> tuple[list, list]:
                c_info = corp_by_code[cc]
                sc = c_info["stock_code"]
                try:
                    return (
                        dart.fetch_disclosures(cc, bgn, end),
                        fsc.fetch_stock_prices(sc, bgn, end),
                    )
                except Exception as exc:
                    print(f"  [WARN] 계열사 {c_info['corp_name']}({cc}) 건너뜀: {exc}", flush=True)
                    return [], []

            with ThreadPoolExecutor(max_workers=6) as pool:
                for d_e, p_e in pool.map(_collect_extra, extra_targets):
                    raw_disclosures.extend(d_e)
                    raw_prices.extend(p_e)

        print(f"[4/5] 수집 완료 — 공시 {len(raw_disclosures)}건, 시세 {len(raw_prices)}행, 지수 {len(raw_index)}행", flush=True)

    # Bronze Parquet 멱등 저장 (원본 데이터 — 임원 생년월은 개인정보 보호상 저장하지 않음)
    bronze = base_data / "bronze"
    save_bronze_parquet(corp_master, bronze / "opendart" / "corp_master.parquet", ["corp_code"])
    disc_path = bronze / "opendart" / "disclosures.parquet"
    save_bronze_parquet(raw_disclosures, disc_path, ["rcept_no"])
    if resolved_mode == "live" and disc_path.exists():
        disc_clean = pd.read_parquet(disc_path)
        if "corp_name" in disc_clean.columns and disc_clean["corp_name"].isna().any():
            disc_clean[disc_clean["corp_name"].notna()].to_parquet(disc_path, index=False)
    if raw_hyslr:
        save_bronze_parquet(raw_hyslr, bronze / "opendart" / "hyslr.parquet", [])
    if raw_otrcpr:
        save_bronze_parquet(raw_otrcpr, bronze / "opendart" / "otrcpr.parquet", [])
    if raw_majorstock:
        save_bronze_parquet(raw_majorstock, bronze / "opendart" / "majorstock.parquet", ["rcept_no"])
    save_bronze_parquet(raw_prices, bronze / "fsc" / "stock_prices.parquet", ["srtnCd", "basDt"])
    save_bronze_parquet(raw_index, bronze / "fsc" / "market_index.parquet", ["idxNm", "basDt"])

    # Silver → Gold 변환 (4단계 법인 ER + UnlistedEntity + 임원 HMAC + 수정주가/체결가능성)
    if resolved_mode == "fixture":
        linker = EntityLinker(corp_master)
    stock_to_entity = {
        str(c["stock_code"]).zfill(6): c["corp_code"] for c in corp_master if c.get("stock_code")
    }

    u1, h_hyslr, m_logs1 = parse_major_shareholders(raw_hyslr, linker)
    u2, h_otrcpr, m_logs2 = parse_other_corp_investments(raw_otrcpr, "", linker)
    u3, h_major, ev_major = parse_stake_reports(raw_majorstock, "majorstock.json", linker)
    all_match_logs = m_logs1 + m_logs2

    # Silver 물리 계층 저장: 개체 매칭 5등급 로그 & 정제 공시
    silver_dir = base_data / "silver"
    if all_match_logs:
        save_bronze_parquet(
            [asdict(m) for m in all_match_logs],
            silver_dir / "entity_match_log.parquet",
            ["raw_name", "matched_id"],
        )
    holdings = apply_pit_revisions(
        h_hyslr + h_otrcpr + h_major, min_stake_pct=float(trading_cfg["min_stake_pct"])
    )
    persons, raw_tenures = parse_executives(raw_exctv, "", settings.person_hmac_salt)
    tenures = apply_pit_executive_revisions(raw_tenures)
    events_map = {ev.rcept_no: ev for ev in (parse_disclosure_list(raw_disclosures) + ev_major)}
    events = sorted(events_map.values(), key=lambda x: (x.disclosed_date, x.rcept_no))
    if events:
        save_bronze_parquet(
            [ev.model_dump(mode="json") for ev in events],
            silver_dir / "disclosures_clean.parquet",
            ["rcept_no"],
        )

    parsed_px = parse_fsc_stock_prices(raw_prices, stock_to_entity)
    gold_prices = build_gold_prices(
        parsed_px,
        lower_limit_pct=float(trading_cfg["lower_limit_ret_threshold_pct"]),
        anomaly_pct=float(trading_cfg["price_anomaly_ret_threshold_pct"]),
    )
    bench_df = pd.DataFrame(parse_fsc_market_index(raw_index, "KOSPI"))
    if not bench_df.empty:
        bench_df = bench_df.drop_duplicates(subset=["trade_date"], keep="last").sort_values("trade_date")

    # 실제 그래프·시세·공시에 등장한 관련 엔티티만 Gold에 적재(전체 10만 비관련 비상장사 적재 방지)
    active_ids: set[str] = {ev.entity_id for ev in events}
    for h in holdings:
        active_ids.add(h.holder_entity_id)
        active_ids.add(h.target_entity_id)
    for t in tenures:
        active_ids.add(t.entity_id)
    if not gold_prices.empty:
        active_ids.update(gold_prices["entity_id"].astype(str).unique().tolist())

    corp_lookup = {c["corp_code"]: c for c in corp_master}
    entities: dict[str, EntityNode] = {}
    for cid in active_ids:
        if cid in corp_lookup:
            c = corp_lookup[cid]
            entities[cid] = EntityNode(
                entity_id=cid,
                entity_type="Company",
                entity_name=c["corp_name"],
                stock_code=c.get("stock_code") or None,
            )
    for u in u1 + u2 + u3:
        if u.entity_id in active_ids:
            entities[u.entity_id] = u

    # 그래프 동기화 (InMemory 백테스트용 + 라이브 Neo4j 연결 가능 시 동시 적재)
    graph = InMemoryGraphStore()
    graph.sync_all(list(entities.values()), persons, holdings, tenures, events)

    neo4j_synced = False
    if resolved_mode == "live" and _tcp_open("127.0.0.1", 7687):
        try:
            neo = Neo4jGraphStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
            neo.sync_all(list(entities.values()), persons, holdings, tenures, events)
            neo.close()
            neo4j_synced = True
        except Exception as exc:
            print(f"  [WARN] Neo4j 동기화 건너뜀: {exc}", flush=True)

    # 5개년 백테스트 & Go/No-Go 관문 평가 (live 모드는 2024-06-30 기준 학습/검증 기간 분리)
    dir_map = {k: v[1] for k, v in EVENT_DIRECTION_MAP.items()}
    bt_rows = run_event_backtest(
        events=events,
        graph=graph,
        prices_df=gold_prices,
        benchmark_df=bench_df,
        event_direction_map=dir_map,
        round_trip_cost_pct=float(trading_cfg["round_trip_cost_pct"]),
        short_stop_loss_pct=float(trading_cfg["short_stop_loss_pct"]),
        min_stake_pct=float(trading_cfg["min_stake_pct"]),
    )
    split_cutoff = date(2024, 6, 30) if resolved_mode == "live" else None
    summaries = evaluate_go_nogo(
        bt_rows, min_samples=int(trading_cfg["min_sample_size"]), is_cutoff_date=split_cutoff
    )

    # 영속 저장 (로컬 Gold + Semantic 물리 뷰 + PostgreSQL 가동 중이면 동시 적재)
    local_repo = LocalFileRepository(base_data / "state")
    local_repo.save_gold(list(entities.values()), persons, holdings, tenures, events, gold_prices, bench_df)
    local_repo.save_backtest(bt_rows, summaries)

    # Semantic 물리 계층 저장: 표준 지표(15건 게이트) 및 5단계 개체 매칭 등급 분포·실제 예시
    semantic_dir = base_data / "semantic"
    semantic_dir.mkdir(parents=True, exist_ok=True)
    (semantic_dir / "v_rule_car_stats.json").write_text(
        json.dumps([asdict(s) for s in summaries], ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    stage_counts = Counter(m.match_stage for m in all_match_logs)
    stage_samples: dict[str, list[dict[str, Any]]] = {}
    for m in all_match_logs:
        bucket = stage_samples.setdefault(m.match_stage, [])
        if len(bucket) < 4 and not any(x["raw_name"] == m.raw_name for x in bucket):
            bucket.append(
                {
                    "raw_name": m.raw_name,
                    "matched_name": m.entity_name,
                    "entity_type": m.entity_type,
                    "confidence": m.confidence,
                }
            )
    (semantic_dir / "v_match_grade_stats.json").write_text(
        json.dumps(
            {
                "total_matched_rows": len(all_match_logs),
                "counts_by_grade": dict(stage_counts),
                "samples_by_grade": stage_samples,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    pg_synced = False
    pg_repo = try_postgres_repo(settings) if resolved_mode == "live" else None
    if pg_repo is not None:
        pg_repo.init_schemas()
        pg_repo.upsert_gold(list(entities.values()), persons, holdings, tenures, events, gold_prices, bench_df)
        pg_repo.upsert_event_cars(bt_rows)
        pg_synced = True

    report_path = _write_backtest_report(
        summaries, len(bt_rows), resolved_mode, base_reports / "backtest_summary.md"
    )
    return {
        "mode": resolved_mode,
        "entities": len(entities),
        "unlisted_entities": sum(1 for e in entities.values() if e.entity_type == "UnlistedEntity"),
        "holdings": len(holdings),
        "persons": len(persons),
        "events": len(events),
        "price_rows": len(gold_prices),
        "backtest_rows": len(bt_rows),
        "go_live_rules": [s.event_code for s in summaries if s.go_live],
        "blocked_rules": [s.event_code for s in summaries if not s.go_live],
        "postgres_synced": pg_synced,
        "neo4j_synced": neo4j_synced,
        "report_path": str(report_path),
    }
