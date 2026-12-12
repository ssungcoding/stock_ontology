from __future__ import annotations

from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from src.agent.hitl import HitlQueue
from src.agent.paper_trader import DailySnapshot, PaperTrader
from src.agent.workflow import AgentState, OntologySignalAgent
from src.core.config import PROJECT_ROOT, Settings
from src.core.fixtures import generate_realistic_5y_raw_dataset
from src.core.repository import LocalFileRepository, try_postgres_repo
from src.graph.neo4j_sync import InMemoryGraphStore
from src.ingestion.fsc_prices import FscPriceClient
from src.ingestion.opendart import OpenDartClient
from src.lake.entity_linking import EntityLinker
from src.lake.parsers.disclosures import (
    parse_disclosure_list,
    parse_fsc_market_index,
    parse_fsc_stock_prices,
)
from src.lake.silver_to_gold import build_gold_prices
from src.pipelines.ops import EVENT_DIRECTION_MAP, _load_universe_config


def _write_daily_report(
    target_date: date,
    snapshot: DailySnapshot,
    new_alerts: list[dict[str, Any]],
    out_path: Path,
) -> Path:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# 일일 가상투자 리포트 ({target_date.isoformat()})",
        "",
        "| 지표 | 수치 |",
        "|---|---:|",
        f"| 매수 포지션 평균 순손익률(%) | {snapshot.cum_return_pct:+.2f}% |",
        f"| KOSPI 벤치마크 누적(%) | {snapshot.benchmark_cum_pct:+.2f}% |",
        f"| 벤치마크 대비 차이 | {snapshot.alpha_pctp:+.2f}%p |",
        f"| 최대낙폭(MDD) | {snapshot.mdd_pct:.2f}% |",
        f"| **전체 감시 바스켓 매도 방어율** | **{snapshot.basket_avoided_loss_pctp:+.2f}%p** |",
        f"| 보유/추적 중 포지션 수 | {snapshot.open_positions}건 |",
        "",
        f"## 당일 신규 검증 통과 경보 ({len(new_alerts)}건)",
    ]
    if not new_alerts:
        lines.append("- 신규 경보 없음")
    else:
        for a in new_alerts:
            lines.append(
                f"- `{a['signal_id']}` (우선순위 {a['priority_score']:.1f}): {a['draft_summary']}"
            )
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return out_path


def replay_recent_live_signals(
    settings: Settings,
    max_events: int = 5,
    data_dir: Path | None = None,
    reports_dir: Path | None = None,
) -> dict[str, Any]:
    """최근 실제 공시 사건을 시점 누수 없이 6노드 에이전트(gpt-4o-mini) + PaperTrader로 리플레이."""
    base_data = data_dir or settings.data_dir
    base_reports = reports_dir or (PROJECT_ROOT / "reports")
    local_repo = LocalFileRepository(base_data / "state")
    entities, persons, holdings, tenures, events, gold_prices, bench_df = local_repo.load_gold()
    contracts = local_repo.load_contracts()
    semantic_stats, active_events = local_repo.load_semantic_stats()

    graph = InMemoryGraphStore()
    graph.sync_all(entities, persons, holdings, tenures, events, contracts=contracts)

    # 승인된 Go-Live 규칙만 엄격하게 필터링 (active_events == set()이면 경보 0건)
    priced_entities = set(gold_prices["entity_id"].astype(str).unique()) if not gold_prices.empty else set()
    candidates = []
    for ev in reversed(events):
        if active_events is not None and ev.event_code not in active_events:
            continue
        if ev.event_code not in EVENT_DIRECTION_MAP:
            continue
        exps = graph.query_multihop_exposure(ev.entity_id, as_of_date=ev.disclosed_date, max_hops=3)
        if any(e.target_entity_id in priced_entities for e in exps):
            candidates.append(ev)
        if len(candidates) >= max_events:
            break

    selected = list(reversed(candidates))
    hitl = HitlQueue(mode=settings.hitl_mode)
    agent = OntologySignalAgent(
        graph=graph,
        hitl_queue=hitl,
        semantic_stats=semantic_stats,
        openai_api_key=settings.openai_api_key,
        openai_model=settings.openai_model,
        use_llm=bool(settings.openai_api_key),
    )

    alerts: list[dict[str, Any]] = []
    trader = PaperTrader()
    event_dates = {ev.disclosed_date for ev in selected}
    min_dt = min(event_dates) if event_dates else date.today()
    trade_dates = sorted(
        {d for d in gold_prices["trade_date"].tolist() if d >= min_dt}
    ) if not gold_prices.empty else []

    bench_ret_by_dt = (
        {r.trade_date: float(getattr(r, "daily_ret_pct", 0.0)) for r in bench_df.itertuples(index=False)}
        if not bench_df.empty
        else {}
    )
    events_by_dt: dict[date, list[Any]] = {}
    for ev in selected:
        events_by_dt.setdefault(ev.disclosed_date, []).append(ev)

    latest_ev_date = max(event_dates) if event_dates else None
    for dt in trade_dates[-45:]:
        day_slice = gold_prices[gold_prices["trade_date"] == dt]
        px_map = {str(r.entity_id): (float(r.adj_close), bool(r.is_tradable)) for r in day_slice.itertuples(index=False)}
        snap = trader.step_day(dt, px_map, bench_daily_ret_pct=bench_ret_by_dt.get(dt, 0.0))

        for ev in events_by_dt.get(dt, []):
            horizon, direction, category, rule_id = EVENT_DIRECTION_MAP[ev.event_code]
            st = agent.run(
                AgentState(
                    event=ev,
                    signal_date=dt,
                    rule_id=rule_id,
                    horizon=horizon,
                    direction=direction,
                    category=category,
                )
            )
            for rec in st.ops_records:
                alerts.append(rec)
                # 가장 최신 사건의 경보는 웹에서 직접 버튼을 눌러볼 수 있도록 PENDING으로 남김
                if dt != latest_ev_date:
                    hitl.submit_cli_decision(
                        rec["signal_id"],
                        "APPROVE",
                        reason="historical_live_replay",
                        decided_at=datetime.combine(dt, datetime.min.time(), tzinfo=timezone.utc),
                    )
                    trader.register_approved_signal(
                        rec["signal_id"], rec["target_entity_id"], rec["direction"], rec["horizon"], dt
                    )

    local_repo.save_ops_bundle(alerts, hitl.pending, hitl.decisions, trader.positions, trader.snapshots)
    pg_repo = try_postgres_repo(settings)
    if pg_repo is not None:
        pg_repo.save_ops_state(
            alerts,
            list(hitl.decisions.values()),
            trader.positions,
            trader.snapshots[-1] if trader.snapshots else None,
        )

    if trader.snapshots:
        last_snap = trader.snapshots[-1]
        _write_daily_report(
            last_snap.trade_date,
            last_snap,
            alerts[-5:],
            base_reports / "daily" / f"{last_snap.trade_date.isoformat()}.md",
        )

    return {
        "replayed_events": len(selected),
        "verified_alerts": len(alerts),
        "pending_for_web_hitl": len(hitl.pending),
        "tracked_positions": len(trader.positions),
        "snapshots": len(trader.snapshots),
        "latest_basket_defense_pctp": trader.snapshots[-1].basket_avoided_loss_pctp if trader.snapshots else 0.0,
    }


def run_daily_batch(
    settings: Settings,
    target_date: date,
    mode: str = "auto",
    data_dir: Path | None = None,
    reports_dir: Path | None = None,
    auto_approve_for_sim: bool = False,
) -> dict[str, Any]:
    """평일 장 마감 후 1회 무인 배치: HITL 수거 → 증분 수집 → 종가 정산 → 6노드 에이전트 경보."""
    resolved_mode = mode
    if mode == "auto":
        resolved_mode = (
            "live" if (settings.opendart_api_key and settings.data_go_kr_api_key) else "fixture"
        )

    base_data = data_dir or (settings.data_dir / "fixture" if resolved_mode == "fixture" else settings.data_dir)
    base_reports = reports_dir or (base_data / "reports" if resolved_mode == "fixture" else PROJECT_ROOT / "reports")
    local_repo = LocalFileRepository(base_data / "state")

    entities, persons, holdings, tenures, events, gold_prices, bench_df = local_repo.load_gold()
    semantic_stats, active_events = local_repo.load_semantic_stats()
    alerts, pending, decisions, positions, snapshots = local_repo.load_ops_bundle()

    stock_to_entity = {
        str(e.stock_code).zfill(6): e.entity_id for e in entities if e.stock_code
    }

    new_raw_disclosures: list[dict[str, Any]] = []
    new_raw_prices: list[dict[str, Any]] = []
    bench_daily_ret = 0.0

    if resolved_mode == "fixture":
        raw = generate_realistic_5y_raw_dataset()
        new_raw_disclosures = raw.forward_disclosures_by_date.get(target_date, [])
        new_raw_prices = raw.forward_stock_rows_by_date.get(target_date, [])
        b_item = raw.forward_index_by_date.get(target_date)
        if b_item:
            bench_daily_ret = float(b_item.get("fltRt", 0.0))
    else:
        dart = OpenDartClient(settings.opendart_api_key)
        fsc = FscPriceClient(settings.data_go_kr_api_key)
        dt_str = target_date.strftime("%Y%m%d")
        cfg = _load_universe_config()
        for item in cfg["watch_universe"]:
            new_raw_disclosures.extend(dart.fetch_disclosures(item["corp_code"], dt_str, dt_str))
            new_raw_prices.extend(fsc.fetch_stock_prices(item["stock_code"], dt_str, dt_str))
        idx_items = fsc.fetch_market_index("코스피", dt_str, dt_str)
        if idx_items:
            bench_daily_ret = float(idx_items[-1].get("fltRt", 0.0))

    new_events = parse_disclosure_list(new_raw_disclosures)
    existing_rcepts = {e.rcept_no for e in events}
    for ev in new_events:
        if ev.rcept_no not in existing_rcepts:
            events.append(ev)

    today_px_rows = parse_fsc_stock_prices(new_raw_prices, stock_to_entity)
    if today_px_rows:
        today_gold = build_gold_prices(today_px_rows)
        gold_prices = pd.concat([gold_prices, today_gold], ignore_index=True).drop_duplicates(
            subset=["entity_id", "trade_date"], keep="last"
        )
    today_map: dict[str, tuple[float, bool]] = {}
    if not gold_prices.empty:
        day_slice = gold_prices[gold_prices["trade_date"] == target_date]
        for r in day_slice.itertuples(index=False):
            today_map[str(r.entity_id)] = (float(r.adj_close), bool(r.is_tradable))

    hitl = HitlQueue(
        mode=settings.hitl_mode if resolved_mode == "live" else "cli",
        bot_token=settings.telegram_bot_token,
        chat_id=settings.telegram_chat_id,
    )
    hitl.pending = pending
    hitl.decisions = decisions
    if hitl.mode == "telegram" and settings.telegram_bot_token:
        hitl.poll_telegram_updates()
    hitl.expire_stale_signals(now_utc=datetime.combine(target_date, datetime.max.time(), tzinfo=timezone.utc))

    trader = PaperTrader()
    trader.restore_state(positions, snapshots)
    registered_sig_ids = {p.signal_id for p in trader.positions}
    alert_by_id = {a["signal_id"]: a for a in alerts}

    for sig_id, dec in hitl.decisions.items():
        if dec.decision == "APPROVE" and sig_id not in registered_sig_ids and sig_id in alert_by_id:
            a = alert_by_id[sig_id]
            trader.register_approved_signal(
                signal_id=sig_id,
                entity_id=a["target_entity_id"],
                direction=a["direction"],
                horizon=a.get("horizon", "SHORT"),
                approved_date=date.fromisoformat(a["signal_date"]),
            )

    snap = trader.step_day(target_date, today_map, bench_daily_ret_pct=bench_daily_ret)

    graph = InMemoryGraphStore()
    graph.sync_all(entities, persons, holdings, tenures, events, contracts=local_repo.load_contracts())
    ignore_counts: dict[tuple[str, str], int] = {}
    for sig_id, dec in hitl.decisions.items():
        if dec.decision == "IGNORE" and sig_id in alert_by_id:
            a = alert_by_id[sig_id]
            k = (a["rule_id"], a["target_entity_id"])
            ignore_counts[k] = ignore_counts.get(k, 0) + 1

    agent = OntologySignalAgent(
        graph=graph,
        hitl_queue=hitl,
        semantic_stats=semantic_stats,
        ignore_counts=ignore_counts,
        openai_api_key=settings.openai_api_key,
        openai_model=settings.openai_model,
        use_llm=(resolved_mode == "live" and bool(settings.openai_api_key)),
    )

    new_alerts: list[dict[str, Any]] = []
    for ev in new_events:
        # 승인된 규칙 집합이 비어 있어도(set()) NO-GO 차단이 우회되지 않도록 is not None으로 검사
        if active_events is not None and ev.event_code not in active_events:
            continue
        meta = EVENT_DIRECTION_MAP.get(ev.event_code)
        if not meta:
            continue
        horizon, direction, category, rule_id = meta
        state = agent.run(
            AgentState(
                event=ev,
                signal_date=target_date,
                rule_id=rule_id,
                horizon=horizon,
                direction=direction,
                category=category,
            )
        )
        for rec in state.ops_records:
            if rec["signal_id"] not in alert_by_id:
                alerts.append(rec)
                alert_by_id[rec["signal_id"]] = rec
                new_alerts.append(rec)
                if auto_approve_for_sim:
                    hitl.submit_cli_decision(
                        rec["signal_id"],
                        "APPROVE",
                        reason="sim_auto_approve",
                        decided_at=datetime.combine(target_date, datetime.min.time(), tzinfo=timezone.utc),
                    )

    local_repo.save_gold(entities, persons, holdings, tenures, events, gold_prices, bench_df)
    local_repo.save_ops_bundle(alerts, hitl.pending, hitl.decisions, trader.positions, trader.snapshots)

    pg_repo = try_postgres_repo(settings) if resolved_mode == "live" else None
    if pg_repo is not None:
        pg_repo.save_ops_state(new_alerts, list(hitl.decisions.values()), trader.positions, snap)

    daily_report = _write_daily_report(
        target_date, snap, new_alerts, base_reports / "daily" / f"{target_date.isoformat()}.md"
    )
    return {
        "trade_date": target_date.isoformat(),
        "new_events": len(new_events),
        "new_alerts": len(new_alerts),
        "cum_return_pct": snap.cum_return_pct,
        "basket_avoided_loss_pctp": snap.basket_avoided_loss_pctp,
        "open_positions": snap.open_positions,
        "report_path": str(daily_report),
    }
