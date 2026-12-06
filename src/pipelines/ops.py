from __future__ import annotations

import importlib.util
import socket
from datetime import date
from pathlib import Path
from typing import Any

import yaml

from src.agent.hitl import DecisionType, HitlQueue
from src.core.config import PROJECT_ROOT, Settings
from src.core.repository import LocalFileRepository, try_postgres_repo
from src.graph.neo4j_sync import Neo4jGraphStore
from src.strategy.event_backtest import EventBacktestRow


EVENT_DIRECTION_MAP = {
    "REHAB_FILING": ("SHORT", "SELL_AVOID", "DISTRESSED", "R_SHORT_AFFILIATE_DISTRESSED"),
    "AUDIT_NON_CLEAN": ("SHORT", "SELL_AVOID", "DISTRESSED", "R_SHORT_AFFILIATE_DISTRESSED"),
    "DILUTIVE_CB_BW": ("SHORT", "SELL_AVOID", "FINANCING", "R_SHORT_DILUTIVE_FINANCING"),
    "PAID_IN_CAPITAL": ("SHORT", "SELL_AVOID", "FINANCING", "R_SHORT_DILUTIVE_FINANCING"),
    "MERGER_SPLIT": ("SHORT", "SELL_AVOID", "GOVERNANCE", "R_SHORT_DILUTIVE_FINANCING"),
    "MAJOR_CONTRACT": ("SHORT", "BUY_CANDIDATE", "POSITIVE", "R_SHORT_SUB_CONTRACT_LAG"),
    "MAX_SHAREHOLDER_CHANGE": ("LONG", "SELL_AVOID", "GOVERNANCE", "R_LONG_FREQ_OWNER_CB"),
    "TREASURY_BURN": ("LONG", "BUY_CANDIDATE", "POSITIVE", "R_LONG_INSIDER_ACCUM_BURN"),
    "INSIDER_BUY": ("LONG", "BUY_CANDIDATE", "POSITIVE", "R_LONG_INSIDER_ACCUM_BURN"),
}


def _tcp_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def run_doctor(settings: Settings) -> dict[str, Any]:
    """Check .env keys, optional packages, and local Postgres/Neo4j ports."""
    env_exists = (PROJECT_ROOT / ".env").exists()
    keys = {
        "OPENAI_API_KEY": bool(settings.openai_api_key),
        "OPENDART_API_KEY": bool(settings.opendart_api_key),
        "DATA_GO_KR_API_KEY": bool(settings.data_go_kr_api_key),
        "PERSON_HMAC_SALT": bool(settings.person_hmac_salt),
        "TELEGRAM_CONFIGURED": bool(settings.telegram_bot_token and settings.telegram_chat_id),
    }
    pkgs = {
        pkg: importlib.util.find_spec(pkg) is not None
        for pkg in ("pydantic", "yaml", "pandas", "pyarrow", "httpx", "openai", "psycopg", "neo4j", "langgraph", "mcp")
    }
    ports = {
        "postgres_5432": _tcp_open("127.0.0.1", 5432),
        "neo4j_7687": _tcp_open("127.0.0.1", 7687),
    }
    ready_for_live = env_exists and keys["OPENDART_API_KEY"] and keys["DATA_GO_KR_API_KEY"]
    return {
        "env_exists": env_exists,
        "keys": keys,
        "packages": pkgs,
        "ports": ports,
        "ready_for_live": ready_for_live,
    }


def _load_universe_config() -> dict[str, Any]:
    with (PROJECT_ROOT / "config" / "universe.yaml").open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def sync_state_to_databases(settings: Settings, data_dir: Path | None = None) -> dict[str, Any]:
    """API 재호출 없이 data/state/ 영속 데이터를 실행 중인 PostgreSQL 및 Neo4j에 일괄 동기화."""
    repo = LocalFileRepository((data_dir or settings.data_dir) / "state")
    entities, persons, holdings, tenures, events, gold_prices, bench_df = repo.load_gold()
    alerts, _, decisions, positions, snapshots = repo.load_ops_bundle()
    raw_bt = repo._read_json("backtest_rows.json", [])
    bt_rows = [
        EventBacktestRow(
            rcept_no=r["rcept_no"],
            source_entity_id=r["source_entity_id"],
            target_entity_id=r["target_entity_id"],
            event_code=r["event_code"],
            direction=r["direction"],
            relation_hop=int(r["relation_hop"]),
            entry_trade_date=date.fromisoformat(r["entry_trade_date"]),
            deferral_days=int(r["deferral_days"]),
            car_5d_pct=r.get("car_5d_pct"),
            car_20d_pct=r.get("car_20d_pct"),
            car_60d_pct=r.get("car_60d_pct"),
            car_120d_pct=r.get("car_120d_pct"),
            avoided_loss_20d_pctp=r.get("avoided_loss_20d_pctp"),
            net_ret_after_cost_pct=r.get("net_ret_after_cost_pct"),
        )
        for r in raw_bt
    ]

    pg_ok = False
    pg_repo = try_postgres_repo(settings)
    if pg_repo is not None:
        pg_repo.init_schemas()
        pg_repo.upsert_gold(entities, persons, holdings, tenures, events, gold_prices, bench_df)
        pg_repo.upsert_event_cars(bt_rows)
        pg_repo.save_ops_state(
            alerts, list(decisions.values()), positions, snapshots[-1] if snapshots else None
        )
        pg_ok = True

    neo_ok = False
    contracts = local_repo.load_contracts()
    supply_contracts = local_repo.load_supply_contracts()
    collateral_contracts = local_repo.load_collateral_contracts()
    if _tcp_open("127.0.0.1", 7687):
        neo = Neo4jGraphStore(settings.neo4j_uri, settings.neo4j_user, settings.neo4j_password)
        neo.sync_all(
            entities, persons, holdings, tenures, events, contracts=contracts,
            supply_contracts=supply_contracts, collateral_contracts=collateral_contracts,
        )
        neo.close()
        neo_ok = True

    return {
        "postgres_synced": pg_ok,
        "neo4j_synced": neo_ok,
        "entities": len(entities),
        "holdings": len(holdings),
        "contracts": len(contracts),
        "supply_contracts": len(supply_contracts),
        "collateral_contracts": len(collateral_contracts),
        "events": len(events),
        "backtest_rows": len(bt_rows),
    }


def submit_cli_approval(
    settings: Settings,
    signal_id: str,
    decision: DecisionType,
    reason: str = "",
    data_dir: Path | None = None,
) -> dict[str, Any]:
    local_repo = LocalFileRepository((data_dir or settings.data_dir) / "state")
    alerts, pending, decisions, positions, snapshots = local_repo.load_ops_bundle()
    hitl = HitlQueue(mode="cli")
    hitl.pending = pending
    hitl.decisions = decisions
    dec = hitl.submit_cli_decision(signal_id, decision, reason=reason)
    local_repo.save_ops_bundle(alerts, hitl.pending, hitl.decisions, positions, snapshots)

    pg_repo = try_postgres_repo(settings)
    if pg_repo is not None:
        pg_repo.save_ops_state([], [dec], [], None)
    return {"signal_id": dec.signal_id, "decision": dec.decision, "reason": dec.reason}
