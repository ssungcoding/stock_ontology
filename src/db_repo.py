from __future__ import annotations

import json
from dataclasses import asdict
from datetime import date, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import pandas as pd

from ontology.validator import (
    CollateralContractNode,
    CreditContractNode,
    DisclosureEventNode,
    EntityNode,
    EquityHoldingNode,
    ExecutiveTenureEdge,
    PersonNode,
    SupplyContractNode,
)
from src.backtest.engine import EventBacktestRow, RuleGateSummary, evaluate_go_nogo
from src.config import PROJECT_ROOT, Settings
from src.db import get_conn
from src.paper_trader.hitl import HitlDecision, PendingSignal
from src.paper_trader.trader import DailySnapshot, PaperPosition


def _json_default(obj: Any) -> Any:
    if isinstance(obj, (date, datetime)):
        return obj.isoformat()
    raise TypeError(f"JSON 직렬화 불가: {type(obj)}")


class PostgresRepository:
    """PostgreSQL silver/gold/semantic/ops 영속화 저장소."""

    def __init__(self, dsn: str) -> None:
        self.dsn = dsn

    def init_schemas(self) -> None:
        ddl_files = [
            PROJECT_ROOT / "sql" / "01_init_schemas.sql",
            PROJECT_ROOT / "semantic" / "02_views.sql",
        ]
        with get_conn(self.dsn) as conn:
            with conn.cursor() as cur:  # type: ignore[attr-defined]
                for path in ddl_files:
                    cur.execute(path.read_text(encoding="utf-8"))

    def upsert_gold(
        self,
        entities: list[EntityNode],
        persons: list[PersonNode],
        holdings: list[EquityHoldingNode],
        tenures: list[ExecutiveTenureEdge],
        events: list[DisclosureEventNode],
        prices_df: pd.DataFrame,
        bench_df: pd.DataFrame,
    ) -> None:
        with get_conn(self.dsn) as conn:
            with conn.cursor() as cur:  # type: ignore[attr-defined]
                for e in entities:
                    cur.execute(
                        """
                        INSERT INTO gold.dim_entity (entity_id, entity_type, stock_code, entity_name, market, is_delisted)
                        VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (entity_id) DO UPDATE SET
                            entity_type = EXCLUDED.entity_type,
                            stock_code = COALESCE(EXCLUDED.stock_code, gold.dim_entity.stock_code),
                            entity_name = EXCLUDED.entity_name,
                            is_delisted = EXCLUDED.is_delisted
                        """,
                        (e.entity_id, e.entity_type, e.stock_code, e.entity_name, e.market, e.is_delisted),
                    )
                for p in persons:
                    cur.execute(
                        """
                        INSERT INTO gold.dim_person (person_key, masked_name)
                        VALUES (%s, %s)
                        ON CONFLICT (person_key) DO UPDATE SET masked_name = EXCLUDED.masked_name
                        """,
                        (p.person_key, p.masked_name),
                    )
                for h in holdings:
                    cur.execute(
                        """
                        INSERT INTO gold.fact_equity_holding (
                            holding_id, holder_entity_id, target_entity_id, stake_pct,
                            relation_type, rcept_no, match_stage, valid_from, valid_to
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (holding_id) DO UPDATE SET
                            stake_pct = EXCLUDED.stake_pct,
                            valid_to = EXCLUDED.valid_to
                        """,
                        (
                            h.holding_id,
                            h.holder_entity_id,
                            h.target_entity_id,
                            h.stake_pct,
                            h.relation_type,
                            h.rcept_no,
                            h.match_stage,
                            h.valid_from,
                            h.valid_to,
                        ),
                    )
                for t in tenures:
                    cur.execute(
                        """
                        INSERT INTO gold.fact_executive_tenure (
                            person_key, entity_id, role_title, is_registered, rcept_no, valid_from, valid_to
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (person_key, entity_id, rcept_no) DO UPDATE SET
                            role_title = EXCLUDED.role_title,
                            valid_to = EXCLUDED.valid_to
                        """,
                        (t.person_key, t.entity_id, t.role_title, t.is_registered, t.rcept_no, t.valid_from, t.valid_to),
                    )
                for ev in events:
                    cur.execute(
                        """
                        INSERT INTO gold.fact_disclosure_event (
                            rcept_no, entity_id, event_code, disclosed_date, report_nm, metric_value
                        ) VALUES (%s, %s, %s, %s, %s, %s)
                        ON CONFLICT (rcept_no) DO UPDATE SET
                            report_nm = EXCLUDED.report_nm,
                            metric_value = EXCLUDED.metric_value
                        """,
                        (ev.rcept_no, ev.entity_id, ev.event_code, ev.disclosed_date, ev.report_nm, ev.metric_value),
                    )
                for r in prices_df.itertuples(index=False):
                    ret_val = None if pd.isna(r.daily_ret_pct) else float(r.daily_ret_pct)
                    cur.execute(
                        """
                        INSERT INTO gold.fact_daily_price (
                            entity_id, trade_date, raw_close, adj_close, volume,
                            daily_ret_pct, is_lower_limit_locked, is_tradable, price_anomaly_flag
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (entity_id, trade_date) DO UPDATE SET
                            raw_close = EXCLUDED.raw_close,
                            adj_close = EXCLUDED.adj_close,
                            volume = EXCLUDED.volume,
                            daily_ret_pct = EXCLUDED.daily_ret_pct,
                            is_lower_limit_locked = EXCLUDED.is_lower_limit_locked,
                            is_tradable = EXCLUDED.is_tradable,
                            price_anomaly_flag = EXCLUDED.price_anomaly_flag
                        """,
                        (
                            r.entity_id,
                            r.trade_date,
                            float(r.raw_close),
                            float(r.adj_close),
                            int(r.volume),
                            ret_val,
                            bool(r.is_lower_limit_locked),
                            bool(r.is_tradable),
                            bool(r.price_anomaly_flag),
                        ),
                    )
                for r in bench_df.itertuples(index=False):
                    idx_code = getattr(r, "index_code", "KOSPI")
                    d_ret = getattr(r, "daily_ret_pct", 0.0)
                    cur.execute(
                        """
                        INSERT INTO gold.fact_market_index (index_code, trade_date, close_val, daily_ret_pct)
                        VALUES (%s, %s, %s, %s)
                        ON CONFLICT (index_code, trade_date) DO UPDATE SET
                            close_val = EXCLUDED.close_val,
                            daily_ret_pct = EXCLUDED.daily_ret_pct
                        """,
                        (idx_code, r.trade_date, float(r.close_val), float(d_ret)),
                    )

    def upsert_event_cars(self, rows: list[EventBacktestRow]) -> None:
        with get_conn(self.dsn) as conn:
            with conn.cursor() as cur:  # type: ignore[attr-defined]
                for r in rows:
                    cur.execute(
                        """
                        INSERT INTO gold.fact_event_car (
                            rcept_no, target_entity_id, relation_hop, entry_trade_date, deferral_days,
                            car_5d_pct, car_20d_pct, car_60d_pct, car_120d_pct,
                            avoided_loss_20d_pctp, net_ret_after_cost_pct
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (rcept_no, target_entity_id) DO UPDATE SET
                            entry_trade_date = EXCLUDED.entry_trade_date,
                            deferral_days = EXCLUDED.deferral_days,
                            car_20d_pct = EXCLUDED.car_20d_pct,
                            avoided_loss_20d_pctp = EXCLUDED.avoided_loss_20d_pctp,
                            net_ret_after_cost_pct = EXCLUDED.net_ret_after_cost_pct
                        """,
                        (
                            r.rcept_no,
                            r.target_entity_id,
                            r.relation_hop,
                            r.entry_trade_date,
                            r.deferral_days,
                            r.car_5d_pct,
                            r.car_20d_pct,
                            r.car_60d_pct,
                            r.car_120d_pct,
                            r.avoided_loss_20d_pctp,
                            r.net_ret_after_cost_pct,
                        ),
                    )

    def fetch_semantic_stats(self) -> dict[str, tuple[int, float | None]]:
        with get_conn(self.dsn) as conn:
            with conn.cursor() as cur:  # type: ignore[attr-defined]
                cur.execute(
                    """
                    SELECT event_code, SUM(sample_count)::INT, AVG(mean_car_20d_pct)
                    FROM semantic.v_rule_car_stats
                    GROUP BY event_code
                    """
                )
                return {
                    row[0]: (int(row[1]), float(row[2]) if row[2] is not None else None)
                    for row in cur.fetchall()
                }

    def fetch_ignore_counts(self) -> dict[tuple[str, str], int]:
        with get_conn(self.dsn) as conn:
            with conn.cursor() as cur:  # type: ignore[attr-defined]
                cur.execute(
                    "SELECT rule_id, target_entity_id, ignore_count FROM semantic.v_rule_feedback_priority"
                )
                return {(row[0], row[1]): int(row[2]) for row in cur.fetchall()}

    def save_ops_state(
        self,
        alerts: list[dict[str, Any]],
        decisions: list[HitlDecision],
        positions: list[PaperPosition],
        snapshot: DailySnapshot | None,
    ) -> None:
        with get_conn(self.dsn) as conn:
            with conn.cursor() as cur:  # type: ignore[attr-defined]
                for a in alerts:
                    cur.execute(
                        """
                        INSERT INTO ops.signal_alert (
                            signal_id, signal_date, target_entity_id, source_rcept_no, rule_id,
                            horizon, direction, relation_path, match_stage, sample_count,
                            hist_mean_car_pct, draft_summary, factcheck_passed, priority_score
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (signal_id) DO NOTHING
                        """,
                        (
                            a["signal_id"],
                            a["signal_date"],
                            a["target_entity_id"],
                            a["source_rcept_no"],
                            a["rule_id"],
                            a.get("horizon", "SHORT"),
                            a["direction"],
                            a["relation_path"],
                            a.get("match_stage", "EXACT"),
                            int(a.get("sample_count", 0)),
                            a.get("hist_mean_car_pct"),
                            a.get("draft_summary", ""),
                            bool(a.get("factcheck_passed", True)),
                            float(a.get("priority_score", 1.0)),
                        ),
                    )
                for d in decisions:
                    cur.execute(
                        """
                        INSERT INTO ops.hitl_decision (signal_id, decision, reason, decided_at, channel)
                        VALUES (%s, %s, %s, %s, %s)
                        ON CONFLICT (signal_id) DO UPDATE SET
                            decision = EXCLUDED.decision,
                            reason = EXCLUDED.reason,
                            decided_at = EXCLUDED.decided_at
                        """,
                        (d.signal_id, d.decision, d.reason, d.decided_at, d.channel),
                    )
                for p in positions:
                    cur.execute(
                        """
                        INSERT INTO ops.paper_position (
                            position_id, signal_id, entity_id, direction, horizon, approved_date,
                            entry_date, entry_adj_close, exit_date, exit_adj_close,
                            holding_days, status, exit_reason, net_pnl_pct, avoided_loss_pctp
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (position_id) DO UPDATE SET
                            entry_date = EXCLUDED.entry_date,
                            entry_adj_close = EXCLUDED.entry_adj_close,
                            exit_date = EXCLUDED.exit_date,
                            exit_adj_close = EXCLUDED.exit_adj_close,
                            holding_days = EXCLUDED.holding_days,
                            status = EXCLUDED.status,
                            exit_reason = EXCLUDED.exit_reason,
                            net_pnl_pct = EXCLUDED.net_pnl_pct,
                            avoided_loss_pctp = EXCLUDED.avoided_loss_pctp
                        """,
                        (
                            p.position_id,
                            p.signal_id,
                            p.entity_id,
                            p.direction,
                            p.horizon,
                            p.approved_date,
                            p.entry_date,
                            p.entry_adj_close,
                            p.exit_date,
                            p.exit_adj_close,
                            p.holding_days,
                            p.status,
                            p.exit_reason,
                            p.net_pnl_pct,
                            p.avoided_loss_pctp,
                        ),
                    )
                if snapshot is not None:
                    cur.execute(
                        """
                        INSERT INTO ops.daily_portfolio_snapshot (
                            trade_date, cum_return_pct, benchmark_cum_pct, alpha_pctp,
                            mdd_pct, basket_avoided_loss_pctp, open_positions
                        ) VALUES (%s, %s, %s, %s, %s, %s, %s)
                        ON CONFLICT (trade_date) DO UPDATE SET
                            cum_return_pct = EXCLUDED.cum_return_pct,
                            benchmark_cum_pct = EXCLUDED.benchmark_cum_pct,
                            alpha_pctp = EXCLUDED.alpha_pctp,
                            mdd_pct = EXCLUDED.mdd_pct,
                            basket_avoided_loss_pctp = EXCLUDED.basket_avoided_loss_pctp,
                            open_positions = EXCLUDED.open_positions
                        """,
                        (
                            snapshot.trade_date,
                            snapshot.cum_return_pct,
                            snapshot.benchmark_cum_pct,
                            snapshot.alpha_pctp,
                            snapshot.mdd_pct,
                            snapshot.basket_avoided_loss_pctp,
                            snapshot.open_positions,
                        ),
                    )


class LocalFileRepository:
    """shortcut: JSON/Parquet local state mirror so orchestration works without live Docker Postgres."""

    def __init__(self, state_dir: Path) -> None:
        self.state_dir = state_dir
        self.state_dir.mkdir(parents=True, exist_ok=True)

    def _write_json(self, name: str, payload: Any) -> None:
        (self.state_dir / name).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2, default=_json_default),
            encoding="utf-8",
        )

    def _read_json(self, name: str, default: Any) -> Any:
        p = self.state_dir / name
        if not p.exists():
            return default
        return json.loads(p.read_text(encoding="utf-8"))

    def save_gold(
        self,
        entities: list[EntityNode],
        persons: list[PersonNode],
        holdings: list[EquityHoldingNode],
        tenures: list[ExecutiveTenureEdge],
        events: list[DisclosureEventNode],
        prices_df: pd.DataFrame,
        bench_df: pd.DataFrame,
    ) -> None:
        self._write_json("gold_entities.json", [e.model_dump(mode="json") for e in entities])
        self._write_json("gold_persons.json", [p.model_dump(mode="json") for p in persons])
        self._write_json("gold_holdings.json", [h.model_dump(mode="json") for h in holdings])
        self._write_json("gold_tenures.json", [t.model_dump(mode="json") for t in tenures])
        self._write_json("gold_events.json", [ev.model_dump(mode="json") for ev in events])
        if not prices_df.empty:
            prices_df.to_parquet(self.state_dir / "gold_prices.parquet", index=False)
        if not bench_df.empty:
            bench_df.to_parquet(self.state_dir / "gold_benchmark.parquet", index=False)

    def load_gold(
        self,
    ) -> tuple[
        list[EntityNode],
        list[PersonNode],
        list[EquityHoldingNode],
        list[ExecutiveTenureEdge],
        list[DisclosureEventNode],
        pd.DataFrame,
        pd.DataFrame,
    ]:
        entities = [EntityNode(**r) for r in self._read_json("gold_entities.json", [])]
        persons = [PersonNode(**r) for r in self._read_json("gold_persons.json", [])]
        holdings = [EquityHoldingNode(**r) for r in self._read_json("gold_holdings.json", [])]
        tenures = [ExecutiveTenureEdge(**r) for r in self._read_json("gold_tenures.json", [])]
        events = [DisclosureEventNode(**r) for r in self._read_json("gold_events.json", [])]
        px_p = self.state_dir / "gold_prices.parquet"
        bm_p = self.state_dir / "gold_benchmark.parquet"
        prices_df = pd.read_parquet(px_p) if px_p.exists() else pd.DataFrame()
        bench_df = pd.read_parquet(bm_p) if bm_p.exists() else pd.DataFrame()
        if not prices_df.empty:
            prices_df["trade_date"] = pd.to_datetime(prices_df["trade_date"]).dt.date
        if not bench_df.empty:
            bench_df["trade_date"] = pd.to_datetime(bench_df["trade_date"]).dt.date
        return entities, persons, holdings, tenures, events, prices_df, bench_df

    def save_contracts(self, contracts: list[CreditContractNode]) -> None:
        self._write_json("gold_contracts.json", [c.model_dump(mode="json") for c in contracts])

    def load_contracts(self) -> list[CreditContractNode]:
        return [CreditContractNode(**r) for r in self._read_json("gold_contracts.json", [])]

    def _write_contract_snapshot(self, name: str, payload: list[dict[str, Any]]) -> None:
        with NamedTemporaryFile(mode="w", encoding="utf-8", dir=self.state_dir, delete=False) as out:
            staged = Path(out.name)
            json.dump(payload, out, ensure_ascii=False, indent=2)
        staged.replace(self.state_dir / name)

    def save_supply_contracts(self, contracts: list[SupplyContractNode]) -> None:
        self._write_contract_snapshot("gold_supply_contracts.json", [c.model_dump(mode="json") for c in contracts])

    def load_supply_contracts(self) -> list[SupplyContractNode]:
        return [SupplyContractNode(**r) for r in self._read_json("gold_supply_contracts.json", [])]

    def save_supply_orders(self, orders: list[dict[str, Any]]) -> None:
        self._write_contract_snapshot("gold_supply_orders.json", orders)

    def load_supply_orders(self) -> list[dict[str, Any]]:
        return list(self._read_json("gold_supply_orders.json", []))

    def save_financials(self, records: list[dict[str, Any]]) -> None:
        self._write_contract_snapshot("gold_financials.json", records)

    def load_financials(self) -> list[dict[str, Any]]:
        return list(self._read_json("gold_financials.json", []))

    def save_collateral_contracts(self, contracts: list[CollateralContractNode]) -> None:
        self._write_contract_snapshot("gold_collateral_contracts.json", [c.model_dump(mode="json") for c in contracts])

    def load_collateral_contracts(self) -> list[CollateralContractNode]:
        return [CollateralContractNode(**r) for r in self._read_json("gold_collateral_contracts.json", [])]

    def save_backtest(self, rows: list[EventBacktestRow], summaries: list[RuleGateSummary]) -> None:
        self._write_json("backtest_rows.json", [asdict(r) for r in rows])
        self._write_json("go_nogo_rules.json", [asdict(s) for s in summaries])

    def load_semantic_stats(self) -> tuple[dict[str, tuple[int, float | None]], set[str] | None]:
        p = self.state_dir / "go_nogo_rules.json"
        if not p.exists():
            return {}, None
        raw = self._read_json("go_nogo_rules.json", [])
        stats: dict[str, tuple[int, float | None]] = {}
        active_events: set[str] = set()
        for r in raw:
            stats[r["event_code"]] = (int(r["sample_count"]), r.get("mean_car_20d_pct"))
            if r.get("go_live"):
                active_events.add(r["event_code"])
        return stats, active_events

    def save_ops_bundle(
        self,
        alerts: list[dict[str, Any]],
        pending: dict[str, PendingSignal],
        decisions: dict[str, HitlDecision],
        positions: list[PaperPosition],
        snapshots: list[DailySnapshot],
    ) -> None:
        self._write_json("ops_alerts.json", alerts)
        self._write_json("ops_pending.json", {k: asdict(v) for k, v in pending.items()})
        self._write_json("ops_decisions.json", {k: asdict(v) for k, v in decisions.items()})
        self._write_json("ops_positions.json", [asdict(p) for p in positions])
        self._write_json("ops_snapshots.json", [asdict(s) for s in snapshots])

    def load_ops_bundle(
        self,
    ) -> tuple[
        list[dict[str, Any]],
        dict[str, PendingSignal],
        dict[str, HitlDecision],
        list[PaperPosition],
        list[DailySnapshot],
    ]:
        alerts = self._read_json("ops_alerts.json", [])
        raw_pending = self._read_json("ops_pending.json", {})
        pending = {
            k: PendingSignal(
                signal_id=v["signal_id"],
                summary=v["summary"],
                created_at=datetime.fromisoformat(v["created_at"]),
            )
            for k, v in raw_pending.items()
        }
        raw_dec = self._read_json("ops_decisions.json", {})
        decisions = {
            k: HitlDecision(
                signal_id=v["signal_id"],
                decision=v["decision"],
                reason=v["reason"],
                decided_at=datetime.fromisoformat(v["decided_at"]),
                channel=v["channel"],
            )
            for k, v in raw_dec.items()
        }
        positions: list[PaperPosition] = []
        for p in self._read_json("ops_positions.json", []):
            positions.append(
                PaperPosition(
                    position_id=p["position_id"],
                    signal_id=p["signal_id"],
                    entity_id=p["entity_id"],
                    direction=p["direction"],
                    horizon=p["horizon"],
                    approved_date=date.fromisoformat(p["approved_date"]),
                    entry_date=date.fromisoformat(p["entry_date"]) if p.get("entry_date") else None,
                    entry_adj_close=p.get("entry_adj_close"),
                    exit_date=date.fromisoformat(p["exit_date"]) if p.get("exit_date") else None,
                    exit_adj_close=p.get("exit_adj_close"),
                    holding_days=int(p.get("holding_days", 0)),
                    deferral_days=int(p.get("deferral_days", 0)),
                    status=p["status"],
                    exit_reason=p.get("exit_reason"),
                    net_pnl_pct=p.get("net_pnl_pct"),
                    avoided_loss_pctp=p.get("avoided_loss_pctp"),
                )
            )
        snapshots = [
            DailySnapshot(
                trade_date=date.fromisoformat(s["trade_date"]),
                cum_return_pct=float(s["cum_return_pct"]),
                benchmark_cum_pct=float(s["benchmark_cum_pct"]),
                alpha_pctp=float(s["alpha_pctp"]),
                mdd_pct=float(s["mdd_pct"]),
                basket_avoided_loss_pctp=float(s["basket_avoided_loss_pctp"]),
                open_positions=int(s["open_positions"]),
            )
            for s in self._read_json("ops_snapshots.json", [])
        ]
        return alerts, pending, decisions, positions, snapshots


def try_postgres_repo(settings: Settings) -> PostgresRepository | None:
    """Return PostgresRepository if psycopg is installed and DB accepts connections, else None."""
    try:
        with get_conn(settings.postgres_dsn) as conn:
            with conn.cursor() as cur:  # type: ignore[attr-defined]
                cur.execute("SELECT 1")
        return PostgresRepository(settings.postgres_dsn)
    except Exception:
        return None
