from __future__ import annotations

from bisect import bisect_right
from collections import defaultdict
from dataclasses import dataclass
from datetime import date

import pandas as pd

from ontology.validator import DisclosureEventNode
from src.graph.neo4j_sync import InMemoryGraphStore


@dataclass(frozen=True)
class EventBacktestRow:
    rcept_no: str
    source_entity_id: str
    target_entity_id: str
    event_code: str
    direction: str
    relation_hop: int
    entry_trade_date: date
    deferral_days: int
    car_5d_pct: float | None
    car_20d_pct: float | None
    car_60d_pct: float | None
    car_120d_pct: float | None
    avoided_loss_20d_pctp: float | None
    net_ret_after_cost_pct: float | None


@dataclass(frozen=True)
class RuleGateSummary:
    event_code: str
    direction: str
    sample_count: int  # 수익률이 실제 계산된 독립 공시 사건(rcept_no) 수 (In-Sample 기준)
    mean_car_20d_pct: float | None
    mean_avoided_loss_20d_pctp: float | None
    mean_net_ret_pct: float | None
    go_live: bool
    exposure_pairs: int = 0
    oos_event_count: int = 0
    oos_mean_avoided_loss_pctp: float | None = None
    oos_mean_net_ret_pct: float | None = None
    split_cutoff_date: str | None = None


def _pct_return(start_val: float, end_val: float) -> float:
    return round(((end_val / start_val) - 1.0) * 100.0, 4)


def run_event_backtest(
    events: list[DisclosureEventNode],
    graph: InMemoryGraphStore,
    prices_df: pd.DataFrame,
    benchmark_df: pd.DataFrame,
    event_direction_map: dict[str, str],
    round_trip_cost_pct: float = 0.50,
    short_stop_loss_pct: float = -7.0,
    max_hops: int = 3,
    min_stake_pct: float = 5.0,
) -> list[EventBacktestRow]:
    """Run Point-in-Time event backtest with tradability deferral and round-trip cost deduction."""
    bench_map: dict[date, float] = {
        r.trade_date: float(r.close_val) for r in benchmark_df.itertuples(index=False)
    }
    by_entity: dict[str, tuple[list[date], list[float], list[bool]]] = {}
    for eid, grp in prices_df.groupby("entity_id", sort=False):
        sgrp = grp.sort_values("trade_date")
        by_entity[str(eid)] = (
            sgrp["trade_date"].tolist(),
            sgrp["adj_close"].astype(float).tolist(),
            sgrp["is_tradable"].astype(bool).tolist(),
        )

    rows: list[EventBacktestRow] = []
    for ev in events:
        direction = event_direction_map.get(ev.event_code)
        if not direction:
            continue
        # 시점 필터: 공시일 T 기준으로 시장이 알 수 있었던 관계만 탐색(미래 누수 차단)
        exposures = graph.query_multihop_exposure(
            ev.entity_id, as_of_date=ev.disclosed_date, max_hops=max_hops, min_stake_pct=min_stake_pct
        )
        for exp in exposures:
            series = by_entity.get(exp.target_entity_id)
            if series is None:
                continue
            dates_l, closes_l, tradables_l = series
            n_px = len(dates_l)
            start_i = bisect_right(dates_l, ev.disclosed_date)
            if start_i >= n_px:
                continue

            # T+1 영업일부터 스캔해 거래정지·점하한가이면 최초 체결 가능일까지 유예
            entry_idx: int | None = None
            deferral_days = 0
            for idx in range(start_i, n_px):
                if tradables_l[idx]:
                    entry_idx = idx
                    break
                deferral_days += 1
            if entry_idx is None:
                continue

            entry_date = dates_l[entry_idx]
            entry_px = closes_l[entry_idx]
            entry_bench = bench_map.get(entry_date)

            def _calc_car(window: int) -> tuple[float | None, float | None]:
                t_idx = entry_idx + window
                if t_idx >= n_px:
                    return None, None
                end_date = dates_l[t_idx]
                end_px = closes_l[t_idx]
                stock_ret = _pct_return(entry_px, end_px)
                end_bench = bench_map.get(end_date)
                bench_ret = _pct_return(entry_bench, end_bench) if (entry_bench and end_bench) else 0.0
                return round(stock_ret - bench_ret, 4), stock_ret

            car_5, _ = _calc_car(5)
            car_20, ret_20 = _calc_car(20)
            car_60, _ = _calc_car(60)
            car_120, _ = _calc_car(120)

            avoided_20: float | None = None
            net_ret: float | None = None
            if direction == "SELL_AVOID" and ret_20 is not None:
                avoided_20 = round((-ret_20) - round_trip_cost_pct, 4)
                net_ret = avoided_20
            elif direction == "BUY_CANDIDATE":
                max_end = min(entry_idx + 20, n_px - 1)
                exit_px: float | None = None
                for k in range(entry_idx + 1, max_end + 1):
                    px_k = closes_l[k]
                    if tradables_l[k] and _pct_return(entry_px, px_k) <= short_stop_loss_pct:
                        exit_px = px_k
                        break
                if exit_px is None and entry_idx + 20 < n_px:
                    exit_px = closes_l[entry_idx + 20]
                if exit_px is not None:
                    net_ret = round(_pct_return(entry_px, exit_px) - round_trip_cost_pct, 4)

            rows.append(
                EventBacktestRow(
                    rcept_no=ev.rcept_no,
                    source_entity_id=ev.entity_id,
                    target_entity_id=exp.target_entity_id,
                    event_code=ev.event_code,
                    direction=direction,
                    relation_hop=exp.hops,
                    entry_trade_date=entry_date,
                    deferral_days=deferral_days,
                    car_5d_pct=car_5,
                    car_20d_pct=car_20,
                    car_60d_pct=car_60,
                    car_120d_pct=car_120,
                    avoided_loss_20d_pctp=avoided_20,
                    net_ret_after_cost_pct=net_ret,
                )
            )
    return rows


def _event_level_means(
    items: list[EventBacktestRow], direction: str
) -> tuple[int, int, float | None, float | None, float | None]:
    """Aggregate rows equally per independent disclosure event (rcept_no), counting ONLY evaluated metrics."""
    by_event: dict[str, list[EventBacktestRow]] = defaultdict(list)
    for x in items:
        metric = x.avoided_loss_20d_pctp if direction == "SELL_AVOID" else x.net_ret_after_cost_pct
        if metric is not None:
            by_event[x.rcept_no].append(x)

    if not by_event:
        return 0, 0, None, None, None

    ev_cars: list[float] = []
    ev_avoids: list[float] = []
    ev_nets: list[float] = []
    valid_pairs = 0

    for ev_rows in by_event.values():
        valid_pairs += len(ev_rows)
        cars = [r.car_20d_pct for r in ev_rows if r.car_20d_pct is not None]
        avoids = [r.avoided_loss_20d_pctp for r in ev_rows if r.avoided_loss_20d_pctp is not None]
        nets = [r.net_ret_after_cost_pct for r in ev_rows if r.net_ret_after_cost_pct is not None]
        if cars:
            ev_cars.append(sum(cars) / len(cars))
        if avoids:
            ev_avoids.append(sum(avoids) / len(avoids))
        if nets:
            ev_nets.append(sum(nets) / len(nets))

    mean_car = round(sum(ev_cars) / len(ev_cars), 4) if ev_cars else None
    mean_avoid = round(sum(ev_avoids) / len(ev_avoids), 4) if ev_avoids else None
    mean_net = round(sum(ev_nets) / len(ev_nets), 4) if ev_nets else None
    return len(by_event), valid_pairs, mean_car, mean_avoid, mean_net


def evaluate_go_nogo(
    rows: list[EventBacktestRow],
    min_samples: int = 15,
    is_cutoff_date: date | None = None,
) -> list[RuleGateSummary]:
    """Activate rules only when evaluated independent events >= min_samples and IS expectation > 0."""
    grouped: dict[tuple[str, str], list[EventBacktestRow]] = defaultdict(list)
    for r in rows:
        grouped[(r.event_code, r.direction)].append(r)

    summaries: list[RuleGateSummary] = []
    for (event_code, direction), items in sorted(grouped.items()):
        if is_cutoff_date is not None:
            is_items = [x for x in items if x.entry_trade_date <= is_cutoff_date]
            oos_items = [x for x in items if x.entry_trade_date > is_cutoff_date]
        else:
            is_items = items
            oos_items = []

        is_events, is_pairs, mean_car, mean_avoid, mean_net = _event_level_means(is_items, direction)
        oos_events, _, _, oos_avoid, oos_net = _event_level_means(oos_items, direction)
        cutoff_str = is_cutoff_date.isoformat() if is_cutoff_date else None

        if is_events < min_samples:
            summaries.append(
                RuleGateSummary(
                    event_code=event_code,
                    direction=direction,
                    sample_count=is_events,
                    mean_car_20d_pct=None,
                    mean_avoided_loss_20d_pctp=None,
                    mean_net_ret_pct=None,
                    go_live=False,
                    exposure_pairs=is_pairs,
                    oos_event_count=oos_events,
                    oos_mean_avoided_loss_pctp=oos_avoid if oos_events >= 5 else None,
                    oos_mean_net_ret_pct=oos_net if oos_events >= 5 else None,
                    split_cutoff_date=cutoff_str,
                )
            )
            continue

        key_metric = mean_avoid if direction == "SELL_AVOID" else mean_net
        go_live = key_metric is not None and key_metric > 0.0
        summaries.append(
            RuleGateSummary(
                event_code=event_code,
                direction=direction,
                sample_count=is_events,
                mean_car_20d_pct=mean_car,
                mean_avoided_loss_20d_pctp=mean_avoid,
                mean_net_ret_pct=mean_net,
                go_live=go_live,
                exposure_pairs=is_pairs,
                oos_event_count=oos_events,
                oos_mean_avoided_loss_pctp=oos_avoid if oos_events >= 5 else None,
                oos_mean_net_ret_pct=oos_net if oos_events >= 5 else None,
                split_cutoff_date=cutoff_str,
            )
        )
    return summaries
