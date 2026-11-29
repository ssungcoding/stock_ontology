from __future__ import annotations

from dataclasses import dataclass
from datetime import date


@dataclass
class PaperPosition:
    position_id: str
    signal_id: str
    entity_id: str
    direction: str  # SELL_AVOID | BUY_CANDIDATE
    horizon: str  # SHORT | LONG
    approved_date: date
    entry_date: date | None = None
    entry_adj_close: float | None = None
    exit_date: date | None = None
    exit_adj_close: float | None = None
    holding_days: int = 0
    deferral_days: int = 0
    status: str = "PENDING_ENTRY"  # PENDING_ENTRY | OPEN | CLOSED
    exit_reason: str | None = None
    net_pnl_pct: float | None = None
    avoided_loss_pctp: float | None = None


@dataclass(frozen=True)
class DailySnapshot:
    trade_date: date
    cum_return_pct: float
    benchmark_cum_pct: float
    alpha_pctp: float
    mdd_pct: float
    basket_avoided_loss_pctp: float
    open_positions: int


class PaperTrader:
    """하루 1회 종가 기준 % 손익 및 전체 감시 바스켓 매도 방어율(%p) 계산기."""

    def __init__(
        self,
        round_trip_cost_pct: float = 0.50,
        short_max_days: int = 20,
        short_stop_loss_pct: float = -7.0,
    ) -> None:
        self.round_trip_cost_pct = round_trip_cost_pct
        self.short_max_days = short_max_days
        self.short_stop_loss_pct = short_stop_loss_pct
        self.positions: list[PaperPosition] = []
        self.snapshots: list[DailySnapshot] = []
        self._bench_cum_factor: float = 1.0
        self._peak_equity: float = 1.0

    def restore_state(
        self, positions: list[PaperPosition], snapshots: list[DailySnapshot]
    ) -> None:
        """Restore persisted positions, benchmark cumulative factor, and peak equity across process restarts."""
        self.positions = list(positions)
        # 동일 날짜 중복 스냅샷 제거 및 날짜 순 정렬
        by_dt: dict[date, DailySnapshot] = {}
        for s in snapshots:
            by_dt[s.trade_date] = s
        self.snapshots = [by_dt[d] for d in sorted(by_dt.keys())]
        if self.snapshots:
            self._bench_cum_factor = 1.0 + (self.snapshots[-1].benchmark_cum_pct / 100.0)
            self._peak_equity = max(
                [1.0] + [1.0 + (s.cum_return_pct / 100.0) for s in self.snapshots]
            )
        else:
            self._bench_cum_factor = 1.0
            self._peak_equity = 1.0

    def register_approved_signal(
        self, signal_id: str, entity_id: str, direction: str, horizon: str, approved_date: date
    ) -> PaperPosition:
        pos = PaperPosition(
            position_id=f"POS-{len(self.positions) + 1:04d}",
            signal_id=signal_id,
            entity_id=entity_id,
            direction=direction,
            horizon=horizon,
            approved_date=approved_date,
        )
        self.positions.append(pos)
        return pos

    def step_day(
        self,
        trade_date: date,
        price_by_entity: dict[str, tuple[float, bool]],
        bench_daily_ret_pct: float = 0.0,
    ) -> DailySnapshot:
        """Advance one trading day idempotently using (adj_close, is_tradable) per entity."""
        # 동일 날짜 재실행 시 holding_days·벤치마크 누적·스냅샷 중복 생성을 원천 차단
        for existing in self.snapshots:
            if existing.trade_date == trade_date:
                return existing

        self._bench_cum_factor *= 1.0 + (bench_daily_ret_pct / 100.0)
        bench_cum_pct = round((self._bench_cum_factor - 1.0) * 100.0, 4)

        for pos in self.positions:
            if pos.status == "CLOSED":
                continue
            px_info = price_by_entity.get(pos.entity_id)
            if px_info is None:
                continue
            adj_close, is_tradable = px_info

            # 승인 익영업일 이후 최초 체결 가능일에만 진입(거래정지·점하한가 시 자동 유예)
            if pos.status == "PENDING_ENTRY" and trade_date > pos.approved_date:
                if not is_tradable:
                    pos.deferral_days += 1
                    continue
                pos.entry_date = trade_date
                pos.entry_adj_close = adj_close
                pos.status = "OPEN"
                continue

            if pos.status == "OPEN" and pos.entry_adj_close:
                pos.holding_days += 1
                raw_ret = ((adj_close / pos.entry_adj_close) - 1.0) * 100.0

                if pos.direction == "SELL_AVOID":
                    # 전체 감시 바스켓 가정: 신호 익일 매도 vs 계속 보유의 손익 차이(%p)
                    pos.avoided_loss_pctp = round((-raw_ret) - self.round_trip_cost_pct, 4)
                    horizon_limit = self.short_max_days if pos.horizon == "SHORT" else 60
                    if pos.holding_days >= horizon_limit:
                        pos.exit_date = trade_date
                        pos.exit_adj_close = adj_close
                        pos.status = "CLOSED"
                        pos.exit_reason = f"DEFENSE_WINDOW_{horizon_limit}D"
                else:
                    mtm_net = round(raw_ret - self.round_trip_cost_pct, 4)
                    pos.net_pnl_pct = mtm_net
                    if pos.horizon == "SHORT" and is_tradable:
                        if raw_ret <= self.short_stop_loss_pct:
                            pos.exit_date = trade_date
                            pos.exit_adj_close = adj_close
                            pos.status = "CLOSED"
                            pos.exit_reason = "STOP_LOSS_7PCT"
                        elif pos.holding_days >= self.short_max_days:
                            pos.exit_date = trade_date
                            pos.exit_adj_close = adj_close
                            pos.status = "CLOSED"
                            pos.exit_reason = "MAX_HOLDING_20D"

        buy_pnls = [
            p.net_pnl_pct
            for p in self.positions
            if p.direction == "BUY_CANDIDATE" and p.net_pnl_pct is not None
        ]
        cum_ret_pct = round(sum(buy_pnls) / len(buy_pnls), 4) if buy_pnls else 0.0
        equity = 1.0 + (cum_ret_pct / 100.0)
        self._peak_equity = max(self._peak_equity, equity)
        mdd_pct = round(((equity / self._peak_equity) - 1.0) * 100.0, 4)

        defense_vals = [
            p.avoided_loss_pctp
            for p in self.positions
            if p.direction == "SELL_AVOID" and p.avoided_loss_pctp is not None
        ]
        basket_defense = round(sum(defense_vals) / len(defense_vals), 4) if defense_vals else 0.0
        open_cnt = sum(1 for p in self.positions if p.status == "OPEN")

        snap = DailySnapshot(
            trade_date=trade_date,
            cum_return_pct=cum_ret_pct,
            benchmark_cum_pct=bench_cum_pct,
            alpha_pctp=round(cum_ret_pct - bench_cum_pct, 4),
            mdd_pct=mdd_pct,
            basket_avoided_loss_pctp=basket_defense,
            open_positions=open_cnt,
        )
        self.snapshots.append(snap)
        return snap
