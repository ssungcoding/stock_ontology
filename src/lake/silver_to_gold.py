from __future__ import annotations

from collections import defaultdict
from datetime import timedelta
from typing import Any

import pandas as pd

from ontology.validator import EquityHoldingNode, ExecutiveTenureEdge


def apply_pit_revisions(
    holdings: list[EquityHoldingNode], min_stake_pct: float = 5.0
) -> list[EquityHoldingNode]:
    """Close previous holding intervals using ALL stake disclosures (including <min_stake_pct drops) first."""
    grouped: dict[tuple[str, str], list[EquityHoldingNode]] = defaultdict(list)
    for h in holdings:
        grouped[(h.holder_entity_id, h.target_entity_id)].append(h)

    resolved: list[EquityHoldingNode] = []
    for _, items in grouped.items():
        ordered = sorted(items, key=lambda x: (x.valid_from, x.rcept_no))
        dedup_by_date: dict[object, EquityHoldingNode] = {}
        for item in ordered:
            dedup_by_date[item.valid_from] = item
        timeline = sorted(dedup_by_date.values(), key=lambda x: x.valid_from)

        for idx, cur in enumerate(timeline):
            valid_to = cur.valid_to
            if idx + 1 < len(timeline):
                next_start = timeline[idx + 1].valid_from
                closed_end = next_start - timedelta(days=1)
                if valid_to is None or valid_to > closed_end:
                    valid_to = max(cur.valid_from, closed_end)
            # 종료일을 먼저 닫은 뒤, 5% 미만 구간만 활성 그래프에서 제외
            if cur.stake_pct >= min_stake_pct:
                resolved.append(cur.model_copy(update={"valid_to": valid_to}))
    return resolved


def apply_pit_executive_revisions(
    tenures: list[ExecutiveTenureEdge],
) -> list[ExecutiveTenureEdge]:
    """Close executive tenures when an executive disappears from a company's subsequent report."""
    company_dates: dict[str, list[Any]] = defaultdict(list)
    by_pair: dict[tuple[str, str], dict[Any, ExecutiveTenureEdge]] = defaultdict(dict)

    for t in tenures:
        company_dates[t.entity_id].append(t.valid_from)
        prev = by_pair[(t.person_key, t.entity_id)].get(t.valid_from)
        if prev is None or t.rcept_no > prev.rcept_no:
            by_pair[(t.person_key, t.entity_id)][t.valid_from] = t

    sorted_company_dates = {eid: sorted(set(dts)) for eid, dts in company_dates.items()}
    resolved: list[ExecutiveTenureEdge] = []

    for (_, eid), date_map in by_pair.items():
        comp_dts = sorted_company_dates[eid]
        present_idx = [i for i, dt in enumerate(comp_dts) if dt in date_map]
        if not present_idx:
            continue

        # 같은 역할과 등기 상태가 연속된 기간만 병합한다. 직책 변경은 새 공시일부터 적용한다.
        spell_start = present_idx[0]
        spell_end = present_idx[0]
        spells: list[tuple[int, int]] = []
        for idx in present_idx[1:]:
            prev = date_map[comp_dts[spell_end]]
            current = date_map[comp_dts[idx]]
            if (idx == spell_end + 1 and prev.role_title == current.role_title
                    and prev.is_registered == current.is_registered
                    and (prev.valid_to is None or prev.valid_to >= current.valid_from - timedelta(days=1))):
                spell_end = idx
            else:
                spells.append((spell_start, spell_end))
                spell_start = spell_end = idx
        spells.append((spell_start, spell_end))

        for s_idx, e_idx in spells:
            first_edge = date_map[comp_dts[s_idx]]
            last_edge = date_map[comp_dts[e_idx]]
            valid_to = last_edge.valid_to
            if e_idx + 1 < len(comp_dts):
                closed_end = comp_dts[e_idx + 1] - timedelta(days=1)
                if valid_to is None or valid_to > closed_end:
                    valid_to = max(first_edge.valid_from, closed_end)
            resolved.append(first_edge.model_copy(update={"valid_to": valid_to}))
    return resolved


def build_gold_prices(
    raw_rows: list[dict[str, Any]],
    lower_limit_pct: float = -29.5,
    anomaly_pct: float = 31.0,
) -> pd.DataFrame:
    """Compute backward-adjusted close (via bas_prc or FSC flt_rt), anomaly flag, and tradability."""
    if not raw_rows:
        return pd.DataFrame(
            columns=[
                "entity_id",
                "trade_date",
                "raw_close",
                "adj_close",
                "volume",
                "daily_ret_pct",
                "is_lower_limit_locked",
                "is_tradable",
                "price_anomaly_flag",
            ]
        )

    df = pd.DataFrame(raw_rows).copy()
    df["trade_date"] = pd.to_datetime(df["trade_date"]).dt.date
    df["raw_close"] = df["raw_close"].astype(float)
    df["volume"] = df["volume"].fillna(0).astype(int)

    parts: list[pd.DataFrame] = []
    has_bas = "bas_prc" in df.columns
    has_flt = "flt_rt" in df.columns
    has_high = "high" in df.columns
    has_low = "low" in df.columns
    has_lock = "is_lower_limit_locked" in df.columns

    for _, grp in df.groupby("entity_id", sort=False):
        g = grp.drop_duplicates(subset=["trade_date"], keep="last").sort_values("trade_date").reset_index(drop=True)
        n = len(g)
        raw_c = g["raw_close"].tolist()
        bas_c = g["bas_prc"].tolist() if has_bas else [None] * n
        flt_c = g["flt_rt"].tolist() if has_flt else [None] * n
        high_c = g["high"].tolist() if has_high else [None] * n
        low_c = g["low"].tolist() if has_low else [None] * n
        lock_c = g["is_lower_limit_locked"].tolist() if has_lock else [False] * n
        adj_factor = [1.0] * n

        # 기준가(bas_prc) 또는 금융위 공식 등락률(flt_rt)로 액면분할·권리락·감자 비율을 과거 가격에 역산 보정
        for i in range(n - 1, 0, -1):
            prev_close = float(raw_c[i - 1])
            cur_close = float(raw_c[i])
            bas_prc = bas_c[i]
            flt_rt = flt_c[i]

            ratio = 1.0
            if pd.notna(bas_prc) and float(bas_prc) > 0 and prev_close > 0:
                if abs(float(bas_prc) - prev_close) / prev_close > 0.005:
                    ratio = float(bas_prc) / prev_close
            elif pd.notna(flt_rt) and prev_close > 0 and cur_close > 0:
                official_ret = float(flt_rt)
                raw_ret = ((cur_close / prev_close) - 1.0) * 100.0
                if abs(raw_ret - official_ret) > 1.0 and (1.0 + official_ret / 100.0) > 0:
                    inferred_bas = cur_close / (1.0 + official_ret / 100.0)
                    ratio = inferred_bas / prev_close
            adj_factor[i - 1] = adj_factor[i] * ratio

        adj_c = [round(raw_c[i] * adj_factor[i], 4) for i in range(n)]
        rets: list[float | None] = [None]
        for i in range(1, n):
            rets.append(round(((adj_c[i] / adj_c[i - 1]) - 1.0) * 100.0, 4) if adj_c[i - 1] > 0 else None)

        locked_flags: list[bool] = []
        for i in range(n):
            explicit_lock = bool(lock_c[i]) if pd.notna(lock_c[i]) else False
            ret = rets[i]
            hi, lo = high_c[i], low_c[i]
            floor_lock = (
                ret is not None
                and ret <= lower_limit_pct
                and pd.notna(hi)
                and pd.notna(lo)
                and float(hi) == float(lo) == float(raw_c[i])
            )
            locked_flags.append(explicit_lock or floor_lock)

        g["adj_close"] = adj_c
        g["daily_ret_pct"] = pd.to_numeric(rets, errors="coerce")
        g["is_lower_limit_locked"] = locked_flags
        g["is_tradable"] = (g["volume"] > 0) & (~g["is_lower_limit_locked"])
        g["price_anomaly_flag"] = g["daily_ret_pct"].abs().fillna(0.0) > anomaly_pct
        parts.append(
            g[
                [
                    "entity_id",
                    "trade_date",
                    "raw_close",
                    "adj_close",
                    "volume",
                    "daily_ret_pct",
                    "is_lower_limit_locked",
                    "is_tradable",
                    "price_anomaly_flag",
                ]
            ]
        )

    return pd.concat(parts, ignore_index=True)
