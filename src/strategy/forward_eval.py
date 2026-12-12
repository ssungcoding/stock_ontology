"""Tamper-evident forward validation protocol (freeze -> KST real-time decide -> settle)."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import date, datetime, time, timedelta, timezone
from decimal import Decimal
from hashlib import sha256
from pathlib import Path
from typing import Any, Callable, Literal
from zoneinfo import ZoneInfo

import yaml

from src.core.config import PROJECT_ROOT, Settings
from src.strategy.market_data import MonthlyData, _as_date
from src.strategy.ontology_context import RELATIONS, build_decision_input
from src.strategy.portfolio_sim import (
    PORTFOLIO_PROMPT,
    ActionPlan,
    Portfolio,
    _audit_evidence,
    generate_decision_dates,
    mock_plan,
    portfolio_task,
    rebalance,
)
from src.strategy.reporting import ARMS, GPT_ARMS, _atomic_text, max_drawdown
from src.strategy.signal_gate import (
    calibrate_allowed_families,
    calibrate_regime_families,
    filter_verified_linked_events,
    market_regime,
)
from src.strategy.web_gpt import SEARCH_LIMIT, IncompleteResponse, ask_web, is_post_as_of_url, web_client

KST = ZoneInfo("Asia/Seoul")
KRX_OPEN_KST = time(9, 0)
KRX_CLOSE_KST = time(15, 30)
DEFAULT_CUTOFF_KST = "08:50"


def _now_kst(clock: datetime | None = None) -> datetime:
    if clock is None:
        return datetime.now(KST)
    return clock.astimezone(KST) if clock.tzinfo is not None else clock.replace(tzinfo=KST)


def _parse_hhmm(value: str) -> time:
    parts = value.strip().split(":")
    if len(parts) != 2:
        raise ValueError(f"잘못된 KST 시각 형식(HH:MM 필요): {value!r}")
    t = time(int(parts[0]), int(parts[1]))
    if t >= KRX_OPEN_KST:
        raise ValueError(f"결정 마감 시각({value})은 장 개시(09:00 KST) 이전이어야 합니다.")
    return t


def _canonical_sha256(obj: Any) -> str:
    return sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _verify_manifest(experiment_dir: Path) -> dict[str, Any]:
    path = experiment_dir / "manifest.json"
    if not path.exists():
        raise FileNotFoundError(f"전진 검증 manifest가 없습니다: {path}")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    recorded_hash = manifest.get("protocol_hash")
    body = {k: v for k, v in manifest.items() if k != "protocol_hash"}
    if not recorded_hash or _canonical_sha256(body) != recorded_hash:
        raise ValueError("전진 검증 manifest의 해시가 일치하지 않습니다 (프로토콜 변조 의심).")
    if manifest.get("mode") not in ("live", "mock"):
        raise ValueError("전진 검증 manifest에 유효한 실행 모드(live/mock)가 고정되어 있지 않습니다.")
    return manifest


def _load_verified_decisions(experiment_dir: Path, manifest: dict[str, Any]) -> list[dict[str, Any]]:
    dec_dir = experiment_dir / "decisions"
    if not dec_dir.exists():
        return []
    records: list[dict[str, Any]] = []
    prev_hash = manifest["protocol_hash"]
    for path in sorted(dec_dir.glob("*.json")):
        rec = json.loads(path.read_text(encoding="utf-8"))
        if rec.get("prev_hash") != prev_hash:
            raise ValueError(f"결정 기록 해시 체인이 끊겼습니다: {path.name}")
        body = {k: v for k, v in rec.items() if k != "record_hash"}
        expected = _canonical_sha256(body)
        if rec.get("record_hash") != expected:
            raise ValueError(f"결정 기록이 사후 변조되었습니다: {path.name}")
        if rec.get("mode") != manifest["mode"]:
            raise ValueError(
                f"결정 기록 모드({rec.get('mode')})가 manifest 고정 모드({manifest['mode']})와 다릅니다: {path.name}"
            )
        prev_hash = expected
        records.append(rec)
    return records


def _has_prices_on_or_after(data: MonthlyData, due: date) -> bool:
    if any(day >= due for day in data.index):
        return True
    return any(q.day >= due for quotes in data.quotes.values() for q in quotes)


def init_forward_experiment(
    experiment_dir: Path,
    *,
    universe_file: Path,
    start_date: date,
    end_date: date,
    rebalance_days: list[int] | tuple[int, ...] = (1, 11, 21),
    initial_cash_krw: Decimal = Decimal("50000000"),
    position_cap_pct: Decimal = Decimal("20.0"),
    fee_per_side_pct: Decimal = Decimal("0.25"),
    model: str = "gpt-6-luna",
    mode: Literal["live", "mock"] = "live",
    decision_cutoff_kst: str = DEFAULT_CUTOFF_KST,
    data: MonthlyData | None = None,
    require_verified_signals: bool = True,
    use_regime_gate: bool = True,
    now_kst: datetime | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Freeze mode, universe, KST cutoff, rules, and pre-calibrated signal gate strictly BEFORE start_date."""
    if mode not in ("live", "mock"):
        raise ValueError(f"지원하지 않는 전진 검증 모드: {mode!r}")
    _parse_hhmm(decision_cutoff_kst)
    clock_dt = _now_kst(now_kst) if now_kst is not None else (
        datetime.combine(today, time(8, 0), tzinfo=KST) if today is not None else _now_kst()
    )
    clock_today = clock_dt.date()

    manifest_path = experiment_dir / "manifest.json"
    if manifest_path.exists():
        raise ValueError(f"이미 초기화된 전진 검증 폴더입니다: {experiment_dir}")
    if start_date < clock_today:
        raise ValueError(
            f"전진 검증 시작일({start_date})은 오늘({clock_today}) 이후여야 합니다. 과거 소급 시작은 금지됩니다."
        )
    if start_date == clock_today and clock_dt.time() > _parse_hhmm(decision_cutoff_kst):
        raise ValueError(
            f"시작일({start_date}) 결정 마감 시각({decision_cutoff_kst} KST)이 이미 경과했습니다."
        )
    uni_path = universe_file if universe_file.is_absolute() else (PROJECT_ROOT / universe_file)
    uni_cfg = yaml.safe_load(uni_path.read_text(encoding="utf-8")) or {}
    uni_as_of = _as_date(uni_cfg.get("as_of_date"))
    if uni_as_of is None:
        raise ValueError("유니버스 파일에 유효한 as_of_date가 필요합니다.")
    if uni_as_of > start_date or uni_as_of > clock_today:
        raise ValueError(
            f"유니버스 확정일({uni_as_of})은 시작일({start_date})과 오늘({clock_today}) 이전이어야 합니다."
        )
    watch = uni_cfg.get("watch_universe") or []
    universe = [
        {"entity_id": str(item["corp_code"]).zfill(8), "name": str(item.get("name") or item["corp_code"])}
        for item in watch
        if item.get("corp_code")
    ]
    if not universe:
        raise ValueError("유니버스에 종목이 없습니다.")

    dates = generate_decision_dates(start_date, end_date, rebalance_days)
    verified_families: list[str] | None = None
    regime_families: dict[str, list[str]] | None = None
    calibrations: list[dict] | None = None
    regime_calibrations: list[dict] | None = None
    if require_verified_signals:
        if data is not None:
            verified_families, calibrations = calibrate_allowed_families(
                data, start_date, float(fee_per_side_pct), rebalance_days=rebalance_days,
            )
            if use_regime_gate:
                regime_families, regime_calibrations = calibrate_regime_families(
                    data, start_date, float(fee_per_side_pct), rebalance_days=rebalance_days,
                )
        else:
            verified_families, calibrations = [], []
            if use_regime_gate:
                regime_families, regime_calibrations = {"BULL": [], "BEAR": []}, []

    body: dict[str, Any] = {
        "protocol": "forward-paired-web-v2",
        "mode": mode,
        "frozen_on": clock_today.isoformat(),
        "frozen_at_kst": clock_dt.isoformat(),
        "frozen_at_utc": clock_dt.astimezone(timezone.utc).isoformat(),
        "decision_cutoff_kst": decision_cutoff_kst,
        "universe_file": str(universe_file),
        "universe_as_of": uni_as_of.isoformat(),
        "universe": sorted(universe, key=lambda r: r["entity_id"]),
        "decision_dates": [d.isoformat() for d in dates],
        "initial_cash_krw": float(initial_cash_krw),
        "position_cap_pct": float(position_cap_pct),
        "fee_per_side_pct": float(fee_per_side_pct),
        "model": "mock" if mode == "mock" else model,
        "max_tool_calls": SEARCH_LIMIT,
        "instructions": PORTFOLIO_PROMPT,
        "require_verified_signals": require_verified_signals,
        "use_regime_gate": use_regime_gate,
        "verified_signal_families": verified_families,
        "regime_verified_signal_families": regime_families,
        "signal_gate_calibration": calibrations,
        "regime_signal_gate_calibration": regime_calibrations,
    }
    manifest = {**body, "protocol_hash": _canonical_sha256(body)}
    _atomic_text(manifest_path, json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    (experiment_dir / "decisions").mkdir(parents=True, exist_ok=True)
    return manifest


def _replay_settled_portfolios(
    manifest: dict[str, Any],
    decisions: list[dict[str, Any]],
    data: MonthlyData,
) -> tuple[dict[str, Portfolio], list[dict[str, Any]], list[dict[str, Any]]]:
    """Replay sealed decisions whose execution dates have arrived, enforcing pre-open KST timestamps."""
    init_cash = Decimal(str(manifest["initial_cash_krw"]))
    cap = Decimal(str(manifest["position_cap_pct"])) / Decimal("100")
    fee = Decimal(str(manifest["fee_per_side_pct"])) / Decimal("100")
    universe_ids = {row["entity_id"] for row in manifest["universe"]}
    portfolios = {arm: Portfolio(cash=init_cash) for arm in GPT_ARMS}
    calendar = sorted(data.index)

    settled_steps: list[dict[str, Any]] = []
    daily: list[dict[str, Any]] = []
    cal_idx = 0
    if decisions:
        first_due = date.fromisoformat(decisions[0]["decision_date"])
        while cal_idx < len(calendar) and calendar[cal_idx] < first_due:
            cal_idx += 1

    def _nav(day: date) -> dict[str, float]:
        marks = data.prices_on(day)
        return {arm: float(p.equity(marks)) for arm, p in portfolios.items()}

    for i, rec in enumerate(decisions):
        due = date.fromisoformat(rec["decision_date"])
        session = next((d for d in calendar if d >= due), None)
        if session is None:
            break
        rec_kst_raw = rec.get("recorded_at_kst")
        if not rec_kst_raw:
            raise ValueError(f"결정 기록에 KST 시각(recorded_at_kst)이 누락되었습니다: {rec['decision_date']}")
        rec_kst = _now_kst(datetime.fromisoformat(rec_kst_raw))
        session_open_kst = datetime.combine(session, KRX_OPEN_KST, tzinfo=KST)
        if rec_kst >= session_open_kst:
            raise ValueError(
                f"결정 봉인 시각({rec_kst.isoformat()})이 체결일 장 개시({session_open_kst.isoformat()}) 이후입니다."
            )

        while cal_idx < len(calendar) and calendar[cal_idx] < session:
            day = calendar[cal_idx]
            day_marks = data.prices_on(day)
            for p in portfolios.values():
                p.update_peaks(day_marks)
            daily.append({"trade_date": day.isoformat(), "asset_krw": _nav(day)})
            cal_idx += 1

        marks = data.prices_on(session)
        pre_trade = _nav(session)
        agents_out: dict[str, Any] = {}
        for arm in GPT_ARMS:
            agent = rec["agents"][arm]
            clean = [ActionPlan.model_validate({"actions": [a]}).actions[0]
                     for a in agent["evidence_validated_actions"]]
            fills, flags = rebalance(
                portfolios[arm], clean, marks, session, universe_ids, fee,
                initial=(i == 0), cap=cap,
            )
            portfolios[arm].update_peaks(marks)
            agents_out[arm] = {
                **agent,
                "fills": fills,
                "adjustments": agent.get("evidence_flags", []) + flags,
                "portfolio_after_trade": portfolios[arm].snapshot(marks, as_of=session),
            }
        post_trade = _nav(session)
        daily.append({"trade_date": session.isoformat(), "asset_krw": post_trade})
        cal_idx += 1
        settled_steps.append({
            "decision_date": rec["decision_date"],
            "as_of": rec["as_of"],
            "execution_date": session.isoformat(),
            "recorded_at_kst": rec["recorded_at_kst"],
            "recorded_at_utc": rec["recorded_at_utc"],
            "market_regime": rec.get("market_regime"),
            "pre_trade_asset_krw": pre_trade,
            "asset_krw": post_trade,
            "agents": agents_out,
        })

    final_due = date.fromisoformat(manifest["decision_dates"][-1])
    final_session = next((d for d in calendar if d >= final_due), None)
    cap_day = final_session or (calendar[-1] if calendar else None)
    if settled_steps and cap_day is not None:
        while cal_idx < len(calendar) and calendar[cal_idx] <= cap_day:
            day = calendar[cal_idx]
            day_marks = data.prices_on(day)
            for p in portfolios.values():
                p.update_peaks(day_marks)
            daily.append({"trade_date": day.isoformat(), "asset_krw": _nav(day)})
            cal_idx += 1

    return portfolios, settled_steps, daily


def record_forward_decision(
    experiment_dir: Path,
    data: MonthlyData,
    *,
    planner: Callable[[dict], tuple[ActionPlan, dict]] | None = None,
    settings: Settings | None = None,
    mock: bool | None = None,
    now_kst: datetime | None = None,
    today: date | None = None,
) -> dict[str, Any]:
    """Record the next scheduled decision strictly inside (as_of 15:30 KST, decision_date cutoff KST] with zero post-as_of prices."""
    manifest = _verify_manifest(experiment_dir)
    exp_mode: Literal["live", "mock"] = manifest["mode"]
    if mock is not None and (("mock" if mock else "live") != exp_mode):
        raise ValueError(
            f"실험은 '{exp_mode}' 모드로 고정되어 있습니다. 다른 모드({'mock' if mock else 'live'})로 기록할 수 없습니다."
        )

    cutoff_t = _parse_hhmm(manifest.get("decision_cutoff_kst", DEFAULT_CUTOFF_KST))
    clock_dt = _now_kst(now_kst) if now_kst is not None else (
        datetime.combine(today, time(8, 0), tzinfo=KST) if today is not None else _now_kst()
    )

    existing = _load_verified_decisions(experiment_dir, manifest)
    decision_dates = [date.fromisoformat(d) for d in manifest["decision_dates"]]
    if len(existing) >= len(decision_dates) - 1:
        raise ValueError("모든 예정 결정 회차가 이미 기록되었습니다.")

    next_idx = len(existing)
    due = decision_dates[next_idx]
    following = decision_dates[next_idx + 1]
    as_of = due - timedelta(days=1)

    window_start = datetime.combine(as_of, KRX_CLOSE_KST, tzinfo=KST)
    window_end = datetime.combine(due, cutoff_t, tzinfo=KST)
    if clock_dt > window_end:
        raise ValueError(
            f"결정 마감 시각({window_end.isoformat()})이 경과했습니다(현재 {clock_dt.isoformat()}). "
            "전진 검증은 장 개시 이후 또는 사후 소급 기록을 허용하지 않습니다."
        )
    if clock_dt < window_start:
        raise ValueError(
            f"기준일 장 마감({window_start.isoformat()}) 이전({clock_dt.isoformat()})에는 결정을 기록할 수 없습니다."
        )
    if _has_prices_on_or_after(data, due):
        raise ValueError(
            f"결정일({due}) 이후 가격 데이터가 이미 적재되어 있습니다. 체결 가격이 존재하는 사후 환경에서는 전진 결정을 기록할 수 없습니다."
        )

    portfolios, settled, _ = _replay_settled_portfolios(manifest, existing, data)
    if len(settled) != len(existing):
        raise ValueError("이전 결정 회차의 체결 가격 데이터가 아직 적재되지 않아 다음 회차를 기록할 수 없습니다.")

    fee = Decimal(str(manifest["fee_per_side_pct"])) / Decimal("100")
    cap = Decimal(str(manifest["position_cap_pct"])) / Decimal("100")
    universe = {row["entity_id"]: row["name"] for row in manifest["universe"]}
    regime = market_regime(data.index, as_of)
    originals = {r["rcept_no"]: r for r in data.supply_orders if r.get("change") == "NEW"}

    payloads = {
        arm: portfolio_task(universe, portfolios[arm], as_of, following, next_idx == 0, fee, cap)
        for arm in GPT_ARMS
    }
    graph = build_decision_input(data, as_of)["ontology"]
    linked = graph["linked_events"]
    if manifest.get("require_verified_signals"):
        linked = filter_verified_linked_events(
            linked,
            manifest.get("verified_signal_families") or [],
            as_of=as_of,
            originals=originals,
            regime=regime,
            regime_allowed=manifest.get("regime_verified_signal_families") if manifest.get("use_regime_gate") else None,
        )
    payloads["ontology"]["ontology"] = {
        **{k: graph[k] for k in RELATIONS},
        "linked_events": linked,
    }

    if planner is None:
        if exp_mode == "mock":
            run_planner: Callable[[dict], tuple[ActionPlan, dict]] = mock_plan
        else:
            if settings is None:
                raise ValueError("실호출에는 settings가 필요합니다.")
            client = web_client(settings)
            model = manifest["model"]

            def run_planner(payload: dict) -> tuple[ActionPlan, dict]:
                try:
                    return ask_web(client, model, manifest["instructions"], payload, ActionPlan)
                except IncompleteResponse as exc:
                    plan, call = ask_web(client, model, manifest["instructions"], payload, ActionPlan)
                    call["incomplete_attempt"] = str(exc)
                    return plan, call
    else:
        run_planner = planner

    with ThreadPoolExecutor(max_workers=2) as pool:
        responses = list(pool.map(run_planner, [payloads[arm] for arm in GPT_ARMS]))

    seen_ids = {
        rec["agents"][arm]["call"].get("response_id")
        for rec in existing
        for arm in GPT_ARMS
        if isinstance(rec["agents"][arm].get("call"), dict) and rec["agents"][arm]["call"].get("response_id")
    }
    agents_record: dict[str, Any] = {}
    for arm, (plan, call_meta) in zip(GPT_ARMS, responses, strict=True):
        if exp_mode == "live":
            rid = call_meta.get("response_id")
            if (
                call_meta.get("model") != manifest["model"]
                or not rid
                or rid in seen_ids
                or not call_meta.get("urls")
                or not 1 <= len(call_meta.get("searches") or ()) <= SEARCH_LIMIT
            ):
                raise ValueError("실전 전진 검증은 고정 모델의 독립된 웹 검색 기록이 필요합니다.")
            seen_ids.add(rid)
        urls = tuple(call_meta.get("urls", ()))
        post_urls = sorted(u for u in urls if is_post_as_of_url(u, as_of))
        clean, evidence_flags = _audit_evidence(plan, payloads[arm], urls, as_of=as_of)
        agents_record[arm] = {
            "input": payloads[arm],
            "call": call_meta,
            "post_as_of_urls": post_urls,
            "actions": [a.model_dump(mode="json") for a in plan.actions],
            "evidence_validated_actions": [a.model_dump(mode="json") for a in clean],
            "evidence_flags": evidence_flags,
        }

    prev_hash = existing[-1]["record_hash"] if existing else manifest["protocol_hash"]
    body = {
        "round_index": next_idx,
        "decision_date": due.isoformat(),
        "as_of": as_of.isoformat(),
        "next_decision_date": following.isoformat(),
        "market_regime": regime,
        "recorded_on": clock_dt.date().isoformat(),
        "recorded_at_kst": clock_dt.isoformat(),
        "recorded_at_utc": clock_dt.astimezone(timezone.utc).isoformat(),
        "mode": exp_mode,
        "prev_hash": prev_hash,
        "agents": agents_record,
    }
    record = {**body, "record_hash": _canonical_sha256(body)}
    out_path = experiment_dir / "decisions" / f"{due.isoformat()}.json"
    _atomic_text(out_path, json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    return record


def settle_forward_experiment(experiment_dir: Path, data: MonthlyData) -> dict[str, Any]:
    """Verify hash chain and pre-open KST timestamps, then settle recorded forward decisions."""
    manifest = _verify_manifest(experiment_dir)
    decisions = _load_verified_decisions(experiment_dir, manifest)
    _, settled_steps, daily = _replay_settled_portfolios(manifest, decisions, data)

    init_cash = float(manifest["initial_cash_krw"])
    final_due = date.fromisoformat(manifest["decision_dates"][-1])
    latest_mark_date = daily[-1]["trade_date"] if daily else None
    complete = (
        len(decisions) == len(manifest["decision_dates"]) - 1
        and len(settled_steps) == len(decisions)
        and latest_mark_date is not None
        and date.fromisoformat(latest_mark_date) >= final_due
    )

    for i, step in enumerate(settled_steps):
        if i + 1 < len(settled_steps):
            nxt = settled_steps[i + 1]
            step["period_end_date"] = nxt["execution_date"]
            step["period_return_pct"] = {
                arm: (nxt["pre_trade_asset_krw"][arm] / step["pre_trade_asset_krw"][arm] - 1) * 100
                for arm in GPT_ARMS
            }
        elif daily:
            step["period_end_date"] = daily[-1]["trade_date"]
            step["period_return_pct"] = {
                arm: (daily[-1]["asset_krw"][arm] / step["pre_trade_asset_krw"][arm] - 1) * 100
                for arm in GPT_ARMS
            }

    comparison: dict[str, Any] = {}
    for arm in GPT_ARMS:
        final_krw = daily[-1]["asset_krw"][arm] if daily else init_cash
        fees = sum(
            fill["fee_krw"] for step in settled_steps for fill in step["agents"][arm]["fills"]
        )
        mdd = max_drawdown([d["asset_krw"][arm] for d in daily], initial_cash=init_cash) if daily else 0.0
        comparison[arm] = {
            "initial_krw": init_cash,
            "final_krw": final_krw,
            "return_pct": (final_krw / init_cash - 1) * 100,
            "mdd_pct": mdd,
            "fees_krw": fees,
        }

    exp_mode = manifest["mode"]
    summary: dict[str, Any] = {
        "protocol": manifest["protocol"],
        "mode": exp_mode,
        "protocol_hash": manifest["protocol_hash"],
        "frozen_on": manifest["frozen_on"],
        "frozen_at_kst": manifest.get("frozen_at_kst"),
        "decision_cutoff_kst": manifest.get("decision_cutoff_kst"),
        "universe_as_of": manifest["universe_as_of"],
        "model": manifest["model"],
        "scheduled_decisions": len(manifest["decision_dates"]) - 1,
        "recorded_decisions": len(decisions),
        "settled_decisions": len(settled_steps),
        "latest_valuation_date": latest_mark_date,
        "complete": complete,
        "verified_signal_families": manifest.get("verified_signal_families"),
        "regime_verified_signal_families": manifest.get("regime_verified_signal_families"),
        "comparison": comparison,
        "timeline": settled_steps,
        "daily_nav": daily,
    }
    _atomic_text(
        experiment_dir / "summary.json",
        json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )

    mode_banner = (
        "**[모의 점검(MOCK) — 체결 로직 검증용이며 실제 GPT 성과가 아닙니다]**"
        if exp_mode == "mock"
        else "**[실제 전진 검증(LIVE)]**"
    )
    title = (
        "# 전진 검증(Forward Validation) 모의 점검 리포트 [MOCK]"
        if exp_mode == "mock"
        else "# 전진 검증(Forward Validation) 누적 정산 리포트 [LIVE]"
    )
    lines = [
        title,
        "",
        mode_banner,
        "",
        f"- 실행 모드: **{exp_mode}** · 프로토콜 고정일: **{manifest['frozen_on']}** · 종목 확정일: **{manifest['universe_as_of']}** · 모델: **{manifest['model']}** · 결정 마감: **{manifest.get('decision_cutoff_kst', DEFAULT_CUTOFF_KST)} KST**",
        f"- 해시 서명: `{manifest['protocol_hash'][:16]}...` (결정 체인 및 장 개시 전 봉인 시각 검증 통과)",
        f"- 진행 현황: 기록 **{len(decisions)}/{len(manifest['decision_dates'])-1}회** · 체결 정산 **{len(settled_steps)}회** · 최신 평가일 **{latest_mark_date or '대기 중'}** · 완료 여부 **{'완료' if complete else '진행 중'}**",
        "",
        "| 전략 | 평가 자산 (원) | 누적 수익률 | 최대낙폭 | 누적 수수료 (원) |",
        "|---|---:|---:|---:|---:|",
    ]
    for arm in GPT_ARMS:
        row = comparison[arm]
        lines.append(
            f"| {ARMS[arm]} | {row['final_krw']:,.0f} | {row['return_pct']:+.2f}% | {row['mdd_pct']:.2f}% | {row['fees_krw']:,.0f} |"
        )
    lines.append("")
    _atomic_text(experiment_dir / "report.md", "\n".join(lines))
    return summary
