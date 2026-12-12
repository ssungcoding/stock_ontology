from __future__ import annotations

from datetime import date
from pathlib import Path

import pytest

from ontology.validator import EntityNode, EquityHoldingNode, ExecutiveTenureEdge, PersonNode
from src.agent.factcheck import FactCheckContext, SignalDraft, verify_signal_draft
from src.strategy.event_backtest import EventBacktestRow, evaluate_go_nogo
from src.core.config import load_settings
from src.core.repository import LocalFileRepository
from src.core.fixtures import generate_realistic_5y_raw_dataset
from src.graph.neo4j_sync import InMemoryGraphStore
from src.lake.entity_linking import make_person_key
from src.lake.parsers.disclosures import parse_disclosure_list
from src.lake.silver_to_gold import apply_pit_executive_revisions, apply_pit_revisions
from src.pipelines.backfill import run_backfill
from src.pipelines.daily_batch import run_daily_batch
from src.agent.paper_trader import PaperTrader


def test_codex_1a_stake_drop_below_5pct_closes_prior_holding() -> None:
    # 지분율이 10% -> 3%로 하락 시, 3%를 버리기 전에 기존 10%의 valid_to를 닫아야 함
    h_10 = EquityHoldingNode(
        holding_id="H1",
        holder_entity_id="A",
        target_entity_id="B",
        stake_pct=10.0,
        relation_type="AFFILIATE",
        rcept_no="20230331000001",
        match_stage="EXACT",
        valid_from=date(2023, 3, 31),
    )
    h_3 = EquityHoldingNode(
        holding_id="H2",
        holder_entity_id="A",
        target_entity_id="B",
        stake_pct=3.0,
        relation_type="AFFILIATE",
        rcept_no="20240331000001",
        match_stage="EXACT",
        valid_from=date(2024, 3, 31),
    )
    resolved = apply_pit_revisions([h_10, h_3], min_stake_pct=5.0)
    assert len(resolved) == 1
    assert resolved[0].holding_id == "H1"
    assert resolved[0].valid_to == date(2024, 3, 30)

    graph = InMemoryGraphStore()
    graph.sync_all(
        entities=[
            EntityNode(entity_id="A", entity_type="Company", entity_name="A사"),
            EntityNode(entity_id="B", entity_type="Company", entity_name="B사"),
        ],
        persons=[],
        holdings=resolved,
        exec_tenures=[],
        events=[],
    )
    assert len(graph.query_multihop_exposure("B", as_of_date=date(2023, 6, 1))) == 1
    assert graph.query_multihop_exposure("B", as_of_date=date(2024, 5, 1)) == []


def test_codex_1b_retired_executive_tenure_closes_valid_to() -> None:
    p_ret, m_ret = make_person_key("김퇴임", "196501", "salt")
    p_stay, m_stay = make_person_key("이현직", "197205", "salt")
    raw = [
        # 2022, 2023에는 김퇴임·이현직 모두 재임
        ExecutiveTenureEdge(person_key=p_ret, entity_id="A", rcept_no="20220331000001", valid_from=date(2022, 3, 31)),
        ExecutiveTenureEdge(person_key=p_stay, entity_id="A", rcept_no="20220331000002", valid_from=date(2022, 3, 31)),
        ExecutiveTenureEdge(person_key=p_ret, entity_id="A", rcept_no="20230331000001", valid_from=date(2023, 3, 31)),
        ExecutiveTenureEdge(person_key=p_stay, entity_id="A", rcept_no="20230331000002", valid_from=date(2023, 3, 31)),
        # 2024 보고서에는 이현직만 남고 김퇴임은 빠짐 -> 김퇴임 종료일 = 2024-03-30
        ExecutiveTenureEdge(person_key=p_stay, entity_id="A", rcept_no="20240331000002", valid_from=date(2024, 3, 31)),
    ]
    resolved = apply_pit_executive_revisions(raw)
    by_p = {t.person_key: t for t in resolved}
    assert by_p[p_ret].valid_from == date(2022, 3, 31)
    assert by_p[p_ret].valid_to == date(2024, 3, 30)
    assert by_p[p_stay].valid_from == date(2022, 3, 31)
    assert by_p[p_stay].valid_to is None


def test_codex_2_go_nogo_valid_sample_count_and_zero_active_rules_blocks_alerts(tmp_path: Path) -> None:
    # 15개 행 중 수익률이 실제 계산된 표본은 1건뿐 -> 반드시 NO-GO여야 함
    rows = [
        EventBacktestRow(
            rcept_no=f"202501010000{i:02d}",
            source_entity_id="S",
            target_entity_id="T",
            event_code="MAJOR_CONTRACT",
            direction="BUY_CANDIDATE",
            relation_hop=1,
            entry_trade_date=date(2025, 1, 2),
            deferral_days=0,
            car_5d_pct=None,
            car_20d_pct=5.0 if i == 0 else None,
            car_60d_pct=None,
            car_120d_pct=None,
            avoided_loss_20d_pctp=None,
            net_ret_after_cost_pct=8.0 if i == 0 else None,
        )
        for i in range(15)
    ]
    res = evaluate_go_nogo(rows, min_samples=15)
    assert res[0].sample_count == 1
    assert res[0].go_live is False

    # 모든 규칙이 NO-GO일 때 run_daily_batch는 경보 0건이어야 함
    settings = load_settings(persist_salt=False)
    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"
    run_backfill(settings, mode="fixture", data_dir=data_dir, reports_dir=reports_dir)

    repo = LocalFileRepository(data_dir / "state")
    rules = repo._read_json("go_nogo_rules.json", [])
    for r in rules:
        r["go_live"] = False
    repo._write_json("go_nogo_rules.json", rules)

    raw = generate_realistic_5y_raw_dataset()
    day_res = run_daily_batch(
        settings, target_date=raw.forward_dates[0], mode="fixture", data_dir=data_dir, reports_dir=reports_dir
    )
    assert day_res["new_alerts"] == 0


def test_codex_3_correction_dedup_event_level_weighting_and_is_oos_split() -> None:
    # 정정공시 제외 및 30일 내 중복 원공시 제거 확인
    raw_list = [
        {"rcept_no": "20240105000001", "rcept_dt": "20240105", "corp_code": "001", "report_nm": "단일판매ㆍ공급계약체결"},
        {"rcept_no": "20240110000002", "rcept_dt": "20240110", "corp_code": "001", "report_nm": "[기재정정]단일판매ㆍ공급계약체결"},
        {"rcept_no": "20240120000003", "rcept_dt": "20240120", "corp_code": "001", "report_nm": "단일판매ㆍ공급계약체결"},
        {"rcept_no": "20240301000004", "rcept_dt": "20240301", "corp_code": "001", "report_nm": "단일판매ㆍ공급계약체결"},
    ]
    evs = parse_disclosure_list(raw_list)
    assert [e.rcept_no for e in evs] == ["20240105000001", "20240301000004"]

    # 1개 공시가 20개 계열사에 노출되어도 독립 사건 수는 1건(1표)으로 집계 + IS/OOS 분리 확인
    bt_rows = [
        EventBacktestRow(
            rcept_no="20230501000001", source_entity_id="S", target_entity_id=f"T{i}",
            event_code="MAJOR_CONTRACT", direction="BUY_CANDIDATE", relation_hop=1,
            entry_trade_date=date(2023, 5, 2), deferral_days=0,
            car_5d_pct=1.0, car_20d_pct=4.0, car_60d_pct=None, car_120d_pct=None,
            avoided_loss_20d_pctp=None, net_ret_after_cost_pct=5.0,
        )
        for i in range(20)
    ] + [
        EventBacktestRow(
            rcept_no=f"2025050{i}000001", source_entity_id="S", target_entity_id="T0",
            event_code="MAJOR_CONTRACT", direction="BUY_CANDIDATE", relation_hop=1,
            entry_trade_date=date(2025, 5, i + 1), deferral_days=0,
            car_5d_pct=1.0, car_20d_pct=2.0, car_60d_pct=None, car_120d_pct=None,
            avoided_loss_20d_pctp=None, net_ret_after_cost_pct=3.0,
        )
        for i in range(1, 7)
    ]
    summary = evaluate_go_nogo(bt_rows, min_samples=15, is_cutoff_date=date(2024, 6, 30))[0]
    assert summary.sample_count == 1  # 20쌍이 아니라 독립 사건 1건
    assert summary.exposure_pairs == 20
    assert summary.go_live is False
    assert summary.oos_event_count == 6
    assert summary.oos_mean_net_ret_pct == pytest.approx(3.0)


def test_codex_4_paper_trader_state_restore_and_same_day_idempotency() -> None:
    # 1일차 프로세스: 지수 +1%
    t1 = PaperTrader()
    s1 = t1.step_day(date(2025, 5, 2), {}, bench_daily_ret_pct=1.0)
    assert s1.benchmark_cum_pct == pytest.approx(1.0)

    # 2일차 새 프로세스에서 상태 복원 후 지수 +1% → 1.00%가 아니라 복리 2.01%여야 함
    t2 = PaperTrader()
    t2.restore_state(t1.positions, t1.snapshots)
    s2 = t2.step_day(date(2025, 5, 5), {}, bench_daily_ret_pct=1.0)
    assert s2.benchmark_cum_pct == pytest.approx(2.01, abs=1e-3)

    # 같은 날짜(2025-05-05) 재실행 시 스냅샷 중복 및 누적 왜곡 없음
    s2_dup = t2.step_day(date(2025, 5, 5), {}, bench_daily_ret_pct=1.0)
    assert len(t2.snapshots) == 2
    assert s2_dup.benchmark_cum_pct == s2.benchmark_cum_pct


def test_codex_5_factcheck_blocks_hallucinated_rcept_and_stake_in_summary_text() -> None:
    draft = SignalDraft(
        signal_id="SIG-TEXT-BUG",
        signal_date=date(2025, 5, 12),
        target_entity_id="001",
        source_rcept_no="20250512000001",
        rule_id="R_TEST",
        horizon="SHORT",
        direction="SELL_AVOID",
        relation_path="A -[지분(35.0%)]-> B",
        match_stage="EXACT",
        evidence_rcept_nos=("20250512000001",),
        cited_stake_pct=35.0,
        sample_count=20,
        hist_mean_car_pct=-5.0,
        # 구조화 필드는 맞지만 본문에 가짜 공시번호와 엉뚱한 지분율 99.9%를 적은 경우
        draft_summary="공시번호 20991231999999 기준 지분 99.9% 보유로 리스크가 큽니다.",
    )
    ctx = FactCheckContext(
        valid_rcept_nos={"20250512000001"},
        expected_stake_pct=35.0,
        latest_valid_from=date(2025, 3, 31),
        disclosed_date=date(2025, 5, 12),
        valid_stake_pcts={35.0},
    )
    ok, errs = verify_signal_draft(draft, ctx)
    assert ok is False
    assert any("20991231999999" in e for e in errs)
    assert any("99.9%" in e for e in errs)


def test_later_executive_role_and_registration_do_not_rewrite_the_past():
    previous = ExecutiveTenureEdge(
        person_key="e" * 64, entity_id="A", rcept_no="20250331000001",
        valid_from=date(2025, 3, 31), role_title="사외이사", is_registered=False,
    )
    current = previous.model_copy(update={
        "valid_from": date(2026, 3, 31), "rcept_no": "20260331000002",
        "role_title": "대표이사", "is_registered": True,
    })
    old, new = apply_pit_executive_revisions([current, previous])
    assert old == previous.model_copy(update={"valid_to": date(2026, 3, 30)})
    assert new == current
