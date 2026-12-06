from __future__ import annotations

import io
import zipfile
from datetime import date, datetime, timedelta, timezone
from pathlib import Path

import pandas as pd
import pytest

from ontology.validator import (
    DisclosureEventNode,
    EntityNode,
    EquityHoldingNode,
    ExecutiveTenureEdge,
    PersonNode,
    generate_cypher_constraints,
)
from src.agent.factcheck import FactCheckContext, SignalDraft, verify_signal_draft
from src.agent.workflow import AgentState, OntologySignalAgent
from src.strategy.event_backtest import evaluate_go_nogo, run_event_backtest
from src.graph.neo4j_sync import InMemoryGraphStore
from src.ingestion.opendart import classify_report_nm, parse_corp_code_zip, save_bronze_parquet
from src.lake.entity_linking import EntityLinker, make_person_key
from src.lake.silver_to_gold import apply_pit_revisions, build_gold_prices
from src.agent.hitl import HitlQueue
from src.agent.paper_trader import PaperTrader


def test_er_4stage_and_unlisted_multihop_preservation() -> None:
    corp_master = [
        {"corp_code": "00100001", "corp_name": "가나홀딩스", "stock_code": "100001"},
        {"corp_code": "00200002", "corp_name": "두산에너빌리티", "stock_code": "034020"},
        {"corp_code": "00300003", "corp_name": "다라전자", "stock_code": "200002"},
    ]
    linker = EntityLinker(corp_master)

    assert linker.link("가나홀딩스").match_stage == "EXACT"
    assert linker.link("(주)가나홀딩스").match_stage == "NORMALIZED"
    assert linker.link("두산중공업").match_stage == "CROSS_ALIAS"

    # 비상장 SPC/투자조합은 미매칭으로 버리지 않고 UnlistedEntity 노드로 보존
    spc = linker.link("가나투자조합1호")
    assert spc.entity_type == "UnlistedEntity"
    assert spc.matched_id.startswith("UL_")
    assert spc.match_stage == "UNLISTED_FALLBACK"

    graph = InMemoryGraphStore()
    graph.sync_all(
        entities=[
            EntityNode(entity_id="00100001", entity_type="Company", entity_name="가나홀딩스", stock_code="100001"),
            EntityNode(entity_id=spc.matched_id, entity_type="UnlistedEntity", entity_name=spc.entity_name),
            EntityNode(entity_id="00300003", entity_type="Company", entity_name="다라전자", stock_code="200002"),
        ],
        persons=[],
        holdings=[
            EquityHoldingNode(
                holding_id="H1",
                holder_entity_id="00100001",
                target_entity_id=spc.matched_id,
                stake_pct=55.0,
                relation_type="SUBSIDIARY",
                rcept_no="20250331000001",
                match_stage="UNLISTED_FALLBACK",
                valid_from=date(2025, 3, 31),
            ),
            EquityHoldingNode(
                holding_id="H2",
                holder_entity_id=spc.matched_id,
                target_entity_id="00300003",
                stake_pct=30.0,
                relation_type="AFFILIATE",
                rcept_no="20250331000002",
                match_stage="EXACT",
                valid_from=date(2025, 3, 31),
            ),
        ],
        exec_tenures=[],
        events=[],
    )

    exposures = graph.query_multihop_exposure("00300003", as_of_date=date(2025, 5, 1), max_hops=3)
    assert len(exposures) == 1
    assert exposures[0].target_entity_id == "00100001"
    assert exposures[0].hops == 2
    assert exposures[0].via_unlisted is True


def test_person_hmac_determinism_and_no_raw_pii() -> None:
    salt = "unit-test-secret-salt"
    k1, m1 = make_person_key("김철수", "1968년 05월", salt)
    k2, m2 = make_person_key("김 철수", "1968-05", salt)
    k3, _ = make_person_key("김철수", "1974년 11월", salt)

    assert k1 == k2  # 증분 수집 멱등성
    assert k1 != k3  # 동명이인 구분
    assert m1 == "김*수" and m2 == "김*수"

    pnode = PersonNode(person_key=k1, masked_name=m1)
    assert "1968" not in str(pnode.model_dump())


def test_point_in_time_blocks_future_stake_leakage_and_small_stakes() -> None:
    holdings = apply_pit_revisions(
        [
            EquityHoldingNode(
                holding_id="H_SMALL",
                holder_entity_id="00100001",
                target_entity_id="00300003",
                stake_pct=3.5,  # 5% 미만 단순 출자 제외 대상
                relation_type="SIMPLE",
                rcept_no="20250110000001",
                match_stage="EXACT",
                valid_from=date(2025, 1, 10),
            ),
            EquityHoldingNode(
                holding_id="H_FUTURE",
                holder_entity_id="00100001",
                target_entity_id="00300003",
                stake_pct=25.0,
                relation_type="AFFILIATE",
                rcept_no="20250601000001",
                match_stage="EXACT",
                valid_from=date(2025, 6, 1),
            ),
        ],
        min_stake_pct=5.0,
    )
    assert len(holdings) == 1 and holdings[0].holding_id == "H_FUTURE"

    graph = InMemoryGraphStore()
    graph.sync_all(
        entities=[
            EntityNode(entity_id="00100001", entity_type="Company", entity_name="모회사"),
            EntityNode(entity_id="00300003", entity_type="Company", entity_name="자회사"),
        ],
        persons=[],
        holdings=holdings,
        exec_tenures=[],
        events=[],
    )
    # 2025-05-15 시점에는 2025-06-01 취득 지분이 절대 보이지 않아야 함
    assert graph.query_multihop_exposure("00300003", as_of_date=date(2025, 5, 15)) == []
    # 2025-06-02 시점에는 정상 노출
    assert len(graph.query_multihop_exposure("00300003", as_of_date=date(2025, 6, 2))) == 1


def test_adjusted_price_and_trading_halt_deferral_in_backtest() -> None:
    # 2:1 액면분할(기준가 5000) 보정 + T+1 거래정지(volume=0) + T+2 점하한가 잠김 → T+3 체결 유예 검증
    start = date(2025, 5, 1)
    raw_rows = []
    # day 0..30 생성
    for i in range(30):
        dt = start + timedelta(days=i)
        row = {"entity_id": "00100001", "trade_date": dt, "raw_close": 10000.0, "volume": 50000}
        if i == 1:
            # 2:1 액면분할 발생: 전일 10000원 -> 기준가 5000원, 종가 5000원 (수익률 0%여야 함)
            row.update({"bas_prc": 5000.0, "raw_close": 5000.0})
        elif i >= 2:
            row["raw_close"] = 5000.0
        # 공시일 T = day 4 (2025-05-05)
        if i == 5:  # T+1 거래정지
            row.update({"raw_close": 5000.0, "volume": 0})
        elif i == 6:  # T+2 점하한가 (-30%, high==low==close)
            row.update({"raw_close": 3500.0, "high": 3500.0, "low": 3500.0, "volume": 1000})
        elif i == 7:  # T+3 최초 체결 가능일
            row.update({"raw_close": 3000.0, "high": 3200.0, "low": 2900.0, "volume": 200000})
        elif i >= 8:
            row["raw_close"] = 2400.0  # 이후 추가 -20% 하락
        raw_rows.append(row)

    gold_px = build_gold_prices(raw_rows)
    # 액면분할일(i=1) 수정 수익률은 0%여야 함 (비수정 -50% 왜곡 제거)
    assert gold_px.loc[1, "daily_ret_pct"] == pytest.approx(0.0, abs=1e-3)
    assert bool(gold_px.loc[5, "is_tradable"]) is False
    assert bool(gold_px.loc[6, "is_tradable"]) is False
    assert bool(gold_px.loc[7, "is_tradable"]) is True

    bench_df = pd.DataFrame(
        [{"trade_date": start + timedelta(days=i), "close_val": 2500.0} for i in range(30)]
    )
    graph = InMemoryGraphStore()
    graph.sync_all(
        entities=[
            EntityNode(entity_id="00100001", entity_type="Company", entity_name="모회사"),
            EntityNode(entity_id="00200002", entity_type="Company", entity_name="자회사"),
        ],
        persons=[],
        holdings=[
            EquityHoldingNode(
                holding_id="H1",
                holder_entity_id="00100001",
                target_entity_id="00200002",
                stake_pct=40.0,
                relation_type="SUBSIDIARY",
                rcept_no="20250331000001",
                match_stage="EXACT",
                valid_from=date(2025, 3, 31),
            )
        ],
        exec_tenures=[],
        events=[],
    )
    ev = DisclosureEventNode(
        rcept_no="20250505000001",
        entity_id="00200002",
        event_code="REHAB_FILING",
        disclosed_date=start + timedelta(days=4),
        report_nm="회생절차 개시신청",
    )
    bt_rows = run_event_backtest(
        [ev], graph, gold_px, bench_df, event_direction_map={"REHAB_FILING": "SELL_AVOID"}
    )
    assert len(bt_rows) == 1
    assert bt_rows[0].entry_trade_date == start + timedelta(days=7)
    assert bt_rows[0].deferral_days == 2
    # 3000 -> 2400 (-20%) 하락을 피했으므로 비용 0.50% 차감 후 +19.50%p 방어
    assert bt_rows[0].avoided_loss_20d_pctp == pytest.approx(19.5, abs=1e-2)

    # 표본 1건(<15건)이므로 Go/No-Go 관문은 False여야 함
    gate = evaluate_go_nogo(bt_rows, min_samples=15)
    assert gate[0].go_live is False


def test_factcheck_gate_blocks_hallucination_leak_small_sample_and_hype() -> None:
    bad_draft = SignalDraft(
        signal_id="SIG-BAD",
        signal_date=date(2025, 5, 10),
        target_entity_id="00100001",
        source_rcept_no="20250510000001",
        rule_id="R_TEST",
        horizon="SHORT",
        direction="BUY_CANDIDATE",
        relation_path="A -> B",
        match_stage="EXACT",
        evidence_rcept_nos=("99999999999999",),  # 미존재 공시번호
        cited_stake_pct=50.0,  # 실데이터 30%와 불일치
        sample_count=8,  # 15건 미만
        hist_mean_car_pct=12.5,
        draft_summary="이 종목은 무조건 폭등 보장 매수 추천입니다.",
    )
    ctx = FactCheckContext(
        valid_rcept_nos={"20250510000001"},
        expected_stake_pct=30.0,
        latest_valid_from=date(2025, 6, 1),  # 시점 누수
        disclosed_date=date(2025, 5, 10),
    )
    ok, errs = verify_signal_draft(bad_draft, ctx)
    assert ok is False
    assert len(errs) == 5


def test_telegram_polling_and_24h_timeout_and_e2e_agent_paper_trader(tmp_path: Path) -> None:
    # 1) Bronze Parquet 멱등성 + corpCode.xml + 보고서명 분류 검증
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr(
            "CORPCODE.xml",
            "<result><list><corp_code>00100001</corp_code><corp_name>가나홀딩스</corp_name><stock_code>100001</stock_code></list></result>",
        )
    parsed = parse_corp_code_zip(buf.getvalue())
    assert parsed[0]["corp_code"] == "00100001"
    assert classify_report_nm("[기재정정]회생절차 개시신청") == ("REHAB_FILING", True)

    pq_path = tmp_path / "bronze.parquet"
    save_bronze_parquet([{"rcept_no": "20250512000001", "v": 1}], pq_path, ["rcept_no"])
    save_bronze_parquet([{"rcept_no": "20250512000001", "v": 2}], pq_path, ["rcept_no"])
    df_pq = pd.read_parquet(pq_path)
    assert len(df_pq) == 1 and int(df_pq.loc[0, "v"]) == 2
    assert len(generate_cypher_constraints()) >= 5

    # 2) Telegram getUpdates 폴링 & 24시간 타임아웃(OBSERVE)
    hitl = HitlQueue(mode="cli", timeout_hours=24)
    t0 = datetime(2025, 5, 12, 9, 0, tzinfo=timezone.utc)
    hitl.enqueue("SIG-1", "test1", created_at=t0)
    hitl.enqueue("SIG-2", "test2", created_at=t0)
    harvested = hitl.poll_telegram_updates(
        updates_override=[{"update_id": 101, "callback_query": {"data": "APPROVE:SIG-1"}}]
    )
    assert len(harvested) == 1 and harvested[0].decision == "APPROVE"
    expired = hitl.expire_stale_signals(now_utc=t0 + timedelta(hours=25))
    assert len(expired) == 1 and expired[0].signal_id == "SIG-2" and expired[0].decision == "OBSERVE"

    # 3) 6노드 에이전트(팩트체크 실패 시 2회 재시도 후 안전 중단 + 정상 경로 우선순위 하향 + PaperTrader -7% 손절)
    graph = InMemoryGraphStore()
    pkey, mname = make_person_key("이영희", "197203", "salt123")
    ev = DisclosureEventNode(
        rcept_no="20250512000777",
        entity_id="00200002",
        event_code="MAJOR_CONTRACT",
        disclosed_date=date(2025, 5, 12),
        report_nm="단일판매ㆍ공급계약체결",
    )
    graph.sync_all(
        entities=[
            EntityNode(entity_id="00100001", entity_type="Company", entity_name="모회사"),
            EntityNode(entity_id="00200002", entity_type="Company", entity_name="자회사"),
        ],
        persons=[PersonNode(person_key=pkey, masked_name=mname)],
        holdings=[],
        exec_tenures=[
            ExecutiveTenureEdge(
                person_key=pkey, entity_id="00100001", rcept_no="20250331000010", valid_from=date(2025, 3, 31)
            ),
            ExecutiveTenureEdge(
                person_key=pkey, entity_id="00200002", rcept_no="20250331000011", valid_from=date(2025, 3, 31)
            ),
        ],
        events=[ev],
    )

    # 팩트체크 지속 실패 → 2회 재시도 후 안전 중단 확인
    bad_agent = OntologySignalAgent(
        graph=graph,
        hitl_queue=HitlQueue(mode="cli"),
        semantic_stats={"MAJOR_CONTRACT": (20, 4.5)},
        draft_hook=lambda d, _: SignalDraft(**{**d.__dict__, "draft_summary": "무조건 폭등 보장!"}),
    )
    halted_state = bad_agent.run(
        AgentState(
            event=ev,
            signal_date=date(2025, 5, 12),
            rule_id="R_SHORT_SUB_CONTRACT_LAG",
            horizon="SHORT",
            direction="BUY_CANDIDATE",
            category="POSITIVE",
        )
    )
    assert halted_state.halted_safely is True
    assert halted_state.factcheck_retries == 3

    # 정상 통과 + 비위험 규칙 3회 무시 시 우선순위 0.5 자동 하향 확인
    ok_hitl = HitlQueue(mode="cli")
    ok_agent = OntologySignalAgent(
        graph=graph,
        hitl_queue=ok_hitl,
        semantic_stats={"MAJOR_CONTRACT": (20, 4.5)},
        ignore_counts={("R_SHORT_SUB_CONTRACT_LAG", "00100001"): 3},
    )
    ok_state = ok_agent.run(
        AgentState(
            event=ev,
            signal_date=date(2025, 5, 12),
            rule_id="R_SHORT_SUB_CONTRACT_LAG",
            horizon="SHORT",
            direction="BUY_CANDIDATE",
            category="POSITIVE",
        )
    )
    assert not ok_state.halted_safely and len(ok_state.verified_drafts) == 1
    sig = ok_state.verified_drafts[0]
    assert ok_state.priority_scores[sig.signal_id] == 0.5

    # PaperTrader -7% 자동 손절 검증
    trader = PaperTrader()
    trader.register_approved_signal(sig.signal_id, "00100001", "BUY_CANDIDATE", "SHORT", date(2025, 5, 12))
    trader.step_day(date(2025, 5, 13), {"00100001": (10000.0, True)})
    snap = trader.step_day(date(2025, 5, 14), {"00100001": (9200.0, True)})
    assert trader.positions[0].status == "CLOSED"
    assert trader.positions[0].exit_reason == "STOP_LOSS_7PCT"
    assert trader.positions[0].net_pnl_pct == pytest.approx(-8.5, abs=1e-2)
    assert snap.mdd_pct < 0
