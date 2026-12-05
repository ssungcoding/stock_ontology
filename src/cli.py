from __future__ import annotations

import argparse
from datetime import date, timedelta

from ontology.validator import DisclosureEventNode, EntityNode, EquityHoldingNode
from src.agent.workflow import AgentState, OntologySignalAgent
from src.config import load_settings
from src.graph.neo4j_sync import InMemoryGraphStore
from src.lake.entity_linking import EntityLinker, make_person_key
from src.lake.silver_to_gold import apply_pit_revisions, build_gold_prices
from src.orchestrator import (
    replay_recent_live_signals,
    run_backfill,
    run_daily_batch,
    run_doctor,
    submit_cli_approval,
    sync_state_to_databases,
)
from src.paper_trader.hitl import HitlQueue
from src.paper_trader.trader import PaperTrader


def cmd_init_env() -> None:
    s = load_settings(persist_salt=True)
    print(f"PERSON_HMAC_SALT 준비 완료 (len={len(s.person_hmac_salt)})")
    for label, val in [
        ("OPENAI_API_KEY", s.openai_api_key),
        ("OPENDART_API_KEY", s.opendart_api_key),
        ("DATA_GO_KR_API_KEY", s.data_go_kr_api_key),
    ]:
        print(f"  - {label}: {'SET' if val else 'MISSING (.env에 입력 필요)'}")


def cmd_doctor() -> None:
    s = load_settings(persist_salt=False)
    diag = run_doctor(s)
    print("=== SYSTEM DOCTOR ===")
    print(f".env 파일 존재: {'YES' if diag['env_exists'] else 'NO (.env.example 복사 필요)'}")
    print("API 키:")
    for k, ok in diag["keys"].items():
        print(f"  - {k}: {'OK' if ok else 'MISSING'}")
    print("Python 패키지:")
    for k, ok in diag["packages"].items():
        print(f"  - {k}: {'OK' if ok else 'NOT INSTALLED'}")
    print("로컬 Docker DB 포트:")
    for k, ok in diag["ports"].items():
        print(f"  - {k}: {'OPEN' if ok else 'CLOSED (docker compose up -d 필요)'}")
    print(f"실데이터 즉시 실행 가능: {'READY' if diag['ready_for_live'] else 'WAITING_FOR_ENV'}")


def cmd_demo_e2e() -> None:
    """샘플 기업집단 연쇄 회생 시나리오로 전 파이프라인 관통 실행."""
    salt = "demo-local-salt-only"
    corp_master = [
        {"corp_code": "00100001", "corp_name": "가나홀딩스", "stock_code": "100001"},
        {"corp_code": "00200002", "corp_name": "다라전자", "stock_code": "200002"},
    ]
    linker = EntityLinker(corp_master)
    m_parent = linker.link("(주)가나홀딩스")
    m_spc = linker.link("가나투자조합1호")
    m_sub = linker.link("주식회사 다라전자")

    person_key, masked = make_person_key("김철수", "1968년 05월", salt)
    entities = [
        EntityNode(entity_id=m_parent.matched_id, entity_type="Company", entity_name="가나홀딩스", stock_code="100001"),
        EntityNode(entity_id=m_spc.matched_id, entity_type="UnlistedEntity", entity_name=m_spc.entity_name),
        EntityNode(entity_id=m_sub.matched_id, entity_type="Company", entity_name="다라전자", stock_code="200002"),
    ]
    holdings = apply_pit_revisions(
        [
            EquityHoldingNode(
                holding_id="H1",
                holder_entity_id=m_parent.matched_id,
                target_entity_id=m_spc.matched_id,
                stake_pct=60.0,
                relation_type="SUBSIDIARY",
                rcept_no="20250331000001",
                match_stage=m_spc.match_stage,
                valid_from=date(2025, 3, 31),
            ),
            EquityHoldingNode(
                holding_id="H2",
                holder_entity_id=m_spc.matched_id,
                target_entity_id=m_sub.matched_id,
                stake_pct=35.0,
                relation_type="AFFILIATE",
                rcept_no="20250331000002",
                match_stage=m_sub.match_stage,
                valid_from=date(2025, 3, 31),
            ),
        ]
    )
    event = DisclosureEventNode(
        rcept_no="20250512000999",
        entity_id=m_sub.matched_id,
        event_code="REHAB_FILING",
        disclosed_date=date(2025, 5, 12),
        report_nm="회생절차 개시신청",
    )

    graph = InMemoryGraphStore()
    graph.sync_all(entities=entities, persons=[], holdings=holdings, exec_tenures=[], events=[event])

    hitl = HitlQueue(mode="cli")
    agent = OntologySignalAgent(
        graph=graph,
        hitl_queue=hitl,
        semantic_stats={"REHAB_FILING": (24, -14.2)},
        use_llm=False,
    )
    state = agent.run(
        AgentState(
            event=event,
            signal_date=date(2025, 5, 12),
            rule_id="R_SHORT_AFFILIATE_DISTRESSED",
            horizon="SHORT",
            direction="SELL_AVOID",
            category="DISTRESSED",
        )
    )
    assert not state.halted_safely and len(state.verified_drafts) == 1
    draft = state.verified_drafts[0]
    hitl.submit_cli_decision(draft.signal_id, "APPROVE", reason="계열사 회생 전이 리스크 확인")

    raw_prices = [
        {"entity_id": m_parent.matched_id, "trade_date": date(2025, 5, 12), "raw_close": 10000, "volume": 50000},
        {"entity_id": m_parent.matched_id, "trade_date": date(2025, 5, 13), "raw_close": 10000, "volume": 0},
        {"entity_id": m_parent.matched_id, "trade_date": date(2025, 5, 14), "raw_close": 9000, "volume": 120000},
        {"entity_id": m_parent.matched_id, "trade_date": date(2025, 5, 15), "raw_close": 7200, "volume": 90000},
    ]
    gold_px = build_gold_prices(raw_prices)
    trader = PaperTrader()
    trader.register_approved_signal(
        draft.signal_id, draft.target_entity_id, draft.direction, draft.horizon, date(2025, 5, 12)
    )
    last_snap = None
    for d_off in range(1, 4):
        dt = date(2025, 5, 12) + timedelta(days=d_off)
        row = gold_px[gold_px["trade_date"] == dt].iloc[0]
        last_snap = trader.step_day(
            dt, {m_parent.matched_id: (float(row["adj_close"]), bool(row["is_tradable"]))}
        )

    pos = trader.positions[0]
    print("=== E2E DEMO PASS ===")
    print(f"임원 비식별화: {masked} -> {person_key[:12]}... (생년월 평문 미저장)")
    print(f"에이전트 경보: {draft.draft_summary}")
    print(
        f"가상투자 체결: 진입일={pos.entry_date} (거래정지 유예 {pos.deferral_days}일), "
        f"바스켓 매도 방어율={last_snap.basket_avoided_loss_pctp:+.2f}%p"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="DART Ontology Agent CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("init-env", help="PERSON_HMAC_SALT 자동 생성 및 필수 키 점검")
    sub.add_parser("doctor", help="환경·패키지·DB·API 준비 상태 종합 진단")
    sub.add_parser("demo-e2e", help="단건 연쇄 회생 E2E 데모")
    sub.add_parser("eval-all", help="포트폴리오 정량 평가 3종 + 백테스트 리포트 생성")

    p_bf = sub.add_parser("backfill", help="5개년 수집·정제·그래프·백테스트 일괄 실행")
    p_bf.add_argument("--mode", choices=["auto", "live", "fixture"], default="auto")
    p_bf.add_argument("--start-year", type=int, default=2021)
    p_bf.add_argument("--end-year", type=int, default=2025)
    p_bf.add_argument("--universe", default="", help="커스텀 유니버스 YAML 경로 (예: config/universe_kospi50.yaml)")

    p_db = sub.add_parser("daily-batch", help="평일 장 마감 후 1회 가상투자·신호 배치")
    p_db.add_argument("--date", default=date.today().isoformat())
    p_db.add_argument("--mode", choices=["auto", "live", "fixture"], default="auto")

    p_ap = sub.add_parser("approve", help="CLI 모드 수동 신호 승인/관찰/무시 처리")
    p_ap.add_argument("--signal-id", required=True)
    p_ap.add_argument("--decision", choices=["APPROVE", "OBSERVE", "IGNORE"], required=True)
    p_ap.add_argument("--reason", default="")

    p_web = sub.add_parser("web", help="로컬 인터랙티브 웹 대시보드 서버 실행")
    p_web.add_argument("--host", default="127.0.0.1")
    p_web.add_argument("--port", type=int, default=8765)

    p_rp = sub.add_parser("replay-live", help="최근 실제 공시 대상 에이전트(gpt-4o-mini)+가상투자 리플레이")
    p_rp.add_argument("--max-events", type=int, default=5)
    p_ec = sub.add_parser("enrich-contracts", help="Bronze 채무보증·금전대여 원문 XML + 기업개황(업종) 온톨로지 확장")
    p_ec.add_argument("--max-docs", type=int, default=400)
    p_supply = sub.add_parser("enrich-supply", help="공시 원문에서 공급자·구매자가 확인된 공급계약 적재")
    p_supply.add_argument("--cached-only", action="store_true", help="저장된 XML만 사용")
    p_collateral = sub.add_parser("enrich-collateral", help="공시에서 담보 제공자·채무자가 확인된 담보 계약 적재")
    p_collateral.add_argument("--cached-only", action="store_true", help="저장된 XML만 사용")
    p_fin = sub.add_parser("enrich-financials", help="OpenDART 분기·연간 재무제표(제출일 기준) 수집·적재")
    p_fin.add_argument("--start-year", type=int, default=2021)
    p_fin.add_argument("--end-year", type=int, default=2026)
    p_fin.add_argument("--universe", default="", help="대상 유니버스 YAML 경로 (비우면 전체 시세 보유 종목)")
    p_monthly = sub.add_parser("simulate-monthly", help="2026년 월별 워크포워드 가상투자와 대조군 비교")
    p_monthly.add_argument("--mock", action="store_true", help="API 없이 체결 및 리포트 테스트")
    p_monthly.add_argument("--cash-matched", action="store_true", help="현금 20% 통제, 1일·15일 종목 선택 비교")
    p_monthly.add_argument("--schedule", choices=["monthly", "tri-monthly"], default="monthly", help="월 1회(1일) 또는 월 3회(1·11·21일) 자유 운용")
    p_cfg = sub.add_parser("simulate-config", help="YAML 설정 파일 기반 기간·빈도·유니버스 자유 시뮬레이션")
    p_cfg.add_argument("--config", default="config/simulation.yaml", help="시뮬레이션 설정 YAML 경로")
    p_cfg.add_argument("--mock", action="store_true", help="API 없이 체결·누수·리포트 사전 검증")
    p_rec = sub.add_parser("recommend", help="2단계(Base Top-10 → Ontology 그래프 리랭킹) 실전 종목 추천 브리프 생성")
    p_rec.add_argument("--as-of", default="", help="기준일 YYYY-MM-DD (비우면 저장된 최신 거래일)")
    p_rec.add_argument("--universe", default="config/universe_kospi50.yaml", help="대상 유니버스 YAML 경로")
    p_rec.add_argument("--capital", type=int, default=50_000_000, help="투자 자본금 (원, 기본 5,000만 원)")
    p_rec.add_argument("--pick-count", type=int, default=5, help="추천 종목 수 (기본 5)")
    p_rec.add_argument("--cash-pct", type=float, default=20.0, help="목표 현금 비중 (%, 기본 20)")
    p_rec.add_argument("--deterministic", action="store_true", help="API 호출 없이 정량+온톨로지 규칙으로 즉시 실행")
    p_rec.add_argument("--output-md", default="", help="브리프를 마크다운 파일로 저장할 경로")
    sub.add_parser("sync-db", help="저장된 data/state 실데이터를 PostgreSQL·Neo4j에 일괄 동기화")

    args = parser.parse_args()
    if args.command == "init-env":
        cmd_init_env()
    elif args.command == "doctor":
        cmd_doctor()
    elif args.command == "demo-e2e":
        cmd_demo_e2e()
    elif args.command == "backfill":
        from pathlib import Path

        s = load_settings(persist_salt=False)
        uni_p = Path(args.universe) if args.universe else None
        res = run_backfill(s, mode=args.mode, start_year=args.start_year, end_year=args.end_year, universe_path=uni_p)
        print("=== BACKFILL DONE ===")
        for k, v in res.items():
            print(f"  - {k}: {v}")
    elif args.command == "daily-batch":
        s = load_settings(persist_salt=False)
        res = run_daily_batch(s, target_date=date.fromisoformat(args.date), mode=args.mode)
        print("=== DAILY BATCH DONE ===")
        for k, v in res.items():
            print(f"  - {k}: {v}")
    elif args.command == "approve":
        s = load_settings(persist_salt=False)
        res = submit_cli_approval(s, args.signal_id, args.decision, args.reason)
        print(f"HITL 기록 완료: {res}")
    elif args.command == "web":
        import uvicorn

        uvicorn.run("src.web.app:app", host=args.host, port=args.port, log_level="info")
    elif args.command == "replay-live":
        s = load_settings(persist_salt=False)
        res = replay_recent_live_signals(s, max_events=args.max_events)
        print("=== LIVE REPLAY DONE ===")
        for k, v in res.items():
            print(f"  - {k}: {v}")
    elif args.command == "enrich-contracts":
        from src.lake.contract_enrichment import run_contract_enrichment

        s = load_settings(persist_salt=False)
        res = run_contract_enrichment(s, max_docs=args.max_docs)
        print("=== CONTRACT ENRICHMENT DONE ===")
        for k, v in res.items():
            print(f"  - {k}: {v}")
    elif args.command == "sync-db":
        s = load_settings(persist_salt=False)
        res = sync_state_to_databases(s)
        print("=== DB SYNC DONE ===")
        for k, v in res.items():
            print(f"  - {k}: {v}")
    elif args.command == "enrich-supply":
        from src.lake.supply_contracts import run_supply_enrichment

        results = run_supply_enrichment(load_settings(persist_salt=False), cached_only=args.cached_only)
        for name, count in results.items():
            print(f"{name}: {count}")
    elif args.command == "enrich-collateral":
        from src.lake.collateral_contracts import run_collateral_enrichment

        results = run_collateral_enrichment(load_settings(persist_salt=False), cached_only=args.cached_only)
        for name, count in results.items():
            print(f"{name}: {count}")
    elif args.command == "enrich-financials":
        from pathlib import Path
        import yaml
        from src.lake.financials import run_financials_enrichment

        s = load_settings(persist_salt=False)
        uni_ids = None
        if args.universe:
            ucfg = yaml.safe_load(Path(args.universe).read_text(encoding="utf-8")) or {}
            uni_ids = [str(item["corp_code"]) for item in ucfg.get("watch_universe", []) if item.get("corp_code")]
        res = run_financials_enrichment(s, start_year=args.start_year, end_year=args.end_year, universe_ids=uni_ids)
        print("=== FINANCIALS ENRICHMENT DONE ===")
        for k, v in res.items():
            print(f"  - {k}: {v}")
    elif args.command == "simulate-config":
        from pathlib import Path
        from src.backtest.monthly_sim import ARMS, run_config_simulation

        settings = load_settings(persist_salt=False)
        result = run_config_simulation(settings, Path(args.config), mock=args.mock)
        u_cnt = result["universe_count"]
        labels = {**ARMS, "equal_weight": f"{u_cnt}종목 균등 보유"}
        for arm, row in result["comparison"].items():
            print(f"{labels[arm]}: {row['final_krw']:,.0f}원 ({row['return_pct']:+.2f}%, MDD {row['mdd_pct']:.2f}%)")
        print(f"리포트: {result['report']}")
        print(f"상세 로그: {result['detail']}")
        for arm, p in (result.get("csv_paths") or {}).items():
            print(f"매매 CSV ({arm}): {p}")
    elif args.command == "recommend":
        from pathlib import Path
        from src.backtest.advisor import (
            load_universe_ids,
            render_recommendation_markdown,
            run_recommendation,
        )
        from src.backtest.monthly_data import load_monthly_data

        s = load_settings(persist_salt=False)
        uni_ids = load_universe_ids(args.universe)
        # 시세 커버리지 확인을 위해 2025-10-31 기준 로드 후 최신 거래일 선택
        data = load_monthly_data(s.data_dir, date(2025, 10, 31), universe_entity_ids=uni_ids)
        as_of = date.fromisoformat(args.as_of) if args.as_of else max(data.index)
        rec = run_recommendation(
            data, as_of,
            capital_krw=args.capital, target_cash_pct=args.cash_pct,
            pick_count=args.pick_count, live=not args.deterministic,
        )
        md = render_recommendation_markdown(rec)
        print(md)
        if args.output_md:
            out_p = Path(args.output_md)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            out_p.write_text(md, encoding="utf-8")
            print(f"브리프 저장 완료: {out_p}")
    elif args.command == "simulate-monthly":
        from src.backtest.monthly_sim import ARMS, run_monthly_simulation

        settings = load_settings(persist_salt=False)
        if args.cash_matched:
            from src.backtest.cash_matched_sim import run_cash_matched_simulation

            result = run_cash_matched_simulation(settings, mock=args.mock)
        else:
            result = run_monthly_simulation(settings, mock=args.mock, schedule=args.schedule)
        for arm, row in result["comparison"].items():
            print(f"{ARMS[arm]}: {row['final_krw']:,.0f}원 ({row['return_pct']:+.2f}%, MDD {row['mdd_pct']:.2f}%)")
        print(f"리포트: {result['report']}")
        print(f"상세 로그: {result['detail']}")
        for arm, p in (result.get("csv_paths") or {}).items():
            print(f"매매 CSV ({arm}): {p}")
    elif args.command == "eval-all":
        from eval.run_all_evals import run_all_and_write_report

        summary = run_all_and_write_report()
        print("=== EVAL ALL DONE ===")
        print(f"  - ER F1 (300 pairs): {summary['er']['f1']:.4f}")
        print(f"  - Ontology Ablation (60 Qs): {summary['ontology']}")
        print(f"  - Factcheck Leak Rate OFF vs ON (200 cases): {summary['factcheck']['off_leak_rate_pct']:.1f}% -> {summary['factcheck']['on_leak_rate_pct']:.1f}%")
        print(f"  - Report: {summary['report_path']}")


if __name__ == "__main__":
    main()
