from __future__ import annotations

import re
from pathlib import Path

import pytest

from eval.er_benchmark import run_er_benchmark
from eval.factcheck_eval import run_factcheck_200_eval
from eval.ontology_ablation import run_ontology_ablation
from ontology.validator import DisclosureEventNode, EntityNode, EquityHoldingNode
from src.agent.mcp_client import validate_and_repair_cypher
from src.agent.workflow import AgentState, OntologySignalAgent
from src.core.config import PROJECT_ROOT, load_settings
from src.core.fixtures import generate_realistic_5y_raw_dataset
from src.graph.neo4j_sync import InMemoryGraphStore
from src.ingestion.opendart import OpenDartClient
from src.lake.entity_linking import EntityLinker
from src.lake.parsers.disclosures import (
    parse_executives,
    parse_fsc_stock_prices,
    parse_major_shareholders,
    parse_other_corp_investments,
    parse_stake_reports,
)
from src.lake.silver_to_gold import build_gold_prices
from src.pipelines.backfill import run_backfill
from src.pipelines.daily_batch import run_daily_batch
from src.pipelines.ops import run_doctor, submit_cli_approval
from src.agent.hitl import HitlQueue


def test_disclosure_collection_reads_all_pages(monkeypatch):
    client = OpenDartClient("test")
    monkeypatch.setattr(client, "_get_payload", lambda _, params: {
        "total_page": 12, "list": [{"page": params["page_no"]}],
    })
    assert client.fetch_disclosures("00000001", "20260101", "20261130") == [
        {"page": page} for page in range(1, 13)
    ]


def test_hyundai_investment_abbreviation_keeps_mexican_subsidiary_separate():
    linker = EntityLinker([{"corp_code": "00164645", "corp_name": "HMM", "stock_code": "011200"}])
    row = {"rcept_no": "20260318001394", "inv_prm": "HMM", "trmend_blce_qota_rt": "99.99"}
    subsidiaries, holdings, _ = parse_other_corp_investments([
        {**row, "corp_code": "00164742", "frst_acqs_de": "2013.10.23"},
        {**row, "corp_code": "00164742", "frst_acqs_de": "2026.03.01"},
        {**row, "corp_code": "00000001", "frst_acqs_de": "2013.10.23"},
    ], "", linker)
    assert len(subsidiaries) == 1
    assert subsidiaries[0].entity_name == "HYUNDAI MOTOR DE MEXICO S DE RL DE CV"
    assert [h.target_entity_id for h in holdings] == [subsidiaries[0].entity_id, "00164645", "00164645"]


def test_real_opendart_and_fsc_parsers_handle_summary_rows_and_fltrt_split() -> None:
    corp_master = [
        {"corp_code": "00100001", "corp_name": "가나홀딩스", "stock_code": "100001"},
        {"corp_code": "00200002", "corp_name": "다라전자", "stock_code": "200002"},
    ]
    linker = EntityLinker(corp_master)

    # 1) 최대주주현황: '계' 요약행과 친인척 개인주주는 제외, 비상장 SPC는 UnlistedEntity 보존
    u1, h1, _ = parse_major_shareholders(
        [
            {"rcept_no": "20250331000001", "corp_code": "00200002", "nm": "가나투자조합1호", "relate": "최대주주", "trmend_posesn_stock_qota_rt": "35.50"},
            {"rcept_no": "20250331000001", "corp_code": "00200002", "nm": "홍길동", "relate": "친인척", "trmend_posesn_stock_qota_rt": "2.10"},
            {"rcept_no": "20250331000001", "corp_code": "00200002", "nm": "계", "relate": "-", "trmend_posesn_stock_qota_rt": "37.60"},
        ],
        linker,
    )
    assert len(h1) == 1 and len(u1) == 1 and u1[0].entity_type == "UnlistedEntity"

    # 2) 타법인출자현황: '합계' 제외 + 쉼표/공백 안전 파싱
    _, h2, _ = parse_other_corp_investments(
        [
            {"rcept_no": "20250331000002", "corp_code": "00100001", "inv_prm": "(주)다라전자", "trmend_blce_qota_rt": "42.00"},
            {"rcept_no": "20250331000002", "corp_code": "00100001", "inv_prm": "합계", "trmend_blce_qota_rt": "100.00"},
        ],
        "00100001",
        linker,
    )
    assert len(h2) == 1 and h2[0].target_entity_id == "00200002"

    # 3) 임원현황: 생년월 결측행 안전 스킵 + HMAC 비식별화
    persons, tenures = parse_executives(
        [
            {"rcept_no": "20250331000003", "corp_code": "00100001", "nm": "김대표", "birth_ym": "1968년 05월", "ofcps": "대표이사", "rgist_exctv_at": "등기임원"},
            {"rcept_no": "20250331000003", "corp_code": "00100001", "nm": "박결측", "birth_ym": "-", "ofcps": "사외이사", "rgist_exctv_at": "등기임원"},
        ],
        "00100001",
        "test-salt",
    )
    assert len(persons) == 1 and len(tenures) == 1 and tenures[0].is_registered is True

    # 4) 대량보유보고서: +1.0%p 이상 매입 시 INSIDER_BUY 이벤트 생성
    _, h3, ev3 = parse_stake_reports(
        [
            {"rcept_no": "20250410000001", "rcept_dt": "20250410", "corp_code": "00200002", "repror": "가나홀딩스", "stkrt": "44.00", "stkrt_irds": "2.00"}
        ],
        "majorstock.json",
        linker,
    )
    assert len(h3) == 1 and len(ev3) == 1 and ev3[0].event_code == "INSIDER_BUY"

    # 5) 금융위 시세: 선행 'A' 종목코드 정규화 + basPrc 없이 fltRt만으로 2:1 액면분할 수정주가 보정
    raw_fsc = [
        {"basDt": "20250501", "srtnCd": "A100001", "clpr": "10000", "hipr": "10100", "lopr": "9900", "trqu": "50000", "fltRt": "0.00"},
        {"basDt": "20250502", "srtnCd": "A100001", "clpr": "5050", "hipr": "5100", "lopr": "4950", "trqu": "90000", "fltRt": "1.00"},
    ]
    parsed_px = parse_fsc_stock_prices(raw_fsc, {"100001": "00100001"})
    gold_px = build_gold_prices(parsed_px)
    assert gold_px.loc[0, "adj_close"] == pytest.approx(5000.0, abs=1.0)
    assert gold_px.loc[1, "daily_ret_pct"] == pytest.approx(1.0, abs=0.05)


def test_cypher_readonly_gate_and_schema_auto_repair() -> None:
    # 1) 쓰기 Cypher 즉시 차단
    bad_write = validate_and_repair_cypher("MATCH (n:Company) SET n.name = 'hack' RETURN n")
    assert bad_write.valid is False

    # 2) 오타 라벨/관계 및 누락된 Point-in-Time 조건 자동 수리
    noisy = "MATCH (a:CompanyNode)-[:OWNS]->(eh:Holding)-[:INVESTS_IN]->(b:CompanyNode) RETURN b"
    repaired = validate_and_repair_cypher(noisy)
    assert repaired.valid is True and repaired.repaired is True
    assert ":Company" in repaired.cypher and ":HOLDS_EQUITY" in repaired.cypher
    assert "as_of_date" in repaired.cypher

    # 3) 에이전트 2번 노드 통합 자동 수리 동작 확인
    graph = InMemoryGraphStore()
    ev = DisclosureEventNode(
        rcept_no="20250512000111", entity_id="002", event_code="REHAB_FILING",
        disclosed_date=__import__("datetime").date(2025, 5, 12), report_nm="회생절차 개시신청"
    )
    graph.sync_all(
        entities=[
            EntityNode(entity_id="001", entity_type="Company", entity_name="모회사"),
            EntityNode(entity_id="002", entity_type="Company", entity_name="자회사"),
        ],
        persons=[],
        holdings=[
            EquityHoldingNode(
                holding_id="H1", holder_entity_id="001", target_entity_id="002",
                stake_pct=40.0, relation_type="SUB", rcept_no="20250331000001",
                match_stage="EXACT", valid_from=__import__("datetime").date(2025, 3, 31),
            )
        ],
        exec_tenures=[],
        events=[ev],
    )
    agent = OntologySignalAgent(graph=graph, hitl_queue=HitlQueue("cli"), semantic_stats={"REHAB_FILING": (20, -10.0)})
    state = agent.run(
        AgentState(
            event=ev,
            signal_date=__import__("datetime").date(2025, 5, 12),
            rule_id="R_SHORT_AFFILIATE_DISTRESSED",
            horizon="SHORT",
            direction="SELL_AVOID",
            category="DISTRESSED",
            candidate_cypher=noisy,
        )
    )
    assert not state.halted_safely and len(state.query_repairs) >= 3 and len(state.verified_drafts) == 1


def test_full_5y_backfill_and_25day_daily_batch_orchestration(tmp_path: Path) -> None:
    settings = load_settings(persist_salt=False)
    data_dir = tmp_path / "data"
    reports_dir = tmp_path / "reports"

    # 1) 5개년 백필 오케스트레이션 (Bronze Parquet → Silver → Gold → Graph → Backtest → Go/No-Go)
    bf = run_backfill(settings, mode="fixture", data_dir=data_dir, reports_dir=reports_dir)
    assert bf["mode"] == "fixture"
    assert bf["unlisted_entities"] == 5
    assert bf["backtest_rows"] >= 60
    assert "REHAB_FILING" in bf["go_live_rules"]
    assert "MERGER_SPLIT" in bf["blocked_rules"]  # 15건 미만 자동 차단 확인
    assert (reports_dir / "backtest_summary.md").exists()
    assert (data_dir / "bronze" / "opendart" / "disclosures.parquet").exists()

    # 2) 연속 25거래일 일일 가상투자 배치 오케스트레이션 (승인 반영 → T+1 거래정지 유예 → 바스켓 방어율 %p)
    raw = generate_realistic_5y_raw_dataset()
    first_day_res = run_daily_batch(
        settings, target_date=raw.forward_dates[0], mode="fixture",
        data_dir=data_dir, reports_dir=reports_dir, auto_approve_for_sim=False
    )
    assert first_day_res["new_alerts"] >= 1

    # CLI 승인 명령으로 Day 1 경보 전건 승인
    from src.core.repository import LocalFileRepository

    alerts, pending, _, _, _ = LocalFileRepository(data_dir / "state").load_ops_bundle()
    assert len(pending) >= 1
    for sig_id in list(pending.keys()):
        submit_cli_approval(settings, sig_id, "APPROVE", reason="회생 리스크 방어 승인", data_dir=data_dir)

    last_res = None
    for fwd_dt in raw.forward_dates[1:]:
        last_res = run_daily_batch(
            settings, target_date=fwd_dt, mode="fixture",
            data_dir=data_dir, reports_dir=reports_dir, auto_approve_for_sim=True
        )
    assert last_res is not None
    # 알파그룹 회생 공시 후 T+1 거래정지 유예를 거쳐 T+2 매도 → 이후 하락 방어로 양(+)의 %p 확인
    assert last_res["basket_avoided_loss_pctp"] > 0.0
    assert (reports_dir / "daily" / f"{raw.forward_dates[-1].isoformat()}.md").exists()

    diag = run_doctor(settings)
    assert "packages" in diag and "ports" in diag


def test_eval_3_suites_and_sql_repo_consistency() -> None:
    er = run_er_benchmark()
    assert er["total_pairs"] == 300
    assert er["f1"] >= 0.90
    assert er["unlisted_separation_acc"] >= 0.95

    onto = run_ontology_ablation()
    assert onto["total_questions"] == 60
    acc = onto["accuracy_pct"]
    assert acc["4_ontology_with_repair"] > acc["1_table_schema_only"]
    assert acc["4_ontology_with_repair"] >= 95.0

    fc = run_factcheck_200_eval()
    assert fc["total_cases"] == 200
    assert fc["off_leak_rate_pct"] == 100.0
    assert fc["on_leak_rate_pct"] == 0.0
    assert fc["clean_preservation_pct"] == 100.0

    # SQL DDL(01_init_schemas.sql + 02_semantic_views.sql)과 PostgresRepository 테이블·뷰 참조 정합성 검증
    ddl_text = (PROJECT_ROOT / "sql" / "01_init_schemas.sql").read_text(encoding="utf-8") + "\n" + (
        PROJECT_ROOT / "sql" / "02_semantic_views.sql"
    ).read_text(encoding="utf-8")
    repo_text = (PROJECT_ROOT / "src" / "core" / "repository.py").read_text(encoding="utf-8")
    defined = set(re.findall(r"(?:TABLE|VIEW)\s+(?:IF NOT EXISTS\s+)?((?:silver|gold|semantic|ops)\.[a-z0-9_]+)", ddl_text))
    used = set(re.findall(r"(?:INTO|FROM)\s+((?:silver|gold|semantic|ops)\.[a-z0-9_]+)", repo_text))
    assert used.issubset(defined), f"DDL에 없는 테이블/뷰 참조: {used - defined}"
