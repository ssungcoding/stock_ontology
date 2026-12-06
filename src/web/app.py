from __future__ import annotations

import hmac
import json
import os
from collections import Counter, OrderedDict
from dataclasses import asdict
from datetime import date
from itertools import chain
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, Response
from pydantic import BaseModel, Field

from eval.er_benchmark import run_er_benchmark
from eval.factcheck_eval import run_factcheck_200_eval
from eval.ontology_ablation import run_ontology_ablation
from ontology.validator import load_ontology_schema
from src.backtest.advisor import (
    build_company_dossier,
    build_universe_screener,
    discover_simulations,
    export_simulation_csv_bytes,
    load_simulation_detail,
    load_universe_ids,
    render_recommendation_markdown,
    run_recommendation,
)
from src.backtest.monthly_data import MonthlyData, load_monthly_data
from src.config import load_settings
from src.db_repo import LocalFileRepository
from src.fixtures.realistic_5y_dataset import generate_realistic_5y_raw_dataset
from src.graph.neo4j_sync import InMemoryGraphStore, is_contract_active
from src.orchestrator import run_backfill, run_daily_batch, run_doctor, submit_cli_approval
from src.paper_trader.hitl import DecisionType

INDEX_HTML = Path(__file__).with_name("index.html")
app = FastAPI(title="DART 공시 관계 온톨로지 & 가상투자 대시보드")

_EVAL_CACHE: dict[str, Any] | None = None
_MONTHLY_DATA_CACHE: tuple[str, MonthlyData] | None = None
_SCREENER_CACHE: OrderedDict[tuple[str, str], dict[str, Any]] = OrderedDict()
_SCREENER_CACHE_MAX = 32
_LIVE_RECOMMEND_LOCK = Lock()
_LOOPBACK_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


def _require_admin_if_remote(request: Request) -> None:
    """로컬 루프백 외 원격 요청에서 유료 API 호출·승인 변조를 차단(WEB_ADMIN_TOKEN 검증)."""
    host = (request.client.host if request.client else "") or ""
    if host in _LOOPBACK_HOSTS:
        return
    expected = os.getenv("WEB_ADMIN_TOKEN", "").strip()
    provided = (request.headers.get("x-admin-token") or "").strip()
    if not expected or not hmac.compare_digest(provided, expected):
        raise HTTPException(status_code=403, detail="원격 요청에는 유효한 X-Admin-Token 인증이 필요합니다.")


def _get_screener_cached(data: MonthlyData, as_of: date) -> dict[str, Any]:
    cache_key = (str(_data_root().resolve()), as_of.isoformat())
    cached = _SCREENER_CACHE.get(cache_key)
    if cached is not None:
        _SCREENER_CACHE.move_to_end(cache_key)
        return cached
    res = build_universe_screener(data, as_of)
    res.pop("_payload", None)
    _SCREENER_CACHE[cache_key] = res
    while len(_SCREENER_CACHE) > _SCREENER_CACHE_MAX:
        _SCREENER_CACHE.popitem(last=False)
    return res

MATCH_GRADE_GUIDE = [
    {
        "grade": "EXACT",
        "rank": "1등급 (정확 일치)",
        "confidence": "100% (1.00)",
        "criteria": "공시에 적힌 회사 이름이 금감원 공식 회사명과 글자 하나 안 틀리고 완전히 똑같은 경우",
        "example_rule": "예: '삼성전자' → 삼성전자",
    },
    {
        "grade": "NORMALIZED",
        "rank": "2등급 (표기 정리 일치)",
        "confidence": "95% (0.95)",
        "criteria": "'(주)', '주식회사', '㈜', 띄어쓰기, 특수문자를 정리했을 때 공식 회사명과 똑같은 경우",
        "example_rule": "예: '(주)두산에너빌리티' → 두산에너빌리티",
    },
    {
        "grade": "CROSS_ALIAS",
        "rank": "3등급 (구사명·별칭·교차검증)",
        "confidence": "90% (0.90)",
        "criteria": "사명이 바뀐 옛날 이름(별칭 사전)이나 양쪽 회사가 서로 출자를 공시한 교차검증으로 연결된 경우",
        "example_rule": "예: '두산중공업' → 두산에너빌리티, '대유에이텍' → 디와이에이",
    },
    {
        "grade": "MANUAL_REVIEW",
        "rank": "4등급 (유사도 검수 후보)",
        "confidence": "82~89%",
        "criteria": "이름이 82% 이상 비슷해서 후보로 연결했지만, 오타·유사 사명 여부를 사람이 확인하도록 표시한 등급",
        "example_rule": "예: 약칭·오타가 섞인 법인명",
    },
    {
        "grade": "UNLISTED_FALLBACK",
        "rank": "5등급 (비상장·조합 분리 보존)",
        "confidence": "비상장 노드 분리",
        "criteria": "공식 상장/외감 명단에 없는 비상장사·투자조합·해외법인은 억지로 상장사에 붙이지 않고 '비상장 연결고리'로 따로 보관",
        "example_rule": "예: '○○투자조합1호', 해외 판매법인 → 우회 지배 경로(2~3단계)만 유지",
    },
]

PRESET_NAMES = ["두산", "태영건설", "위니아", "티와이홀딩스", "SK", "한화", "삼성물산", "삼성전자", "현대자동차", "LG"]


class ApproveRequest(BaseModel):
    signal_id: str
    decision: DecisionType
    reason: str = "web_ui"


class RecommendRequest(BaseModel):
    as_of_date: str | None = None
    capital_krw: int = Field(default=50_000_000, ge=1_000_000, le=10_000_000_000)
    target_cash_pct: float = Field(default=20.0, ge=0.0, le=90.0)
    pick_count: int = Field(default=5, ge=1, le=10)
    live: bool = False


def _get_monthly_data() -> MonthlyData:
    global _MONTHLY_DATA_CACHE
    root = _data_root()
    key = str(root.resolve())
    if _MONTHLY_DATA_CACHE is None or _MONTHLY_DATA_CACHE[0] != key:
        uni_ids = load_universe_ids()
        try:
            data = load_monthly_data(root, date(2025, 10, 31), universe_entity_ids=uni_ids)
        except ValueError:
            data = load_monthly_data(root, date.today(), universe_entity_ids=None)
        _MONTHLY_DATA_CACHE = (key, data)
        _SCREENER_CACHE.clear()
    return _MONTHLY_DATA_CACHE[1]


def _resolve_as_of(data: MonthlyData, as_of_date: str | None) -> date:
    if not as_of_date:
        return max(data.index)
    try:
        dt = date.fromisoformat(as_of_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"잘못된 날짜 형식: {as_of_date}") from exc
    min_d, max_d = min(data.index), max(data.index)
    if dt < min_d:
        raise HTTPException(status_code=400, detail=f"기준일은 {min_d.isoformat()} 이후여야 합니다.")
    return min(dt, max_d)


def _data_root() -> Path:
    return load_settings(persist_salt=False).data_dir


def _state_dir() -> Path:
    return _data_root() / "state"


def _seed_simulation_if_needed(force: bool = False) -> None:
    s = load_settings(persist_salt=False)
    state_dir = s.data_dir / "state"
    ent_p = state_dir / "gold_entities.json"
    snap_p = state_dir / "ops_snapshots.json"
    # 매 요청마다 전체 gold/ops 파일을 디스크에서 파싱하지 않고 비어있지 않은 상태 파일 존재만 O(1) 확인
    if not force and ent_p.exists() and snap_p.exists() and ent_p.stat().st_size > 2 and snap_p.stat().st_size > 2:
        return
    repo = LocalFileRepository(state_dir)
    _, _, _, _, snapshots = repo.load_ops_bundle()
    entities, _, _, _, _, _, _ = repo.load_gold()
    if not force and entities and snapshots:
        return

    run_backfill(s, mode="fixture")
    raw = generate_realistic_5y_raw_dataset()
    for idx, dt in enumerate(raw.forward_dates):
        run_daily_batch(s, target_date=dt, mode="fixture", auto_approve_for_sim=(idx == 0))


def _get_eval_metrics() -> dict[str, Any]:
    global _EVAL_CACHE
    if _EVAL_CACHE is None:
        _EVAL_CACHE = {
            "er": run_er_benchmark(),
            "ontology": run_ontology_ablation(),
            "factcheck": run_factcheck_200_eval(),
        }
    return _EVAL_CACHE


def _build_pipeline_summary(
    entities: list[Any],
    holdings: list[Any],
    persons: list[Any],
    events: list[Any],
    prices_count: int,
    go_nogo: list[Any],
    contracts_count: int = 0,
) -> dict[str, Any]:
    root = _data_root()
    bronze_files = sorted(str(p.relative_to(root)) for p in (root / "bronze").rglob("*.parquet")) if (root / "bronze").exists() else []
    silver_files = sorted(str(p.relative_to(root)) for p in (root / "silver").rglob("*.parquet")) if (root / "silver").exists() else []
    semantic_files = sorted(str(p.relative_to(root)) for p in (root / "semantic").rglob("*.json")) if (root / "semantic").exists() else []

    grade_path = root / "semantic" / "v_match_grade_stats.json"
    if grade_path.exists():
        grade_stats = json.loads(grade_path.read_text(encoding="utf-8"))
    else:
        cnt = Counter(h.match_stage for h in holdings)
        grade_stats = {"total_matched_rows": len(holdings), "counts_by_grade": dict(cnt), "samples_by_grade": {}}

    return {
        "layers": [
            {
                "step": "1. Bronze (원본 보관)",
                "role": "금감원 OpenDART·KRX에서 받은 원본 데이터를 손대지 않고 Parquet 파일로 그대로 저장",
                "metrics": f"원본 파일 {len(bronze_files)}개 저장됨",
                "files": bronze_files,
            },
            {
                "step": "2. Silver (정제 & 매칭 5등급)",
                "role": "요약행('합계') 제거, 정정공시 묶기, 회사명 5단계 매칭 등급 부여, 임원 생년월 즉시 폐기(암호화 ID 전환)",
                "metrics": f"매칭 등급 로그 {grade_stats.get('total_matched_rows', 0):,}건 · 정제 파일 {len(silver_files)}개",
                "files": silver_files,
            },
            {
                "step": "3. Gold (분석용 스타 스키마)",
                "role": "공시 공개일 기준 유효기간(미래 누수 차단), 액면분할 수정주가 보정, 거래정지·하한가 체결 불가 표시",
                "metrics": f"법인 {len(entities):,}개 · 지분 {len(holdings):,}건 · 임원 {len(persons):,}명 · 주가 {prices_count:,}행",
                "files": ["state/gold_entities.json", "state/gold_holdings.json", "state/gold_prices.parquet"],
            },
            {
                "step": "4. Semantic (표준 지표 & 15건 잠금)",
                "role": "AI가 통계를 엉터리로 계산하지 못하게 수익률·방어율 공식을 고정하고 15건 미만 표본은 출력 차단",
                "metrics": f"검증 규칙 {len(go_nogo)}종 (GO {sum(1 for r in go_nogo if r.get('go_live'))}종 활성화) · 뷰 {len(semantic_files)}개",
                "files": semantic_files or ["semantic/02_views.sql"],
            },
            {
                "step": "5. Ontology (기업 관계 지식그래프)",
                "role": "상장사·비상장 조합·임원·지분보유·채무보증·금전대여·업종·공시사건의 관계 규칙(schema.yaml)으로 1~3단계 위험 전이 경로 탐색",
                "metrics": f"보증·대여 {contracts_count:,}건 · 공시 사건 {len(events):,}건",
                "files": ["ontology/schema.yaml", "ontology/validator.py"],
            },
        ],
        "match_grade_guide": MATCH_GRADE_GUIDE,
        "match_grade_stats": grade_stats,
    }


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    _seed_simulation_if_needed(force=False)
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


@app.get("/api/overview")
def api_overview() -> dict[str, Any]:
    _seed_simulation_if_needed(force=False)
    s = load_settings(persist_salt=False)
    repo = LocalFileRepository(s.data_dir / "state")
    entities, persons, holdings, tenures, events, gold_prices, _ = repo.load_gold()
    contracts = repo.load_contracts()
    supply_contracts = repo.load_supply_contracts()
    collateral_contracts = repo.load_collateral_contracts()
    alerts, pending, decisions, positions, snapshots = repo.load_ops_bundle()
    go_nogo = repo._read_json("go_nogo_rules.json", [])
    poc_path = s.data_dir / "semantic" / "v_credit_contract_poc.json"
    credit_poc = json.loads(poc_path.read_text(encoding="utf-8")) if poc_path.exists() else None

    real_markers = {"00126380", "00117212", "00300557", "00153861", "00181712"}
    is_live_data = any(e.entity_id in real_markers for e in entities)

    # 연결 수(지분 + 채무보증/금전대여) 계산 → 상장사·연결 많은 순으로 정렬
    deg = Counter()
    for h in holdings:
        deg[h.holder_entity_id] += 1
        deg[h.target_entity_id] += 1
    for c in contracts:
        deg[c.provider_entity_id] += 1
        deg[c.counterparty_entity_id] += 1
    document_entities = {}
    for parties in chain(
        ((c.supplier, c.buyer) for c in supply_contracts),
        ((c.provider, c.debtor) for c in collateral_contracts),
    ):
        for entity in parties:
            document_entities[entity.entity_id] = entity
            deg[entity.entity_id] += 1
    searchable = {
        **document_entities,
        **{entity.entity_id: entity for entity in entities if entity.entity_type == "Company" or entity.entity_id in document_entities},
    }

    companies_raw = [
        {
            **e.model_dump(mode="json"),
            "connection_count": int(deg.get(e.entity_id, 0)),
        }
        for e in searchable.values()
    ]
    companies = sorted(
        companies_raw,
        key=lambda x: (0 if x.get("stock_code") else 1, -x["connection_count"], x["entity_name"]),
    )
    unlisted_count = sum(1 for e in entities if e.entity_type == "UnlistedEntity")

    # 대표 기업 빠른 선택 버튼 리스트
    by_name = {c["entity_name"]: c for c in companies}
    watch_presets: list[dict[str, Any]] = []
    for nm in PRESET_NAMES:
        if nm in by_name and by_name[nm]["connection_count"] > 0:
            watch_presets.append(by_name[nm])
    if not watch_presets:
        watch_presets = [c for c in companies if c["connection_count"] > 0][:8]

    merged_alerts: list[dict[str, Any]] = []
    for a in reversed(alerts):
        sid = a["signal_id"]
        dec = decisions.get(sid)
        merged_alerts.append(
            {
                **a,
                "hitl_status": dec.decision if dec else ("PENDING" if sid in pending else "OBSERVE"),
                "hitl_reason": dec.reason if dec else "",
                "hitl_channel": dec.channel if dec else "pending",
            }
        )

    latest_snap = asdict(snapshots[-1]) if snapshots else None
    schema = load_ontology_schema()
    latest_price_dt = str(gold_prices["trade_date"].max())[:10] if not gold_prices.empty else None
    default_as_of = (
        latest_price_dt
        or (latest_snap["trade_date"] if latest_snap else max((ev.disclosed_date for ev in events), default=date.today()).isoformat())
    )

    return {
        "data_mode": "LIVE_OPENDART" if is_live_data else "FIXTURE_SIMULATION",
        "default_as_of_date": default_as_of,
        "doctor": run_doctor(s),
        "counts": {
            "companies": sum(e.entity_type == "Company" for e in searchable.values()),
            "unlisted_entities": unlisted_count,
            "holdings": len(holdings),
            "contracts": len(contracts),
            "supply_contracts": len({c.contract_key for c in supply_contracts}),
            "collateral_contracts": len({c.contract_key for c in collateral_contracts}),
            "persons": len(persons),
            "tenures": len(tenures),
            "events": len(events),
        },
        "watch_presets": watch_presets,
        "companies": companies,
        "ontology_schema": {
            "nodes": list(schema["nodes"].keys()),
            "relationships": list(schema["relationships"].keys()),
            "rules": schema["rules"],
        },
        "pipeline_summary": _build_pipeline_summary(
            entities, holdings, persons, events, len(gold_prices), go_nogo, contracts_count=len(contracts)
        ),
        "credit_contract_poc": credit_poc,
        "backtest_rules": go_nogo,
        "evals": _get_eval_metrics(),
        "alerts": merged_alerts,
        "positions": [asdict(p) for p in positions],
        "snapshots": [asdict(sn) for sn in snapshots],
        "latest_snapshot": latest_snap,
    }


@app.get("/api/graph")
def api_graph(
    entity_id: str = Query(..., min_length=1),
    as_of_date: str = Query(default="2026-11-27"),
    max_hops: int = Query(default=2, ge=1, le=3),
    view_mode: str = Query(default="core"),
) -> dict[str, Any]:
    """Return a clean, zero-overlap 4-column hierarchical governance subgraph."""
    _seed_simulation_if_needed(force=False)
    try:
        as_of = date.fromisoformat(as_of_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"잘못된 날짜 형식: {as_of_date}") from exc

    repo = LocalFileRepository(_state_dir())
    entities, persons, holdings, tenures, events, _, _ = repo.load_gold()
    contracts = repo.load_contracts()
    graph = InMemoryGraphStore()
    graph.sync_all(
        entities, persons, holdings, tenures, events, contracts=contracts,
        supply_contracts=repo.load_supply_contracts(),
        collateral_contracts=repo.load_collateral_contracts(),
    )

    if entity_id not in graph.entities:
        raise HTTPException(status_code=404, detail=f"엔티티를 찾을 수 없습니다: {entity_id}")

    focus_ent = graph.entities[entity_id]
    exposures = graph.query_multihop_exposure(entity_id, as_of_date=as_of, max_hops=max_hops, min_stake_pct=5.0)

    # 기준일(as_of)에 유효한 지분 관계만 추려 (holder, target)별 최대 지분율 1건으로 정리
    active_by_pair: dict[tuple[str, str], Any] = {}
    for h in holdings:
        if h.stake_pct < 5.0:
            continue
        if not (h.valid_from <= as_of and (h.valid_to is None or h.valid_to >= as_of)):
            continue
        pair = (h.holder_entity_id, h.target_entity_id)
        if pair not in active_by_pair or h.stake_pct > active_by_pair[pair].stake_pct:
            active_by_pair[pair] = h

    # 1) Column 0: 기준 기업의 지분을 들고 있는 주주/모회사
    incoming = [h for (u, v), h in active_by_pair.items() if v == entity_id and u in graph.entities]
    # 2) Column 2: 기준 기업이 지분을 출자한 자회사/비상장 연결고리
    outgoing = [h for (u, v), h in active_by_pair.items() if u == entity_id and v in graph.entities]
    total_direct_raw = len(incoming) + len(outgoing)

    # 어떤 비상장/자회사가 2단계 상장사로 이어지는지(다리 역할) 사전 계산
    bridge_targets: dict[str, list[Any]] = {}
    for h in outgoing:
        mid = h.target_entity_id
        for (u2, v2), h2 in active_by_pair.items():
            if u2 == mid and v2 != entity_id and v2 in graph.entities and graph.entities[v2].stock_code:
                bridge_targets.setdefault(mid, []).append(h2)

    lim_in = 7 if view_mode == "core" else 12
    lim_out = 9 if view_mode == "core" else 16
    lim_hop2 = 7 if view_mode == "core" else 12

    def _rank_in(h: Any) -> tuple[int, float]:
        ent = graph.entities[h.holder_entity_id]
        return (0 if ent.stock_code else 1, -h.stake_pct)

    def _rank_out(h: Any) -> tuple[int, int, float]:
        ent = graph.entities[h.target_entity_id]
        is_listed = 0 if ent.stock_code else 1
        is_bridge = 0 if h.target_entity_id in bridge_targets else 1
        return (is_listed, is_bridge, -h.stake_pct)

    top_in = sorted(incoming, key=_rank_in)[:lim_in]
    top_out = sorted(outgoing, key=_rank_out)[:lim_out]

    nodes_map: dict[str, dict[str, Any]] = {}
    edges: list[dict[str, Any]] = []

    def _add_node(eid: str, col: int, role_label: str, reason: str = "") -> None:
        if eid in nodes_map:
            return
        ent = graph.entities[eid]
        nodes_map[eid] = {
            "id": ent.entity_id,
            "label": ent.entity_name,
            "type": ent.entity_type,
            "is_listed": bool(ent.stock_code),
            "stock_code": ent.stock_code or "",
            "induty_code": ent.induty_code or "",
            "industry_name": ent.industry_name or "",
            "column": col,
            "role_label": role_label,
            "is_focus": eid == entity_id,
            "detail": reason,
        }

    focus_sector_txt = f" · 업종: {focus_ent.industry_name}({focus_ent.induty_code})" if focus_ent.industry_name else ""
    _add_node(
        entity_id,
        1,
        "현재 기준 기업",
        f"종목코드 {focus_ent.stock_code or '비상장'}{focus_sector_txt} · 직접 연결 지분 총 {total_direct_raw}건 중 핵심 관계 표시",
    )

    for h in top_in:
        u = graph.entities[h.holder_entity_id]
        desc = f"{u.entity_name}이(가) {focus_ent.entity_name} 지분 {h.stake_pct:.1f}% 보유 (공시 {h.rcept_no}, 기준일 {h.valid_from}, 매칭 {h.match_stage})"
        _add_node(h.holder_entity_id, 0, "주주 / 모회사", desc)
        edges.append(
            {
                "id": h.holding_id,
                "source": h.holder_entity_id,
                "target": entity_id,
                "label": f"{h.stake_pct:.1f}%",
                "kind": "EQUITY",
                "rcept_no": h.rcept_no,
                "valid_from": h.valid_from.isoformat(),
                "match_stage": h.match_stage,
                "desc": desc,
            }
        )

    for h in top_out:
        v = graph.entities[h.target_entity_id]
        role = "상장 자회사" if v.stock_code else ("비상장 연결고리" if v.entity_type == "UnlistedEntity" else "비상장 출자법인")
        desc = f"{focus_ent.entity_name}이(가) {v.entity_name} 지분 {h.stake_pct:.1f}% 출자 (공시 {h.rcept_no}, 기준일 {h.valid_from}, 매칭 {h.match_stage})"
        _add_node(h.target_entity_id, 2, role, desc)
        edges.append(
            {
                "id": h.holding_id,
                "source": entity_id,
                "target": h.target_entity_id,
                "label": f"{h.stake_pct:.1f}%",
                "kind": "EQUITY",
                "rcept_no": h.rcept_no,
                "valid_from": h.valid_from.isoformat(),
                "match_stage": h.match_stage,
                "desc": desc,
            }
        )

    # 3) Column 3: 2단계 연결 상장사 (자회사/비상장고리를 거쳐 닿는 손자 상장사) + 핵심 겸직 임원
    hop2_added = 0
    if max_hops >= 2:
        for h in top_out:
            for h2 in sorted(bridge_targets.get(h.target_entity_id, []), key=lambda x: -x.stake_pct):
                if hop2_added >= lim_hop2 or h2.target_entity_id in nodes_map:
                    continue
                mid = graph.entities[h.target_entity_id]
                dst = graph.entities[h2.target_entity_id]
                desc = f"{mid.entity_name}을(를) 거쳐 연결된 2단계 상장사 (지분 {h2.stake_pct:.1f}%, 공시 {h2.rcept_no})"
                _add_node(h2.target_entity_id, 3, "2단계 상장 계열사", desc)
                edges.append(
                    {
                        "id": h2.holding_id,
                        "source": h.target_entity_id,
                        "target": h2.target_entity_id,
                        "label": f"{h2.stake_pct:.1f}%",
                        "kind": "EQUITY",
                        "rcept_no": h2.rcept_no,
                        "valid_from": h2.valid_from.isoformat(),
                        "match_stage": h2.match_stage,
                        "desc": desc,
                    }
                )
                hop2_added += 1

    # 기준 기업과 임원을 공유하는 상장 계열사 최대 3개 추가
    exec_by_person: dict[str, set[str]] = {}
    for t in tenures:
        if t.valid_from <= as_of and (t.valid_to is None or t.valid_to >= as_of):
            exec_by_person.setdefault(t.person_key, set()).add(t.entity_id)

    exec_added = 0
    for pkey, eids in exec_by_person.items():
        if entity_id not in eids or len(eids) < 2 or exec_added >= 3:
            continue
        for other_id in sorted(eids):
            if other_id == entity_id or other_id not in graph.entities:
                continue
            other_ent = graph.entities[other_id]
            if not other_ent.stock_code:
                continue
            masked = graph.persons[pkey].masked_name if pkey in graph.persons else "임원"
            if other_id not in nodes_map:
                desc = f"임원 {masked}(비식별 ID)가 {focus_ent.entity_name}과(와) {other_ent.entity_name}에 동시 재임 중"
                _add_node(other_id, 3, "임원 겸직 상장사", desc)
            edges.append(
                {
                    "id": f"EX-{pkey[:6]}-{other_id}",
                    "source": entity_id,
                    "target": other_id,
                    "label": f"겸직({masked})",
                    "kind": "EXEC",
                    "rcept_no": "",
                    "valid_from": as_of.isoformat(),
                    "match_stage": "EXACT",
                    "desc": f"임원 {masked} 동시 겸직으로 연결됨",
                }
            )
            exec_added += 1
            if exec_added >= 3:
                break

    # 채무보증·금전대여 계약 간선 추가 (확정 OK 우선, NEEDS_REVIEW는 [검수필요] 표기해 구분)
    active_contracts = [
        c
        for c in contracts
        if is_contract_active(c, as_of, require_verified=False)
        and (c.provider_entity_id == entity_id or c.counterparty_entity_id == entity_id)
        and c.provider_entity_id != c.counterparty_entity_id
    ]
    # (contract_type, provider, counterparty)당 대표 계약 1건(확정 OK 우선, 동률 시 최대 금액)만 표시
    best_by_key: dict[tuple[str, str, str], Any] = {}
    for c in active_contracts:
        k = (c.contract_type, c.provider_entity_id, c.counterparty_entity_id)
        prev = best_by_key.get(k)
        c_rank = (1 if c.parse_status == "OK" else 0, c.amount_krw or 0)
        p_rank = (1 if prev.parse_status == "OK" else 0, prev.amount_krw or 0) if prev else (-1, -1)
        if prev is None or c_rank > p_rank:
            best_by_key[k] = c
    top_contracts = sorted(
        best_by_key.values(), key=lambda x: (0 if x.parse_status == "OK" else 1, -(x.amount_krw or 0))
    )[:8]

    for c in top_contracts:
        is_guar = c.contract_type == "DEBT_GUARANTEE"
        kind_kr = "채무보증" if is_guar else "금전대여"
        review_tag = "[검수필요] " if c.parse_status != "OK" else ""
        amt_txt = f"{c.amount_krw / 100_000_000:,.0f}억" if c.amount_krw else "금액미기재"
        eq_txt = f" (자기자본 {c.equity_ratio_pct:.1f}%)" if c.equity_ratio_pct is not None else ""
        cred_txt = f" · 채권자: {c.creditor_name}" if c.creditor_name else ""
        period_txt = f"{c.valid_from}~{c.valid_to or '진행중'}"
        if c.provider_entity_id == entity_id and c.counterparty_entity_id in graph.entities:
            cp = graph.entities[c.counterparty_entity_id]
            desc = (
                f"{review_tag}{focus_ent.entity_name}이(가) {cp.entity_name}에 {kind_kr} {amt_txt}{eq_txt}{cred_txt} "
                f"(기간 {period_txt}, 공시공개 {c.disclosed_from}, 상태 {c.parse_status}, 공시 {c.rcept_no})"
            )
            _add_node(c.counterparty_entity_id, 2, f"{review_tag}{kind_kr} 대상", desc)
            edges.append(
                {
                    "id": c.contract_id,
                    "source": entity_id,
                    "target": c.counterparty_entity_id,
                    "label": f"{review_tag}{kind_kr} {amt_txt}",
                    "kind": c.contract_type,
                    "parse_status": c.parse_status,
                    "rcept_no": c.rcept_no,
                    "valid_from": c.valid_from.isoformat(),
                    "match_stage": c.match_stage,
                    "desc": desc,
                }
            )
        elif c.counterparty_entity_id == entity_id and c.provider_entity_id in graph.entities:
            prov = graph.entities[c.provider_entity_id]
            desc = (
                f"{review_tag}{prov.entity_name}이(가) {focus_ent.entity_name}에 {kind_kr} {amt_txt}{eq_txt}{cred_txt} "
                f"(기간 {period_txt}, 공시공개 {c.disclosed_from}, 상태 {c.parse_status}, 공시 {c.rcept_no})"
            )
            _add_node(c.provider_entity_id, 0, f"{review_tag}{kind_kr} 제공자", desc)
            edges.append(
                {
                    "id": c.contract_id,
                    "source": c.provider_entity_id,
                    "target": entity_id,
                    "label": f"{review_tag}{kind_kr} {amt_txt}",
                    "kind": c.contract_type,
                    "parse_status": c.parse_status,
                    "rcept_no": c.rcept_no,
                    "valid_from": c.valid_from.isoformat(),
                    "match_stage": c.match_stage,
                    "desc": desc,
                }
            )

    supply_matches = graph.query_supply_contracts(entity_id, as_of)
    document_limit = 8 if view_mode == "core" else 16
    supply_matches.sort(key=lambda contract: (contract.disclosed_from, contract.rcept_no), reverse=True)
    for contract in supply_matches[:document_limit]:
        supplier_id = contract.supplier.entity_id
        buyer_id = contract.buyer.entity_id
        if supplier_id == entity_id:
            _add_node(buyer_id, 2, "구매사")
        else:
            _add_node(supplier_id, 0, "공급사")
        amount = f"{contract.amount_krw / 100_000_000:,.1f}억" if contract.amount_krw is not None else ""
        edges.append({
            "id": f"SUPPLY-{contract.rcept_no}",
            "source": supplier_id,
            "target": buyer_id,
            "label": f"공급계약 {amount}".strip(),
            "kind": "SUPPLY",
            "rcept_no": contract.rcept_no,
            "valid_from": contract.valid_from.isoformat(),
            "valid_to": contract.valid_to.isoformat() if contract.valid_to else None,
            "disclosed_from": contract.disclosed_from.isoformat(),
            "item": contract.item,
            "match_stage": contract.match_stage,
        })

    collateral_matches = graph.query_collateral_contracts(entity_id, as_of)
    collateral_matches.sort(key=lambda contract: (contract.disclosed_from, contract.rcept_no), reverse=True)
    for contract in collateral_matches[:document_limit]:
        provider_id = contract.provider_entity_id
        debtor_id = contract.counterparty_entity_id
        if provider_id == entity_id:
            _add_node(debtor_id, 2, "채무자")
        else:
            _add_node(provider_id, 0, "담보 제공자")
        shown_amount = contract.amount_krw if contract.amount_krw is not None else contract.collateral_limit_krw
        amount = f"{shown_amount / 100_000_000:,.1f}억" if shown_amount is not None else ""
        edges.append({
            "id": contract.contract_id,
            "source": provider_id,
            "target": debtor_id,
            "label": f"담보제공 {amount}".strip(),
            "kind": "COLLATERAL",
            "rcept_no": contract.rcept_no,
            "amount_label": contract.amount_label,
            "amount_krw": contract.amount_krw,
            "collateral_limit_krw": contract.collateral_limit_krw,
            "valid_from": contract.starts_on.isoformat() if contract.starts_on else None,
            "valid_to": contract.valid_to.isoformat() if contract.valid_to else None,
            "period_text": contract.period_text,
            "disclosed_from": contract.disclosed_from.isoformat(),
            "asset": contract.asset,
            "creditor_name": contract.creditor_name,
            "match_stage": contract.match_stage,
        })

    # 동일 업종(induty_code 앞 2자리) 상장사 비교 목록
    same_industry_peers: list[dict[str, Any]] = []
    if focus_ent.induty_code:
        prefix2 = focus_ent.induty_code[:2]
        for ent in graph.entities.values():
            if (
                ent.entity_id != entity_id
                and ent.entity_type == "Company"
                and ent.stock_code
                and ent.induty_code
                and ent.induty_code[:2] == prefix2
            ):
                same_industry_peers.append(
                    {
                        "entity_id": ent.entity_id,
                        "entity_name": ent.entity_name,
                        "stock_code": ent.stock_code,
                        "induty_code": ent.induty_code,
                        "industry_name": ent.industry_name or "",
                    }
                )
        same_industry_peers = same_industry_peers[:8]

    # 노출 경로 목록은 상장사 우선·최단 홉 순으로 최대 12개만 깔끔하게 반환
    listed_exposures = [e for e in exposures if graph.entities.get(e.target_entity_id) and graph.entities[e.target_entity_id].stock_code]
    display_exposures = (listed_exposures or exposures)[:12]

    return {
        "focus_entity_id": entity_id,
        "focus_entity_name": focus_ent.entity_name,
        "focus_induty_code": focus_ent.induty_code or "",
        "focus_industry_name": focus_ent.industry_name or "",
        "same_industry_peers": same_industry_peers,
        "as_of_date": as_of.isoformat(),
        "view_mode": view_mode,
        "total_raw_connections": total_direct_raw,
        "active_credit_contracts": len(top_contracts),
        "active_supply_contracts": len(supply_matches),
        "active_collateral_contracts": len(collateral_matches),
        "displayed_nodes": len(nodes_map),
        "nodes": list(nodes_map.values()),
        "edges": edges,
        "exposures": [asdict(e) for e in display_exposures],
    }


@app.post("/api/approve")
def api_approve(req: ApproveRequest, request: Request) -> dict[str, Any]:
    _require_admin_if_remote(request)
    s = load_settings(persist_salt=False)
    return submit_cli_approval(s, req.signal_id, req.decision, reason=req.reason)


@app.get("/api/screener")
def api_screener(as_of_date: str | None = Query(default=None)) -> dict[str, Any]:
    """KOSPI 50 온톨로지 인텔리전스 스크리너(PIT 시세·재무·업종/계열사 모멘텀·수주·보증·연결이벤트)."""
    _seed_simulation_if_needed(force=False)
    try:
        data = _get_monthly_data()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"시세·온톨로지 데이터 로드 실패: {exc}") from exc
    as_of = _resolve_as_of(data, as_of_date)
    return _get_screener_cached(data, as_of)


@app.get("/api/company/{entity_id}/dossier")
def api_company_dossier(entity_id: str, as_of_date: str | None = Query(default=None)) -> dict[str, Any]:
    """단일 기업의 PIT 재무·추세·수주·외부/종속 보증·연결이벤트 도시에."""
    _seed_simulation_if_needed(force=False)
    try:
        data = _get_monthly_data()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"데이터 로드 실패: {exc}") from exc
    as_of = _resolve_as_of(data, as_of_date)
    if entity_id in data.universe:
        scr = _get_screener_cached(data, as_of)
        row = next((r for r in scr["stocks"] if r["entity_id"] == entity_id), None)
        if row is not None:
            return {"available": True, "as_of": scr["as_of"], "benchmark_context": scr["benchmark_context"], **row}
    dossier = build_company_dossier(data, entity_id, as_of)
    if dossier is None:
        return {"entity_id": entity_id, "as_of": as_of.isoformat(), "available": False}
    return {"available": True, **dossier}


@app.post("/api/recommend")
def api_recommend(req: RecommendRequest, request: Request) -> dict[str, Any]:
    """2단계(Base Top-10 → Ontology 그래프 리랭킹) 실전 포트폴리오 추천 실행."""
    if req.live:
        _require_admin_if_remote(request)
    _seed_simulation_if_needed(force=False)
    try:
        data = _get_monthly_data()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"데이터 로드 실패: {exc}") from exc
    as_of = _resolve_as_of(data, req.as_of_date)
    if req.live and not _LIVE_RECOMMEND_LOCK.acquire(blocking=False):
        raise HTTPException(status_code=429, detail="이미 실시간 AI 추천이 진행 중입니다. 완료 후 다시 시도하세요.")
    try:
        rec = run_recommendation(
            data, as_of,
            capital_krw=req.capital_krw,
            target_cash_pct=req.target_cash_pct,
            pick_count=req.pick_count,
            live=req.live,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc
    finally:
        if req.live:
            _LIVE_RECOMMEND_LOCK.release()
    rec["markdown"] = render_recommendation_markdown(rec)
    return rec


@app.get("/api/simulations")
def api_simulations(sim_id: str | None = Query(default=None)) -> dict[str, Any]:
    """저장된 워크포워드 시뮬레이션 목록 및 선택된 실험의 상세 데이터."""
    root = _data_root()
    catalog = discover_simulations(root)
    if not catalog:
        return {"catalog": [], "selected": None}
    target_id = sim_id or catalog[0]["sim_id"]
    detail = load_simulation_detail(root, target_id)
    if detail is None:
        raise HTTPException(status_code=404, detail=f"시뮬레이션을 찾을 수 없습니다: {target_id}")
    return {"catalog": catalog, "selected": detail}


@app.get("/api/simulations/{sim_id}/csv/{arm}")
def api_simulation_csv(sim_id: str, arm: str) -> Response:
    """엑셀 호환 UTF-8 BOM 거래내역 CSV 다운로드."""
    raw = export_simulation_csv_bytes(_data_root(), sim_id, arm)
    if raw is None:
        raise HTTPException(status_code=404, detail="CSV를 생성할 수 없습니다.")
    safe_id = Path(sim_id).name
    return Response(
        content=raw,
        media_type="text/csv; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="{safe_id}_{arm}_trades.csv"'},
    )
