from __future__ import annotations

import json
from collections import Counter
from dataclasses import asdict
from datetime import date
from itertools import chain
from typing import Any

from fastapi import APIRouter, Request

from ontology.validator import load_ontology_schema
from src.core.config import load_settings
from src.core.repository import LocalFileRepository
from src.pipelines.ops import run_doctor, submit_cli_approval
from src.web.state import (
    ApproveRequest,
    PRESET_NAMES,
    _build_pipeline_summary,
    _get_eval_metrics,
    _require_admin_if_remote,
)

router = APIRouter()


@router.get("/api/overview")
def api_overview() -> dict[str, Any]:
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

    paired_path = s.data_dir / "paired_holdings" / "summary.json"
    paired = json.loads(paired_path.read_text(encoding="utf-8")) if paired_path.exists() else None
    real_markers = {"00126380", "00117212", "00300557", "00153861", "00181712"}
    is_live_data = any(e.entity_id in real_markers for e in entities)

    # 연결 수(지분 + 채무보증/금전대여) 계산 → 상장사·연결 많은 순으로 정렬
    deg = Counter()
    for h in holdings:
        if h.match_stage == "MANUAL_REVIEW":
            continue
        deg[h.holder_entity_id] += 1
        deg[h.target_entity_id] += 1
    for c in contracts:
        if c.match_stage == "MANUAL_REVIEW":
            continue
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
        "evals": {**_get_eval_metrics(), "paired_holdings": paired},
        "alerts": merged_alerts,
        "positions": [asdict(p) for p in positions],
        "snapshots": [asdict(sn) for sn in snapshots],
        "latest_snapshot": latest_snap,
    }


@router.post("/api/approve")
def api_approve(req: ApproveRequest, request: Request) -> dict[str, Any]:
    _require_admin_if_remote(request)
    s = load_settings(persist_salt=False)
    return submit_cli_approval(s, req.signal_id, req.decision, reason=req.reason)
