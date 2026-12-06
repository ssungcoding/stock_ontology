from __future__ import annotations

from dataclasses import asdict
from datetime import date
from itertools import chain
from typing import Any

from fastapi import APIRouter, HTTPException, Query

from src.core.repository import LocalFileRepository
from src.graph.neo4j_sync import InMemoryGraphStore, is_contract_active
from src.web import state

router = APIRouter()


@router.get("/api/graph")
def api_graph(
    entity_id: str = Query(..., min_length=1),
    as_of_date: str = Query(default="2026-11-27"),
    max_hops: int = Query(default=2, ge=1, le=3),
    view_mode: str = Query(default="core"),
) -> dict[str, Any]:
    """Return a clean, zero-overlap 4-column hierarchical governance subgraph."""
    state._seed_simulation_if_needed(force=False)
    try:
        as_of = date.fromisoformat(as_of_date)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=f"잘못된 날짜 형식: {as_of_date}") from exc

    repo = LocalFileRepository(state._state_dir())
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
