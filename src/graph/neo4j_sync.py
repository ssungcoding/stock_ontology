from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import date
from typing import Any

from ontology.validator import (
    CollateralContractNode,
    CreditContractNode,
    DisclosureEventNode,
    EntityNode,
    EquityHoldingNode,
    ExecutiveTenureEdge,
    PersonNode,
    SupplyContractNode,
    generate_cypher_constraints,
)

MATCH_RANK = {
    "OFFICIAL_ID": 5,
    "EXACT": 4,
    "NORMALIZED": 3,
    "CROSS_ALIAS": 2,
    "MANUAL_REVIEW": 1,
    "UNLISTED_FALLBACK": 0,
}


@dataclass(frozen=True)
class ExposurePath:
    source_entity_id: str
    target_entity_id: str
    target_name: str
    hops: int
    path_str: str
    min_stake_pct: float | None
    evidence_rcept_nos: tuple[str, ...]
    match_stage: str
    latest_valid_from: date
    via_unlisted: bool


def _is_active(valid_from: date, valid_to: date | None, as_of: date) -> bool:
    return valid_from <= as_of and (valid_to is None or valid_to >= as_of)


def is_contract_active(c: CreditContractNode, as_of: date, require_verified: bool = True) -> bool:
    """이중시점 필터: 기준일에 시장에 이미 공시됐고(disclosed) 계약 효력도 유효한(valid) 확정 계약만 True."""
    if c.match_stage == "MANUAL_REVIEW" or (require_verified and c.parse_status != "OK"):
        return False
    return _is_active(c.disclosed_from, c.disclosed_to, as_of) and _is_active(
        c.valid_from, c.valid_to, as_of
    )


def _format_contract_edge_label(c: CreditContractNode) -> str:
    kind_kr = "채무보증" if c.contract_type == "DEBT_GUARANTEE" else "금전대여"
    parts: list[str] = []
    if c.amount_krw is not None and c.amount_krw > 0:
        eok = c.amount_krw / 100_000_000
        parts.append(f"{eok:,.0f}억" if eok >= 10 else f"{eok:.1f}억")
    if c.equity_ratio_pct is not None:
        parts.append(f"자본대비 {c.equity_ratio_pct:.1f}%")
    return f"{kind_kr}({'·'.join(parts)})" if parts else kind_kr


class InMemoryGraphStore:
    """shortcut: in-memory LPG mirror for unit tests and offline runs; swap to Neo4jGraphStore with live Docker."""

    def __init__(self) -> None:
        self.entities: dict[str, EntityNode] = {}
        self.persons: dict[str, PersonNode] = {}
        self.holdings: dict[str, EquityHoldingNode] = {}
        self.exec_tenures: list[ExecutiveTenureEdge] = []
        self.events: dict[str, DisclosureEventNode] = {}
        self.contracts: dict[str, CreditContractNode] = {}
        self.supply_contracts: list[SupplyContractNode] = []
        self.collateral_contracts: list[CollateralContractNode] = []

    def sync_all(
        self,
        entities: list[EntityNode],
        persons: list[PersonNode],
        holdings: list[EquityHoldingNode],
        exec_tenures: list[ExecutiveTenureEdge],
        events: list[DisclosureEventNode],
        contracts: list[CreditContractNode] | None = None,
        supply_contracts: list[SupplyContractNode] | None = None,
        collateral_contracts: list[CollateralContractNode] | None = None,
    ) -> None:
        for e in entities:
            self.entities[e.entity_id] = e
        for p in persons:
            self.persons[p.person_key] = p
        for h in holdings:
            self.holdings[h.holding_id] = h
        self.exec_tenures = list(exec_tenures)
        for ev in events:
            self.events[ev.rcept_no] = ev
        if contracts is not None:
            for c in contracts:
                self.contracts[c.contract_id] = c
        if supply_contracts is not None:
            self.supply_contracts = supply_contracts
            for contract in supply_contracts:
                self.entities.setdefault(contract.supplier.entity_id, contract.supplier)
                self.entities.setdefault(contract.buyer.entity_id, contract.buyer)
        if collateral_contracts is not None:
            self.collateral_contracts = collateral_contracts
            for contract in collateral_contracts:
                self.entities.setdefault(contract.provider.entity_id, contract.provider)
                self.entities.setdefault(contract.debtor.entity_id, contract.debtor)

    def query_supply_contracts(self, entity_id: str, as_of: date) -> list[SupplyContractNode]:
        return [
            contract for contract in self.supply_contracts
            if entity_id in (contract.supplier.entity_id, contract.buyer.entity_id) and contract.active_on(as_of)
        ]

    def query_collateral_contracts(self, entity_id: str, as_of: date) -> list[CollateralContractNode]:
        return [
            contract for contract in self.collateral_contracts
            if entity_id in (contract.provider_entity_id, contract.counterparty_entity_id)
            and is_contract_active(contract, as_of)
        ]

    def query_multihop_exposure(
        self,
        source_entity_id: str,
        as_of_date: date,
        max_hops: int = 3,
        min_stake_pct: float = 5.0,
        include_contracts: bool = True,
    ) -> list[ExposurePath]:
        if source_entity_id not in self.entities:
            return []

        # 인접 리스트 구성: (u, v)당 대표 간선 1개만 유지하되, 지분+계약 병합 시 두 공시번호를 모두 보존
        edge_map: dict[tuple[str, str], tuple[str, str, float | None, tuple[str, ...], str, date]] = {}

        def _put_edge(
            u: str,
            v: str,
            lbl: str,
            stake: float | None,
            rcept: str,
            stage: str,
            vf: date,
            is_credit: bool = False,
        ) -> None:
            cur_e = edge_map.get((u, v))
            if cur_e is None:
                edge_map[(u, v)] = (v, lbl, stake, (rcept,), stage, vf)
                return
            if is_credit:
                # 지분 간선이 이미 있어도 보증·대여 금액 라벨과 계약 공시번호를 모두 병기
                merged_rcepts = tuple(dict.fromkeys((*cur_e[3], rcept)))
                merged_stage = stage if MATCH_RANK[stage] < MATCH_RANK[cur_e[4]] else cur_e[4]
                if "채무보증" not in cur_e[1] and "금전대여" not in cur_e[1]:
                    edge_map[(u, v)] = (
                        v,
                        f"{cur_e[1]}+{lbl}",
                        cur_e[2],
                        merged_rcepts,
                        merged_stage,
                        max(cur_e[5], vf),
                    )
                return
            cur_stake = cur_e[2]
            if stake is not None and (cur_stake is None or stake > cur_stake):
                edge_map[(u, v)] = (v, lbl, stake, (rcept,), stage, vf)

        for h in self.holdings.values():
            if (h.match_stage == "MANUAL_REVIEW" or h.stake_pct < min_stake_pct
                    or not _is_active(h.valid_from, h.valid_to, as_of_date)):
                continue
            _put_edge(
                h.holder_entity_id,
                h.target_entity_id,
                f"지분({h.stake_pct:.1f}%)",
                h.stake_pct,
                h.rcept_no,
                h.match_stage,
                h.valid_from,
            )
            _put_edge(
                h.target_entity_id,
                h.holder_entity_id,
                f"피출자({h.stake_pct:.1f}%)",
                h.stake_pct,
                h.rcept_no,
                h.match_stage,
                h.valid_from,
            )

        # 동일 시점에 겸직 중인 임원(Person)으로 연결된 회사 간 1홉 간선 추가 (entity별 중복 제거)
        by_person: dict[str, dict[str, ExecutiveTenureEdge]] = {}
        for t in self.exec_tenures:
            if _is_active(t.valid_from, t.valid_to, as_of_date):
                pmap = by_person.setdefault(t.person_key, {})
                prev = pmap.get(t.entity_id)
                if prev is None or t.valid_from > prev.valid_from:
                    pmap[t.entity_id] = t
        for person_key, ent_map in by_person.items():
            if len(ent_map) < 2:
                continue
            tenures = list(ent_map.values())
            masked = self.persons[person_key].masked_name if person_key in self.persons else "임원"
            for i in range(len(tenures)):
                for j in range(i + 1, len(tenures)):
                    a, b = tenures[i], tenures[j]
                    vf = max(a.valid_from, b.valid_from)
                    _put_edge(a.entity_id, b.entity_id, f"임원겸직({masked})", None, b.rcept_no, "EXACT", vf)
                    _put_edge(b.entity_id, a.entity_id, f"임원겸직({masked})", None, a.rcept_no, "EXACT", vf)

        # 채무보증·금전대여 단방향 리스크 전이 간선 추가: 채무자/차입자 → 보증인/대여자 (역방향 전이 금지)
        if include_contracts and self.contracts:
            # 동일 (채무자, 보증인) 쌍에 여러 계약이 있으면 보증/대여 금액이 가장 큰 유효 계약을 대표로 연결
            best_credit: dict[tuple[str, str], CreditContractNode] = {}
            for c in self.contracts.values():
                if not is_contract_active(c, as_of_date):
                    continue
                if c.counterparty_entity_id == c.provider_entity_id:
                    continue
                pair = (c.counterparty_entity_id, c.provider_entity_id)
                prev = best_credit.get(pair)
                if prev is None or (c.amount_krw or 0) > (prev.amount_krw or 0):
                    best_credit[pair] = c
            for (debtor_id, provider_id), c in best_credit.items():
                _put_edge(
                    debtor_id,
                    provider_id,
                    _format_contract_edge_label(c),
                    None,
                    c.rcept_no,
                    c.match_stage,
                    c.disclosed_from,
                    is_credit=True,
                )

        adj: dict[str, list[tuple[str, str, float | None, tuple[str, ...], str, date]]] = {}
        for (u, _), edge_tuple in edge_map.items():
            adj.setdefault(u, []).append(edge_tuple)

        results: dict[str, ExposurePath] = {}
        src_name = self.entities[source_entity_id].entity_name
        # queue item: (cur_id, hops, path_labels, stakes, rcepts, worst_stage, max_vf, via_unlisted)
        q: deque[tuple[str, int, list[str], list[float], list[str], str, date, bool]] = deque(
            [(source_entity_id, 0, [src_name], [], [], "EXACT", date.min, False)]
        )
        visited_best_hop: dict[str, int] = {source_entity_id: 0}

        while q:
            cur, hops, labels, stakes, rcepts, worst_stage, max_vf, via_unlisted = q.popleft()
            if hops >= max_hops:
                continue
            for nxt, edge_lbl, stake, edge_rcepts, stage, vf in adj.get(cur, []):
                nxt_ent = self.entities.get(nxt)
                if nxt_ent is None:
                    continue
                nxt_hops = hops + 1
                if nxt in visited_best_hop and visited_best_hop[nxt] <= nxt_hops:
                    continue
                visited_best_hop[nxt] = nxt_hops

                nxt_labels = labels + [f"-[{edge_lbl}]->", nxt_ent.entity_name]
                nxt_stakes = stakes + ([stake] if stake is not None else [])
                nxt_rcepts = rcepts + list(edge_rcepts)
                nxt_stage = stage if MATCH_RANK[stage] < MATCH_RANK[worst_stage] else worst_stage
                nxt_vf = max(max_vf, vf)
                nxt_via_unlisted = via_unlisted or (nxt_ent.entity_type == "UnlistedEntity")

                # 최종 노출 대상은 상장/공식 법인(Company)만 리포트하고 UnlistedEntity는 중간 다리로 통과
                if nxt_ent.entity_type == "Company" and nxt != source_entity_id and nxt not in results:
                    results[nxt] = ExposurePath(
                        source_entity_id=source_entity_id,
                        target_entity_id=nxt,
                        target_name=nxt_ent.entity_name,
                        hops=nxt_hops,
                        path_str=" ".join(nxt_labels),
                        min_stake_pct=min(nxt_stakes) if nxt_stakes else None,
                        evidence_rcept_nos=tuple(dict.fromkeys(nxt_rcepts)),
                        match_stage=nxt_stage,
                        latest_valid_from=nxt_vf,
                        via_unlisted=via_unlisted,
                    )

                q.append(
                    (nxt, nxt_hops, nxt_labels, nxt_stakes, nxt_rcepts, nxt_stage, nxt_vf, nxt_via_unlisted)
                )

        return sorted(results.values(), key=lambda r: (r.hops, r.target_entity_id))


class Neo4jGraphStore:
    """실제 Neo4j Community Bolt 적재 및 시점 필터 멀티홉 조회기."""

    def __init__(self, uri: str, user: str, password: str) -> None:
        try:
            from neo4j import GraphDatabase
        except ImportError as exc:
            raise RuntimeError("neo4j 드라이버가 없습니다. `pip install neo4j` 후 실행하세요.") from exc
        self._driver = GraphDatabase.driver(uri, auth=(user, password))

    def close(self) -> None:
        self._driver.close()

    def ensure_constraints(self) -> None:
        with self._driver.session() as session:
            for stmt in generate_cypher_constraints():
                session.run(stmt)

    def sync_all(
        self,
        entities: list[EntityNode],
        persons: list[PersonNode],
        holdings: list[EquityHoldingNode],
        exec_tenures: list[ExecutiveTenureEdge],
        events: list[DisclosureEventNode],
        contracts: list[CreditContractNode] | None = None,
        supply_contracts: list[SupplyContractNode] | None = None,
        collateral_contracts: list[CollateralContractNode] | None = None,
    ) -> None:
        self.ensure_constraints()
        entity_map = {entity.entity_id: entity for entity in entities}
        for contract in supply_contracts or []:
            entity_map.setdefault(contract.supplier.entity_id, contract.supplier)
            entity_map.setdefault(contract.buyer.entity_id, contract.buyer)
        for contract in collateral_contracts or []:
            entity_map.setdefault(contract.provider.entity_id, contract.provider)
            entity_map.setdefault(contract.debtor.entity_id, contract.debtor)
        with self._driver.session() as session:
            for e in entity_map.values():
                session.run(
                    f"MERGE (n:{e.entity_type} {{entity_id: $entity_id}}) "
                    "SET n.entity_name = $entity_name, n.stock_code = $stock_code, "
                    "n.market = $market, n.is_delisted = $is_delisted, "
                    "n.induty_code = $induty_code, n.industry_name = $industry_name",
                    **e.model_dump(),
                )
                if e.entity_type == "Company" and e.induty_code:
                    session.run(
                        "MATCH (n:Company {entity_id: $entity_id}) "
                        "MERGE (s:IndustrySector {induty_code: $induty_code}) "
                        "SET s.industry_name = $industry_name "
                        "MERGE (n)-[:BELONGS_TO_INDUSTRY]->(s)",
                        entity_id=e.entity_id,
                        induty_code=e.induty_code,
                        industry_name=e.industry_name or e.induty_code,
                    )
            for p in persons:
                session.run(
                    "MERGE (p:Person {person_key: $person_key}) SET p.masked_name = $masked_name",
                    **p.model_dump(),
                )
            for h in holdings:
                session.run(
                    "MATCH (src {entity_id: $holder_entity_id}), (dst {entity_id: $target_entity_id}) "
                    "MERGE (eh:EquityHolding {holding_id: $holding_id}) "
                    "SET eh.stake_pct = $stake_pct, eh.relation_type = $relation_type, "
                    "eh.rcept_no = $rcept_no, eh.match_stage = $match_stage, "
                    "eh.valid_from = date($valid_from), "
                    "eh.valid_to = CASE WHEN $valid_to IS NULL THEN NULL ELSE date($valid_to) END "
                    "MERGE (src)-[:HOLDS_EQUITY]->(eh) "
                    "MERGE (eh)-[:TARGETS_ENTITY]->(dst)",
                    **{
                        **h.model_dump(),
                        "valid_from": h.valid_from.isoformat(),
                        "valid_to": h.valid_to.isoformat() if h.valid_to else None,
                    },
                )
            for t in exec_tenures:
                session.run(
                    "MATCH (p:Person {person_key: $person_key}), (c {entity_id: $entity_id}) "
                    "MERGE (p)-[r:SERVES_AS_EXEC {rcept_no: $rcept_no}]->(c) "
                    "SET r.role_title = $role_title, r.valid_from = date($valid_from), "
                    "r.valid_to = CASE WHEN $valid_to IS NULL THEN NULL ELSE date($valid_to) END",
                    **{
                        **t.model_dump(),
                        "valid_from": t.valid_from.isoformat(),
                        "valid_to": t.valid_to.isoformat() if t.valid_to else None,
                    },
                )
            for ev in events:
                session.run(
                    "MATCH (c {entity_id: $entity_id}) "
                    "MERGE (d:DisclosureEvent {rcept_no: $rcept_no}) "
                    "SET d.event_code = $event_code, d.disclosed_date = date($disclosed_date), "
                    "d.report_nm = $report_nm, d.metric_value = $metric_value "
                    "MERGE (c)-[:REPORTED_EVENT]->(d)",
                    **{**ev.model_dump(), "disclosed_date": ev.disclosed_date.isoformat()},
                )
            for c in contracts or []:
                label = "DebtGuarantee" if c.contract_type == "DEBT_GUARANTEE" else "MoneyLoan"
                prov_rel = "GUARANTOR_OF" if c.contract_type == "DEBT_GUARANTEE" else "LENDER_OF"
                cp_rel = "DEBTOR_IN" if c.contract_type == "DEBT_GUARANTEE" else "BORROWER_IN"
                session.run(
                    "MATCH (prov {entity_id: $provider_entity_id}), (cp {entity_id: $counterparty_entity_id}) "
                    f"MERGE (ct:{label} {{contract_id: $contract_id}}) "
                    "SET ct.contract_key = $contract_key, ct.rcept_no = $rcept_no, "
                    "ct.amount_krw = $amount_krw, ct.equity_ratio_pct = $equity_ratio_pct, "
                    "ct.counterparty_relation = $counterparty_relation, "
                    "ct.creditor_name = $creditor_name, ct.match_stage = $match_stage, "
                    "ct.parse_status = $parse_status, "
                    "ct.valid_from = date($valid_from), "
                    "ct.valid_to = CASE WHEN $valid_to IS NULL THEN NULL ELSE date($valid_to) END, "
                    "ct.disclosed_from = date($disclosed_from), "
                    "ct.disclosed_to = CASE WHEN $disclosed_to IS NULL THEN NULL ELSE date($disclosed_to) END "
                    f"MERGE (prov)-[:{prov_rel}]->(ct) "
                    f"MERGE (cp)-[:{cp_rel}]->(ct)",
                    **{
                        **c.model_dump(),
                        "valid_from": c.valid_from.isoformat(),
                        "valid_to": c.valid_to.isoformat() if c.valid_to else None,
                        "disclosed_from": c.disclosed_from.isoformat(),
                        "disclosed_to": c.disclosed_to.isoformat() if c.disclosed_to else None,
                    },
                )

            for contract in supply_contracts or []:
                props = contract.model_dump(mode="json", exclude={"supplier", "buyer"})
                session.run(
                    "MATCH (supplier {entity_id: $supplier_id}), (buyer {entity_id: $buyer_id}) "
                    "MERGE (c:SupplyContract {rcept_no: $rcept_no}) "
                    "SET c = $properties, c.valid_from = date($valid_from), "
                    "c.valid_to = CASE WHEN $valid_to IS NULL THEN NULL ELSE date($valid_to) END, "
                    "c.disclosed_from = date($disclosed_from), "
                    "c.disclosed_to = CASE WHEN $disclosed_to IS NULL THEN NULL ELSE date($disclosed_to) END "
                    "MERGE (supplier)-[:SUPPLIER_OF]->(c) "
                    "MERGE (c)-[:SUPPLIED_TO]->(buyer)",
                    supplier_id=contract.supplier.entity_id,
                    buyer_id=contract.buyer.entity_id,
                    properties=props,
                    **props,
                )

            for contract in collateral_contracts or []:
                props = contract.model_dump(mode="json", exclude={"provider", "debtor"})
                session.run(
                    "MATCH (provider {entity_id: $provider_entity_id}), (debtor {entity_id: $counterparty_entity_id}) "
                    "MERGE (c:CollateralContract {contract_id: $contract_id}) "
                    "SET c = $properties, c.valid_from = date($valid_from), "
                    "c.valid_to = CASE WHEN $valid_to IS NULL THEN NULL ELSE date($valid_to) END, "
                    "c.disclosed_from = date($disclosed_from), "
                    "c.disclosed_to = CASE WHEN $disclosed_to IS NULL THEN NULL ELSE date($disclosed_to) END "
                    "MERGE (provider)-[:COLLATERAL_PROVIDER_OF]->(c) "
                    "MERGE (c)-[:COLLATERAL_DEBTOR]->(debtor)",
                    properties=props,
                    **props,
                )

    def run_readonly_cypher(self, cypher: str, params: dict[str, Any]) -> list[dict[str, Any]]:
        upper = cypher.upper()
        if any(kw in upper for kw in ("CREATE ", "MERGE ", "DELETE ", "SET ", "DROP ")):
            raise ValueError("읽기 전용 Cypher만 허용됩니다.")
        with self._driver.session(default_access_mode="READ") as session:
            return [dict(r) for r in session.run(cypher, **params)]
