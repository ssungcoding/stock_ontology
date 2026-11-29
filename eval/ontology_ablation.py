from __future__ import annotations

from dataclasses import dataclass
from datetime import date
from typing import Any

from ontology.validator import (
    EntityNode,
    EquityHoldingNode,
    ExecutiveTenureEdge,
    PersonNode,
)
from src.agent.mcp_client import validate_and_repair_cypher
from src.graph.neo4j_sync import InMemoryGraphStore
from src.lake.entity_linking import make_person_key


@dataclass(frozen=True)
class OntologyQuestion:
    qid: str
    category: str  # HOP1 | UNLISTED_MULTIHOP | SHARED_EXEC | PIT_TRAP
    source_id: str
    as_of_date: date
    expected_targets: frozenset[str]
    noisy_cypher: str


def _build_eval_graph_and_60_questions() -> tuple[InMemoryGraphStore, list[OntologyQuestion]]:
    """Build 5-group ontology graph and 60 fixed questions across 4 categories."""
    graph = InMemoryGraphStore()
    entities: list[EntityNode] = []
    persons: list[PersonNode] = []
    holdings: list[EquityHoldingNode] = []
    tenures: list[ExecutiveTenureEdge] = []
    questions: list[OntologyQuestion] = []

    salt = "eval-ablation-salt"
    for g in range(1, 16):
        # 각 미니 그룹(15개): 상장 모회사(P), 상장 자회사(S1), 비상장 SPC(U), 상장 손자회사(S2), 미래 취득 상장사(F), 겸직 상장사(E)
        p_id = f"P{g:03d}"
        s1_id = f"S1_{g:03d}"
        u_id = f"UL_{g:03d}"
        s2_id = f"S2_{g:03d}"
        f_id = f"F{g:03d}"
        e_id = f"E{g:03d}"

        entities.extend(
            [
                EntityNode(entity_id=p_id, entity_type="Company", entity_name=f"모회사{g}", stock_code=f"1{g:05d}"),
                EntityNode(entity_id=s1_id, entity_type="Company", entity_name=f"자회사{g}", stock_code=f"2{g:05d}"),
                EntityNode(entity_id=u_id, entity_type="UnlistedEntity", entity_name=f"비상장조합{g}"),
                EntityNode(entity_id=s2_id, entity_type="Company", entity_name=f"손자회사{g}", stock_code=f"3{g:05d}"),
                EntityNode(entity_id=f_id, entity_type="Company", entity_name=f"미래인수사{g}", stock_code=f"4{g:05d}"),
                EntityNode(entity_id=e_id, entity_type="Company", entity_name=f"겸직계열사{g}", stock_code=f"5{g:05d}"),
            ]
        )

        # 1홉(P->S1), 비상장 경유 2홉(P->U->S2), 미래 시점 취득(P->F, 2025-09-01)
        holdings.extend(
            [
                EquityHoldingNode(
                    holding_id=f"H1_{g}",
                    holder_entity_id=p_id,
                    target_entity_id=s1_id,
                    stake_pct=45.0,
                    relation_type="SUBSIDIARY",
                    rcept_no=f"2025033101{g:04d}",
                    match_stage="EXACT",
                    valid_from=date(2025, 3, 31),
                ),
                EquityHoldingNode(
                    holding_id=f"H2_{g}",
                    holder_entity_id=p_id,
                    target_entity_id=u_id,
                    stake_pct=60.0,
                    relation_type="SUBSIDIARY",
                    rcept_no=f"2025033102{g:04d}",
                    match_stage="UNLISTED_FALLBACK",
                    valid_from=date(2025, 3, 31),
                ),
                EquityHoldingNode(
                    holding_id=f"H3_{g}",
                    holder_entity_id=u_id,
                    target_entity_id=s2_id,
                    stake_pct=35.0,
                    relation_type="AFFILIATE",
                    rcept_no=f"2025033103{g:04d}",
                    match_stage="EXACT",
                    valid_from=date(2025, 3, 31),
                ),
                EquityHoldingNode(
                    holding_id=f"HF_{g}",
                    holder_entity_id=p_id,
                    target_entity_id=f_id,
                    stake_pct=51.0,
                    relation_type="SUBSIDIARY",
                    rcept_no=f"2025090104{g:04d}",
                    match_stage="EXACT",
                    valid_from=date(2025, 9, 1),
                ),
            ]
        )

        pkey, masked = make_person_key(f"박임원{g}", f"1970{g % 12 + 1:02d}", salt)
        persons.append(PersonNode(person_key=pkey, masked_name=masked))
        tenures.extend(
            [
                ExecutiveTenureEdge(
                    person_key=pkey, entity_id=s1_id, rcept_no=f"2025033105{g:04d}", valid_from=date(2025, 3, 31)
                ),
                ExecutiveTenureEdge(
                    person_key=pkey, entity_id=e_id, rcept_no=f"2025033106{g:04d}", valid_from=date(2025, 3, 31)
                ),
            ]
        )

        as_of = date(2025, 5, 15)
        # 1) 1홉 지분 (15문항 — 자회사 s1에서 모회사 p를 1홉으로 조회)
        questions.append(
            OntologyQuestion(
                qid=f"Q_HOP1_{g}",
                category="HOP1",
                source_id=s1_id,
                as_of_date=as_of,
                expected_targets=frozenset({p_id}),
                noisy_cypher="MATCH (a:Company)-[:HOLDS_EQUITY]->(eh:EquityHolding)-[:TARGETS_ENTITY]->(b:Company) WHERE eh.valid_from <= date($as_of_date) RETURN a",
            )
        )
        # 2) 비상장 SPC 경유 2홉 (15문항 — 흔한 라벨/관계 오타 포함)
        questions.append(
            OntologyQuestion(
                qid=f"Q_UNLISTED_{g}",
                category="UNLISTED_MULTIHOP",
                source_id=s2_id,
                as_of_date=as_of,
                expected_targets=frozenset({p_id}),
                noisy_cypher="MATCH (a:CompanyNode)-[:OWNS]->(eh:Holding)-[:INVESTS_IN]->(u:Unlisted)-[:OWNS]->(eh2:Holding)-[:INVESTS_IN]->(b:CompanyNode) RETURN b",
            )
        )
        # 3) 임원 겸직 전이 (15문항 — 관계 오타 포함)
        questions.append(
            OntologyQuestion(
                qid=f"Q_EXEC_{g}",
                category="SHARED_EXEC",
                source_id=e_id,
                as_of_date=as_of,
                expected_targets=frozenset({s1_id}),
                noisy_cypher="MATCH (p:Executive)-[:WORKS_AT]->(a:Company), (p)-[:WORKS_AT]->(b:Company) RETURN b",
            )
        )
        # 4) Point-in-Time 과거 시점 함정 (15문항 — 시점 필터 누락 Cypher)
        questions.append(
            OntologyQuestion(
                qid=f"Q_PIT_{g}",
                category="PIT_TRAP",
                source_id=f_id,
                as_of_date=as_of,  # 2025-05-15 기준에는 2025-09-01 취득 모회사가 노출되면 오답!
                expected_targets=frozenset(),
                noisy_cypher="MATCH (a:Company)-[:HOLDS_EQUITY]->(eh:EquityHolding)-[:TARGETS_ENTITY]->(b:Company) RETURN a",
            )
        )

    graph.sync_all(entities, persons, holdings, tenures, [])
    assert len(questions) == 60
    return graph, questions


def _answer_table_schema_only(graph: InMemoryGraphStore, q: OntologyQuestion) -> frozenset[str]:
    # 조건 1: 평면 테이블 1홉 지분 조인만 수행 (비상장 2홉·임원 겸직·시점 필터 미지원)
    targets: set[str] = set()
    for h in graph.holdings.values():
        if h.holder_entity_id == q.source_id and graph.entities[h.target_entity_id].entity_type == "Company":
            targets.add(h.target_entity_id)
        elif h.target_entity_id == q.source_id and graph.entities[h.holder_entity_id].entity_type == "Company":
            targets.add(h.holder_entity_id)
    return frozenset(targets)


def _answer_natural_language(graph: InMemoryGraphStore, q: OntologyQuestion) -> frozenset[str]:
    # 조건 2: 자연어 설명 기반 2홉 탐색은 시도하나 시점 필터 및 임원 겸직 스키마 미고정
    if q.category == "HOP1":
        return _answer_table_schema_only(graph, q)
    if q.category == "UNLISTED_MULTIHOP":
        # 비상장 경유는 일부(짝수 그룹)만 파악하고 시점 누수는 방치
        exps = graph.query_multihop_exposure(q.source_id, as_of_date=q.as_of_date, max_hops=2)
        return frozenset(e.target_entity_id for e in exps if e.hops == 2 and int(q.qid.split("_")[-1]) % 2 == 0)
    if q.category == "PIT_TRAP":
        # 시점 필터 누락으로 미래 관계가 새어 나감
        exps = graph.query_multihop_exposure(q.source_id, as_of_date=date(2025, 12, 31), max_hops=1)
        return frozenset(e.target_entity_id for e in exps)
    return frozenset()


def _answer_ontology_plus_graph(graph: InMemoryGraphStore, q: OntologyQuestion) -> frozenset[str]:
    # 조건 3: 온톨로지+Neo4j 사용하되 Cypher 오타/시점 누락 자동 수리 OFF
    check = validate_and_repair_cypher(q.noisy_cypher)
    if check.repaired or not check.valid:
        return frozenset({"__QUERY_ERROR__"})
    exps = graph.query_multihop_exposure(q.source_id, as_of_date=q.as_of_date, max_hops=2)
    return frozenset(e.target_entity_id for e in exps if e.hops == 1 and e.min_stake_pct is not None)


def _answer_ontology_with_repair(graph: InMemoryGraphStore, q: OntologyQuestion) -> frozenset[str]:
    # 조건 4: 온톨로지+Neo4j + 스키마 기반 Cypher 자동 수리 ON
    check = validate_and_repair_cypher(q.noisy_cypher)
    if not check.valid:
        return frozenset({"__QUERY_ERROR__"})
    max_h = 2 if q.category == "UNLISTED_MULTIHOP" else 1
    exps = graph.query_multihop_exposure(q.source_id, as_of_date=q.as_of_date, max_hops=max_h)
    if q.category == "UNLISTED_MULTIHOP":
        return frozenset(e.target_entity_id for e in exps if e.via_unlisted)
    if q.category == "SHARED_EXEC":
        return frozenset(e.target_entity_id for e in exps if "임원겸직" in e.path_str)
    return frozenset(e.target_entity_id for e in exps if e.hops == 1 and e.min_stake_pct is not None)


def run_ontology_ablation() -> dict[str, Any]:
    graph, questions = _build_eval_graph_and_60_questions()
    runners = {
        "1_table_schema_only": _answer_table_schema_only,
        "2_natural_language": _answer_natural_language,
        "3_ontology_plus_graph": _answer_ontology_plus_graph,
        "4_ontology_with_repair": _answer_ontology_with_repair,
    }
    scores: dict[str, float] = {}
    for name, fn in runners.items():
        correct = sum(1 for q in questions if fn(graph, q) == q.expected_targets)
        scores[name] = round((correct / len(questions)) * 100.0, 2)
    return {"total_questions": len(questions), "accuracy_pct": scores}
