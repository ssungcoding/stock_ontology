from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass
from datetime import date
from typing import Any

from ontology.validator import load_ontology_schema
from src.graph.neo4j_sync import ExposurePath, InMemoryGraphStore, Neo4jGraphStore

WRITE_KEYWORD_RE = re.compile(r"\b(CREATE|MERGE|DELETE|DETACH|SET|DROP|REMOVE)\b", re.IGNORECASE)

# 흔한 LLM Cypher 오타 → ontology/schema.yaml 표준 심볼 자동 수리 사전
LABEL_REPAIRS = {
    ":CompanyNode": ":Company",
    ":Corp": ":Company",
    ":Corporation": ":Company",
    ":Unlisted": ":UnlistedEntity",
    ":Executive": ":Person",
    ":Holding": ":EquityHolding",
    ":Event": ":DisclosureEvent",
}
REL_REPAIRS = {
    ":OWNS": ":HOLDS_EQUITY",
    ":HAS_STAKE": ":HOLDS_EQUITY",
    ":INVESTS_IN": ":TARGETS_ENTITY",
    ":WORKS_AT": ":SERVES_AS_EXEC",
    ":EXEC_OF": ":SERVES_AS_EXEC",
    ":FILED": ":REPORTED_EVENT",
}


@dataclass(frozen=True)
class CypherRepairResult:
    cypher: str
    valid: bool
    repaired: bool
    repairs_applied: tuple[str, ...]
    error: str | None = None


def validate_and_repair_cypher(
    cypher: str, schema: dict[str, Any] | None = None
) -> CypherRepairResult:
    """Enforce read-only Cypher, repair schema label/rel typos, and require Point-in-Time filter."""
    schema = schema or load_ontology_schema()
    if WRITE_KEYWORD_RE.search(cypher):
        return CypherRepairResult(
            cypher=cypher,
            valid=False,
            repaired=False,
            repairs_applied=(),
            error="쓰기 키워드가 포함된 Cypher는 읽기 전용 게이트에서 차단됩니다.",
        )

    fixed = cypher
    repairs: list[str] = []

    for wrong, right in LABEL_REPAIRS.items():
        if wrong in fixed:
            fixed = fixed.replace(wrong, right)
            repairs.append(f"label:{wrong}->{right}")

    for wrong, right in REL_REPAIRS.items():
        if wrong in fixed:
            fixed = fixed.replace(wrong, right)
            repairs.append(f"rel:{wrong}->{right}")

    # EquityHolding을 참조하면서 시점 필터($as_of_date)가 빠졌으면 자동 주입
    if ":EquityHolding" in fixed and "as_of_date" not in fixed:
        pit_clause = (
            "eh.valid_from <= date($as_of_date) "
            "AND (eh.valid_to IS NULL OR eh.valid_to >= date($as_of_date))"
        )
        if re.search(r"\bWHERE\b", fixed, re.IGNORECASE):
            fixed = re.sub(r"\bWHERE\b", f"WHERE {pit_clause} AND", fixed, count=1, flags=re.IGNORECASE)
        elif re.search(r"\bRETURN\b", fixed, re.IGNORECASE):
            fixed = re.sub(r"\bRETURN\b", f"WHERE {pit_clause} RETURN", fixed, count=1, flags=re.IGNORECASE)
        repairs.append("pit:injected_as_of_date_filter")

    allowed_labels = set(schema["nodes"].keys())
    used_labels = set(re.findall(r"\([a-zA-Z0-9_]*:([A-Za-z0-9_]+)", fixed))
    unknown_labels = used_labels - allowed_labels
    if unknown_labels:
        return CypherRepairResult(
            cypher=fixed,
            valid=False,
            repaired=bool(repairs),
            repairs_applied=tuple(repairs),
            error=f"온톨로지에 없는 노드 라벨 사용: {sorted(unknown_labels)}",
        )

    return CypherRepairResult(
        cypher=fixed,
        valid=True,
        repaired=bool(repairs),
        repairs_applied=tuple(repairs),
        error=None,
    )


def build_multihop_exposure_cypher(max_hops: int = 3) -> str:
    """Standard read-only Point-in-Time Cypher matching ontology/schema.yaml."""
    return (
        "MATCH path = (src {entity_id: $source_entity_id})"
        f"-[:HOLDS_EQUITY|TARGETS_ENTITY*1..{max_hops * 2}]-(dst:Company) "
        "WHERE dst.entity_id <> $source_entity_id "
        "AND ALL(n IN nodes(path) WHERE NOT n:EquityHolding OR "
        "(n.match_stage <> 'MANUAL_REVIEW' AND n.stake_pct >= $min_stake_pct "
        "AND n.valid_from <= date($as_of_date) "
        "AND (n.valid_to IS NULL OR n.valid_to >= date($as_of_date)))) "
        "RETURN DISTINCT dst.entity_id AS target_entity_id, dst.entity_name AS target_name"
    )


class Neo4jReadOnlyExplorer:
    """Neo4j 공식 MCP(stdio) · Bolt 드라이버 · InMemoryGraphStore 통합 읽기전용 탐색기."""

    def __init__(
        self,
        graph: InMemoryGraphStore | Neo4jGraphStore,
        use_official_mcp: bool = False,
        mcp_command: str = "uvx",
        mcp_args: list[str] | None = None,
    ) -> None:
        self.graph = graph
        self.use_official_mcp = use_official_mcp
        self.mcp_command = mcp_command
        self.mcp_args = mcp_args or ["mcp-neo4j-cypher"]
        self.schema = load_ontology_schema()

    def explore_with_repair(
        self,
        source_entity_id: str,
        as_of_date: date,
        max_hops: int = 3,
        min_stake_pct: float = 5.0,
        candidate_cypher: str | None = None,
    ) -> tuple[list[ExposurePath], int, list[str]]:
        """Validate/repair Cypher up to 2 retries and return (exposures, retries, repair_log)."""
        cypher = candidate_cypher or build_multihop_exposure_cypher(max_hops)
        repair_log: list[str] = []
        retries = 0

        for attempt in range(3):
            res = validate_and_repair_cypher(cypher, self.schema)
            if res.repaired:
                repair_log.extend(res.repairs_applied)
                cypher = res.cypher
            if res.valid:
                break
            retries += 1
            if attempt == 2:
                raise ValueError(f"Cypher 스키마 검증 2회 수리 실패: {res.error}")
            # 1차 수리 실패 시 표준 시점 멀티홉 템플릿으로 스키마 기반 재생성
            cypher = build_multihop_exposure_cypher(max_hops)
            repair_log.append("fallback:canonical_ontology_cypher")

        if isinstance(self.graph, InMemoryGraphStore):
            exposures = self.graph.query_multihop_exposure(
                source_entity_id, as_of_date=as_of_date, max_hops=max_hops, min_stake_pct=min_stake_pct
            )
            return exposures, retries, repair_log

        if self.use_official_mcp:
            # shortcut: 공식 mcp-neo4j-cypher stdio 세션 호출 (mcp 패키지 및 서버 설치 시 활성)
            self._call_official_mcp_readonly(
                cypher,
                {
                    "source_entity_id": source_entity_id,
                    "as_of_date": as_of_date.isoformat(),
                    "min_stake_pct": min_stake_pct,
                },
            )
        rows = self.graph.run_readonly_cypher(
            cypher,
            {
                "source_entity_id": source_entity_id,
                "as_of_date": as_of_date.isoformat(),
                "min_stake_pct": min_stake_pct,
            },
        )
        exposures = [
            ExposurePath(
                source_entity_id=source_entity_id,
                target_entity_id=str(r["target_entity_id"]),
                target_name=str(r.get("target_name", r["target_entity_id"])),
                hops=int(r.get("hops", 1)),
                path_str=str(r.get("path_str", f"{source_entity_id} -> {r['target_entity_id']}")),
                min_stake_pct=r.get("min_stake_pct"),
                evidence_rcept_nos=tuple(r.get("evidence_rcept_nos", ())),
                match_stage=str(r.get("match_stage", "EXACT")),
                latest_valid_from=as_of_date,
                via_unlisted=bool(r.get("via_unlisted", False)),
            )
            for r in rows
        ]
        return exposures, retries, repair_log

    def _call_official_mcp_readonly(self, cypher: str, params: dict[str, Any]) -> Any:
        try:
            from mcp import ClientSession, StdioServerParameters
            from mcp.client.stdio import stdio_client
        except ImportError as exc:
            raise RuntimeError("mcp 패키지가 없습니다. `pip install mcp` 후 USE_NEO4J_MCP=true를 사용하세요.") from exc

        async def _run() -> Any:
            server = StdioServerParameters(command=self.mcp_command, args=self.mcp_args)
            async with stdio_client(server) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    return await session.call_tool(
                        "read_neo4j_cypher", arguments={"query": cypher, "params": params}
                    )

        return asyncio.run(_run())
