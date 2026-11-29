from __future__ import annotations

from dataclasses import dataclass, field
from datetime import date
from typing import Any, Callable

from ontology.validator import DisclosureEventNode, render_agent_schema_prompt
from src.agent.factcheck import FactCheckContext, SignalDraft, verify_signal_draft
from src.agent.mcp_client import Neo4jReadOnlyExplorer
from src.graph.neo4j_sync import ExposurePath, InMemoryGraphStore, is_contract_active
from src.paper_trader.hitl import HitlQueue


@dataclass
class AgentState:
    event: DisclosureEventNode
    signal_date: date
    rule_id: str
    horizon: str
    direction: str
    category: str
    candidate_cypher: str | None = None
    schema_prompt: str = ""
    exposures: list[ExposurePath] = field(default_factory=list)
    query_retries: int = 0
    query_repairs: list[str] = field(default_factory=list)
    drafts: list[SignalDraft] = field(default_factory=list)
    verified_drafts: list[SignalDraft] = field(default_factory=list)
    factcheck_retries: int = 0
    factcheck_errors: list[str] = field(default_factory=list)
    halted_safely: bool = False
    priority_scores: dict[str, float] = field(default_factory=dict)
    ops_records: list[dict[str, Any]] = field(default_factory=list)


class OntologySignalAgent:
    """기획서 5장 LangGraph 6노드 에이전트 (식별 → 온톨로지 탐색 → 초안 → 팩트체크 → HITL → 기록)."""

    def __init__(
        self,
        graph: InMemoryGraphStore,
        hitl_queue: HitlQueue,
        semantic_stats: dict[str, tuple[int, float | None]],
        ignore_counts: dict[tuple[str, str], int] | None = None,
        openai_api_key: str = "",
        openai_model: str = "gpt-4o-mini",
        use_llm: bool = False,
        use_official_mcp: bool = False,
        draft_hook: Callable[[SignalDraft, list[str]], SignalDraft] | None = None,
        max_exposures: int = 3,
    ) -> None:
        self.graph = graph
        self.explorer = Neo4jReadOnlyExplorer(graph, use_official_mcp=use_official_mcp)
        self.hitl_queue = hitl_queue
        self.semantic_stats = semantic_stats
        self.ignore_counts = ignore_counts or {}
        self.openai_api_key = openai_api_key
        self.openai_model = openai_model
        self.use_llm = use_llm
        self.draft_hook = draft_hook
        self.max_exposures = max_exposures

    def _node_identify(self, state: AgentState) -> AgentState:
        state.schema_prompt = render_agent_schema_prompt()
        return state

    def _node_explore_ontology(self, state: AgentState) -> AgentState:
        # 온톨로지 스키마 기반 읽기 전용 검증 및 최대 2회 자동 수리
        try:
            exposures, retries, repair_log = self.explorer.explore_with_repair(
                source_entity_id=state.event.entity_id,
                as_of_date=state.signal_date,
                max_hops=3,
                min_stake_pct=5.0,
                candidate_cypher=state.candidate_cypher,
            )
            state.exposures = exposures
            state.query_retries = retries
            state.query_repairs = repair_log
        except Exception:
            state.query_retries = 2
            state.halted_safely = True
        return state

    def _compose_summary(
        self, exp: ExposurePath, state: AgentState, sample_cnt: int, mean_car: float | None
    ) -> str:
        stat_str = (
            f"과거 {sample_cnt}건 평균 20일 CAR {mean_car:+.2f}%"
            if (sample_cnt >= 15 and mean_car is not None)
            else f"표본 {sample_cnt}건(15건 미만으로 통계 생략)"
        )
        base = (
            f"[{state.horizon}/{state.direction}] {exp.target_name} 노출 경보 | "
            f"경로: {exp.path_str} (매칭={exp.match_stage}) | "
            f"원천공시: {state.event.report_nm} ({state.event.rcept_no}) | {stat_str}"
        )
        if not (self.use_llm and self.openai_api_key):
            return base

        try:
            from openai import OpenAI

            client = OpenAI(api_key=self.openai_api_key)
            resp = client.chat.completions.create(
                model=self.openai_model,
                max_completion_tokens=300,
                messages=[
                    {
                        "role": "system",
                        "content": (
                            "당신은 사실 근거만 요약하는 공시 리스크 분석가입니다. "
                            "목표주가, 매수 추천, 폭등 보장 등 과장 표현을 절대 쓰지 말고, "
                            "대상 기업명·관계 경로·원천 공시번호(rcept_no)를 그대로 포함해 2문장으로 사실만 요약하세요.\n"
                            + state.schema_prompt
                        ),
                    },
                    {"role": "user", "content": f"다음 근거를 사실 요약:\n{base}"},
                ],
            )
            text = (resp.choices[0].message.content or "").strip()
            return text if text else base
        except Exception:
            return base

    def _node_draft_signal(self, state: AgentState) -> AgentState:
        sample_cnt, mean_car = self.semantic_stats.get(state.event.event_code, (0, None))
        safe_car = mean_car if sample_cnt >= 15 else None
        top_exposures = sorted(
            state.exposures, key=lambda e: (e.hops, -(e.min_stake_pct or 0.0), e.target_entity_id)
        )[: self.max_exposures]
        drafts: list[SignalDraft] = []
        for idx, exp in enumerate(top_exposures, start=1):
            all_rcepts = tuple(dict.fromkeys([state.event.rcept_no, *exp.evidence_rcept_nos]))
            draft = SignalDraft(
                signal_id=f"SIG-{state.event.rcept_no}-{idx}",
                signal_date=state.signal_date,
                target_entity_id=exp.target_entity_id,
                source_rcept_no=state.event.rcept_no,
                rule_id=state.rule_id,
                horizon=state.horizon,
                direction=state.direction,
                relation_path=exp.path_str,
                match_stage=exp.match_stage,
                evidence_rcept_nos=all_rcepts,
                cited_stake_pct=exp.min_stake_pct,
                sample_count=sample_cnt,
                hist_mean_car_pct=safe_car,
                draft_summary=self._compose_summary(exp, state, sample_cnt, safe_car),
            )
            if self.draft_hook is not None:
                draft = self.draft_hook(draft, state.factcheck_errors)
            drafts.append(draft)
        state.drafts = drafts
        return state

    def _node_factcheck(self, state: AgentState) -> AgentState:
        valid_rcepts = set(self.graph.events.keys()) | {h.rcept_no for h in self.graph.holdings.values()}
        valid_rcepts |= {t.rcept_no for t in self.graph.exec_tenures}
        valid_rcepts |= {
            c.rcept_no
            for c in self.graph.contracts.values()
            if is_contract_active(c, state.signal_date, require_verified=True)
        }
        exp_by_target = {e.target_entity_id: e for e in state.exposures}

        verified: list[SignalDraft] = []
        all_errors: list[str] = []
        for d in state.drafts:
            exp = exp_by_target.get(d.target_entity_id)
            path_stakes = {
                h.stake_pct for h in self.graph.holdings.values() if h.rcept_no in d.evidence_rcept_nos
            }
            if exp and exp.min_stake_pct is not None:
                path_stakes.add(exp.min_stake_pct)
            ctx = FactCheckContext(
                valid_rcept_nos=valid_rcepts,
                expected_stake_pct=exp.min_stake_pct if exp else None,
                latest_valid_from=exp.latest_valid_from if exp else state.signal_date,
                disclosed_date=state.event.disclosed_date,
                valid_stake_pcts=path_stakes or None,
            )
            ok, errs = verify_signal_draft(d, ctx)
            if ok:
                verified.append(d)
            else:
                all_errors.extend(errs)

        if all_errors:
            state.factcheck_errors = all_errors
            state.factcheck_retries += 1
            if state.factcheck_retries > 2:
                state.halted_safely = True
                state.verified_drafts = []
            return state

        state.factcheck_errors = []
        state.verified_drafts = verified
        return state

    def _node_hitl(self, state: AgentState) -> AgentState:
        for d in state.verified_drafts:
            ignores = self.ignore_counts.get((d.rule_id, d.target_entity_id), 0)
            priority = 1.0 if state.category == "DISTRESSED" else (0.5 if ignores >= 3 else 1.0)
            state.priority_scores[d.signal_id] = priority
            self.hitl_queue.enqueue(d.signal_id, f"[우선순위 {priority:.1f}] {d.draft_summary}")
        return state

    def _node_record_ops(self, state: AgentState) -> AgentState:
        for d in state.verified_drafts:
            state.ops_records.append(
                {
                    "signal_id": d.signal_id,
                    "signal_date": d.signal_date.isoformat(),
                    "target_entity_id": d.target_entity_id,
                    "source_rcept_no": d.source_rcept_no,
                    "rule_id": d.rule_id,
                    "horizon": d.horizon,
                    "direction": d.direction,
                    "relation_path": d.relation_path,
                    "match_stage": d.match_stage,
                    "sample_count": d.sample_count,
                    "hist_mean_car_pct": d.hist_mean_car_pct,
                    "draft_summary": d.draft_summary,
                    "priority_score": state.priority_scores.get(d.signal_id, 1.0),
                    "factcheck_passed": True,
                }
            )
        return state

    def run(self, state: AgentState) -> AgentState:
        """Execute the 6-node workflow using LangGraph if installed, else built-in runner."""
        # shortcut: lightweight deterministic runner when langgraph is not yet pip-installed
        try:
            from langgraph.graph import END, StateGraph

            sg: Any = StateGraph(AgentState)
            sg.add_node("identify", self._node_identify)
            sg.add_node("explore_ontology", self._node_explore_ontology)
            sg.add_node("draft_signal", self._node_draft_signal)
            sg.add_node("factcheck_gate", self._node_factcheck)
            sg.add_node("request_hitl", self._node_hitl)
            sg.add_node("record_ops", self._node_record_ops)

            sg.set_entry_point("identify")
            sg.add_edge("identify", "explore_ontology")
            sg.add_conditional_edges(
                "explore_ontology",
                lambda s: END if s.halted_safely else "draft_signal",
            )
            sg.add_edge("draft_signal", "factcheck_gate")
            sg.add_conditional_edges(
                "factcheck_gate",
                lambda s: END
                if s.halted_safely
                else ("draft_signal" if s.factcheck_errors else "request_hitl"),
            )
            sg.add_edge("request_hitl", "record_ops")
            sg.add_edge("record_ops", END)
            compiled = sg.compile()
            result = compiled.invoke(state)
            return result if isinstance(result, AgentState) else AgentState(**result)
        except ImportError:
            state = self._node_identify(state)
            state = self._node_explore_ontology(state)
            if state.halted_safely:
                return state
            while True:
                state = self._node_draft_signal(state)
                state = self._node_factcheck(state)
                if state.halted_safely:
                    return state
                if not state.factcheck_errors:
                    break
            state = self._node_hitl(state)
            state = self._node_record_ops(state)
            return state
