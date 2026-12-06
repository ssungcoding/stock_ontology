from __future__ import annotations

import hmac
import json
import os
from collections import Counter, OrderedDict
from datetime import date
from pathlib import Path
from threading import Lock
from typing import Any

from fastapi import HTTPException, Request
from pydantic import BaseModel, Field

from eval.er_benchmark import run_er_benchmark
from eval.factcheck_eval import run_factcheck_200_eval
from eval.ontology_ablation import run_ontology_ablation
from src.agent.hitl import DecisionType
from src.core.config import load_settings
from src.core.fixtures import generate_realistic_5y_raw_dataset
from src.core.repository import LocalFileRepository
from src.pipelines.backfill import run_backfill
from src.pipelines.daily_batch import run_daily_batch
from src.strategy.market_data import MonthlyData, load_monthly_data
from src.strategy.screener import build_universe_screener, load_universe_ids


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
                "files": semantic_files or ["sql/02_semantic_views.sql"],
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
