from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import APIRouter, HTTPException, Query, Request
from fastapi.responses import Response

from src.strategy.screener import render_recommendation_markdown, run_recommendation
from src.strategy.sim_analytics import (
    build_company_dossier,
    discover_simulations,
    export_simulation_csv_bytes,
    load_simulation_detail,
)
from src.web.state import (
    RecommendRequest,
    _LIVE_RECOMMEND_LOCK,
    _data_root,
    _get_monthly_data,
    _get_screener_cached,
    _require_admin_if_remote,
    _resolve_as_of,
    _seed_simulation_if_needed,
)

router = APIRouter()


@router.get("/api/screener")
def api_screener(as_of_date: str | None = Query(default=None)) -> dict[str, Any]:
    """KOSPI 50 온톨로지 인텔리전스 스크리너(PIT 시세·재무·업종/계열사 모멘텀·수주·보증·연결이벤트)."""
    _seed_simulation_if_needed(force=False)
    try:
        data = _get_monthly_data()
    except Exception as exc:
        raise HTTPException(status_code=503, detail=f"시세·온톨로지 데이터 로드 실패: {exc}") from exc
    as_of = _resolve_as_of(data, as_of_date)
    return _get_screener_cached(data, as_of)


@router.get("/api/company/{entity_id}/dossier")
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


@router.post("/api/recommend")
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


@router.get("/api/simulations")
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


@router.get("/api/simulations/{sim_id}/csv/{arm}")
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
