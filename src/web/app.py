from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from src.web import state
from src.web.routes.advisor import router as advisor_router
from src.web.routes.graph import router as graph_router
from src.web.routes.ops import router as ops_router
from src.web.state import _require_admin_if_remote

STATIC_DIR = Path(__file__).parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"

app = FastAPI(title="DART 공시 관계 온톨로지 & 가상투자 대시보드")
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")
app.include_router(ops_router)
app.include_router(graph_router)
app.include_router(advisor_router)


@app.get("/", response_class=HTMLResponse)
def index() -> HTMLResponse:
    state._seed_simulation_if_needed(force=False)
    return HTMLResponse(INDEX_HTML.read_text(encoding="utf-8"))


__all__ = ["app", "_require_admin_if_remote"]
