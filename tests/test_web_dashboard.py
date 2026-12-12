from __future__ import annotations

from fastapi.testclient import TestClient

from src.web.app import app


def test_web_dashboard_endpoints_in_process(web_data) -> None:
    client = TestClient(app)

    r_html = client.get("/")
    assert r_html.status_code == 200
    assert "기업 가계도(온톨로지)" in r_html.text
    assert client.get("/static/styles.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200

    r_ov = client.get("/api/overview")
    assert r_ov.status_code == 200
    ov = r_ov.json()
    assert ov["counts"]["companies"] >= 20
    assert ov["counts"]["unlisted_entities"] >= 5
    assert len(ov["backtest_rules"]) >= 4
    assert len(ov["pipeline_summary"]["layers"]) == 5
    assert len(ov["pipeline_summary"]["match_grade_guide"]) == 5

    as_of = ov.get("default_as_of_date") or "2026-11-27"
    presets = ov.get("watch_presets") or ov["companies"]
    focus_id = presets[0]["entity_id"]
    r_graph = client.get(f"/api/graph?entity_id={focus_id}&as_of_date={as_of}&view_mode=core")
    assert r_graph.status_code == 200
    g = r_graph.json()
    assert 1 <= len(g["nodes"]) <= 28  # 핵심 모드에서 겹침 없이 28개 이내로 정리
    assert all("column" in n for n in g["nodes"])
    assert "exposures" in g
