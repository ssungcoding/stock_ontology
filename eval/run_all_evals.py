from __future__ import annotations

import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from eval.er_benchmark import run_er_benchmark
from eval.factcheck_eval import run_factcheck_200_eval
from src.core.config import PROJECT_ROOT, load_settings
from src.core.repository import LocalFileRepository
from src.pipelines.backfill import run_backfill


def run_all_and_write_report(reports_dir: Path | None = None, data_dir: Path | None = None) -> dict[str, Any]:
    out_dir = reports_dir or (PROJECT_ROOT / "reports")
    out_dir.mkdir(parents=True, exist_ok=True)

    er = run_er_benchmark()
    fc = run_factcheck_200_eval()
    settings = load_settings(persist_salt=False)

    # 이미 적재된 실데이터(또는 기존 백테스트)가 있으면 절대 fixture로 덮어쓰지 않고 그대로 읽음
    state_dir = (data_dir or settings.data_dir) / "state"
    repo = LocalFileRepository(state_dir)
    entities, _, holdings, _, events, _, _ = repo.load_gold()
    go_nogo = repo._read_json("go_nogo_rules.json", [])
    real_markers = {"00126380", "00117522", "00356361", "00145109"}
    has_live = any(e.entity_id in real_markers for e in entities)

    if entities and go_nogo:
        bt = {
            "mode": "live" if has_live else "fixture",
            "entities": len(entities),
            "unlisted_entities": sum(1 for e in entities if e.entity_type == "UnlistedEntity"),
            "holdings": len(holdings),
            "events": len(events),
            "go_live_rules": [r["event_code"] for r in go_nogo if r.get("go_live")],
            "blocked_rules": [r["event_code"] for r in go_nogo if not r.get("go_live")],
        }
    else:
        with tempfile.TemporaryDirectory() as tmp:
            bt = run_backfill(settings, mode="fixture", data_dir=Path(tmp), reports_dir=out_dir)

    report_path = out_dir / "pipeline_quality.md"
    mode_note = (
        "실제 OpenDART·금융위 5개년 실데이터 백테스트 결과가 반영되어 있습니다."
        if bt["mode"] == "live"
        else "로컬 5개년 시뮬레이션 픽스처 백테스트 결과입니다(`backfill --mode live` 실행 시 실데이터로 자동 갱신)."
    )
    id_eval = er.get("official_id_eval") or {}
    lines = [
        "# 파이프라인 품질 점검",
        "",
        f"- **생성 시각**: {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')}",
        f"- **백테스트 데이터 원천**: **{bt['mode'].upper()}** — {mode_note}",
        "",
        "## 1. 개체 연결(ER) 정확도 (합성·층화 표본 300쌍 벤치마크)",
        f"- **Precision**: `{er['precision']:.4f}` | **Recall**: `{er['recall']:.4f}` | **F1**: **`{er['f1']:.4f}`** *(규칙·알고리즘 검증용 합성 벤치마크, 실데이터 분포는 `data/semantic/v_match_grade_stats.json` 참조)*",
        f"- **비상장 SPC(`UnlistedEntity`) 오매칭 방지율**: `{er['unlisted_separation_acc'] * 100:.1f}%`",
        f"- **유사 사명 검수 후보 포착률(`MANUAL_REVIEW`)**: `{er.get('hard_positive_review_candidate_recall', 0.0) * 100:.1f}%` *(이름만으로 자동 병합하지 않고 검수 대기 격리)*",
        f"- **공식 법인 식별번호(`jurir_no`/`bizr_no`) 대조 확정률**: `{id_eval.get('typo_with_official_id_acc', 0.0) * 100:.1f}%` ({id_eval.get('typo_with_official_id_total', 0)}건) · **동명이인 식별번호 충돌 차단율**: `{id_eval.get('homonym_conflict_block_acc', 0.0) * 100:.1f}%` ({id_eval.get('homonym_conflict_total', 0)}건)",
        "",
        "| 층화 구간 | 정확도 |",
        "|---|---:|",
    ]
    for k, v in er["by_stratum"].items():
        lines.append(f"| `{k}` | {v * 100:.1f}% |")

    lines.extend(
        [
            "",
            "## 2. 자동 팩트체크 게이트 효과 (합성 200건 리플레이: 정상 100 + 위반 100)",
            f"- **게이트 OFF 위반 통과율(환각 노출률)**: `{fc['off_leak_rate_pct']:.1f}%`",
            f"- **게이트 ON 위반 통과율(환각 노출률)**: **`{fc['on_leak_rate_pct']:.1f}%`**",
            f"- **정상 근거 신호 보존율**: `{fc['clean_preservation_pct']:.1f}%`",
            f"- **유형별 차단 건수**: `{fc['caught_by_type']}`",
            "",
            f"## 3. 5개년 백테스트 요약 ({bt['mode'].upper()})",
            f"- **총 엔티티**: {bt['entities']}개 (비상장 `UnlistedEntity` {bt['unlisted_entities']}개 포함) / 지분관계 {bt['holdings']}건 / 공시사건 {bt['events']}건",
            f"- **Go-Live 통과 규칙**: `{bt['go_live_rules']}`",
            f"- **15건 미달·기대효과 미달 차단 규칙**: `{bt['blocked_rules']}`",
            "- 상세 표는 [backtest_summary.md](backtest_summary.md) 참조.",
        ]
    )

    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return {
        "er": er,
        "factcheck": fc,
        "backtest": bt,
        "report_path": str(report_path),
    }


if __name__ == "__main__":
    print(run_all_and_write_report())
