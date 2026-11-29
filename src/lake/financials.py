from __future__ import annotations

import json
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import Settings
from src.db_repo import LocalFileRepository
from src.ingestion.opendart import OpenDartClient, save_bronze_parquet

REPRT_LABELS = {
    "11013": "1Q",
    "11012": "2Q(반기)",
    "11014": "3Q",
    "11011": "연간(4Q)",
}
REPRT_ORDER = ("11013", "11012", "11014", "11011")


def _parse_amount(val: Any) -> int | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s or s in {"-", "N/A"}:
        return None
    try:
        return int(round(float(s)))
    except ValueError:
        return None


def _rcept_to_date(rcept_no: str) -> str | None:
    s = re.sub(r"\D", "", str(rcept_no or ""))
    if len(s) != 14:
        return None
    try:
        return date(int(s[:4]), int(s[4:6]), int(s[6:8])).isoformat()
    except ValueError:
        return None


def summarize_financial_rows(rows: list[dict[str, Any]], entity_id: str, bsns_year: int, reprt_code: str) -> dict[str, Any] | None:
    """OpenDART fnlttSinglAcnt.json 행 목록을 시점(disclosed_date) 포함 1건 요약으로 변환."""
    if not rows:
        return None
    cfs = [r for r in rows if str(r.get("fs_div") or "").upper() == "CFS"]
    ofs = [r for r in rows if str(r.get("fs_div") or "").upper() == "OFS"]
    picked = cfs if cfs else ofs
    if not picked:
        return None
    fs_div = "CFS" if cfs else "OFS"
    rcept_no = str(picked[0].get("rcept_no") or "").strip()
    disclosed_date = _rcept_to_date(rcept_no)
    if not disclosed_date:
        return None

    def _find_metric(candidates: tuple[str, ...], prefer_add: bool = False) -> int | None:
        for cand in candidates:
            for r in picked:
                nm = re.sub(r"\s+", "", str(r.get("account_nm") or ""))
                if nm == cand or nm.startswith(cand):
                    # 분기(1Q/반기/3Q)는 누적(thstrm_add_amount) 우선 또는 당기(thstrm_amount) 사용
                    if prefer_add and r.get("thstrm_add_amount"):
                        v = _parse_amount(r.get("thstrm_add_amount"))
                        if v is not None:
                            return v
                    v = _parse_amount(r.get("thstrm_amount"))
                    if v is not None:
                        return v
        return None

    is_quarterly = reprt_code != "11011"
    revenue = _find_metric(("매출액", "영업수익", "순이자손익", "이자수익"), prefer_add=is_quarterly)
    op_inc = _find_metric(("영업이익", "영업이익(손실)", "법인세차감전순이익"), prefer_add=is_quarterly)
    net_inc = _find_metric(("당기순이익", "당기순이익(손실)", "분기순이익", "반기순이익"), prefer_add=is_quarterly)
    assets = _find_metric(("자산총계",))
    liabilities = _find_metric(("부채총계",))
    equity = _find_metric(("자본총계",))

    debt_ratio = round(liabilities / equity * 100.0, 2) if (liabilities is not None and equity and equity > 0) else None
    op_margin = round(op_inc / revenue * 100.0, 2) if (op_inc is not None and revenue and revenue > 0) else None

    return {
        "entity_id": entity_id,
        "bsns_year": int(bsns_year),
        "reprt_code": reprt_code,
        "period_label": f"{bsns_year}-{REPRT_LABELS.get(reprt_code, reprt_code)}",
        "fs_div": fs_div,
        "rcept_no": rcept_no,
        "disclosed_date": disclosed_date,
        "revenue_krw": revenue,
        "operating_income_krw": op_inc,
        "net_income_krw": net_inc,
        "assets_krw": assets,
        "liabilities_krw": liabilities,
        "equity_krw": equity,
        "debt_ratio_pct": debt_ratio,
        "op_margin_pct": op_margin,
    }


def run_financials_enrichment(
    settings: Settings,
    *,
    start_year: int = 2021,
    end_year: int = 2026,
    universe_ids: list[str] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """OpenDART fnlttSinglAcnt.json으로 상장사 분기·연간 재무제표를 시점 누수 없이 수집·저장."""
    base_data = data_dir or settings.data_dir
    bronze_path = base_data / "bronze" / "opendart" / "financials.parquet"
    repo = LocalFileRepository(base_data / "state")
    entities, _, _, _, _, gold_prices, _ = repo.load_gold()

    if universe_ids:
        target_ids = sorted(set(universe_ids))
    elif not gold_prices.empty:
        target_ids = sorted(gold_prices["entity_id"].astype(str).unique().tolist())
    else:
        target_ids = sorted(e.entity_id for e in entities if e.entity_type == "Company" and e.stock_code)

    # 기존 저장된 Gold 재무제표 캐시 로드 (이미 수집된 (entity_id, year, reprt_code)는 재호출 생략)
    existing_gold = repo.load_financials()
    by_key: dict[tuple[str, int, str], dict[str, Any]] = {
        (str(r["entity_id"]), int(r["bsns_year"]), str(r["reprt_code"])): r for r in existing_gold
    }

    cur_year = date.today().year
    tasks: list[tuple[str, int, str]] = []
    for cid in target_ids:
        for yr in range(start_year, min(end_year, cur_year) + 1):
            for rc in REPRT_ORDER:
                if (cid, yr, rc) not in by_key:
                    tasks.append((cid, yr, rc))

    dart = OpenDartClient(settings.opendart_api_key)
    bronze_rows: list[dict[str, Any]] = []
    fetched_ok = 0

    if tasks:
        print(f"[재무제표] {len(target_ids)}개사 · 미수집 분기 {len(tasks)}건 병렬 수집 중...", flush=True)

        def _fetch(job: tuple[str, int, str]) -> tuple[tuple[str, int, str], list[dict[str, Any]]]:
            cid, yr, rc = job
            try:
                rows = dart.fetch_periodic("fnlttSinglAcnt.json", cid, str(yr), rc)
                return job, rows
            except Exception:
                return job, []

        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_fetch, t) for t in tasks]
            for idx, fut in enumerate(as_completed(futs), 1):
                (cid, yr, rc), rows = fut.result()
                if rows:
                    for r in rows:
                        r["corp_code"] = cid
                    bronze_rows.extend(rows)
                    summary = summarize_financial_rows(rows, cid, yr, rc)
                    if summary:
                        by_key[(cid, yr, rc)] = summary
                        fetched_ok += 1
                if idx % 200 == 0 or idx == len(tasks):
                    print(f"  재무제표 진행: {idx}/{len(tasks)}건 (유효 {fetched_ok}건)", flush=True)

    if bronze_rows:
        save_bronze_parquet(bronze_rows, bronze_path, ["corp_code", "bsns_year", "reprt_code", "fs_div", "sj_div", "account_nm"])

    records = sorted(
        by_key.values(),
        key=lambda r: (r["entity_id"], r["disclosed_date"], r["bsns_year"], REPRT_ORDER.index(r["reprt_code"]) if r["reprt_code"] in REPRT_ORDER else 9),
    )
    repo.save_financials(records)
    covered = len({r["entity_id"] for r in records})
    return {
        "target_companies": len(target_ids),
        "covered_companies": covered,
        "newly_fetched": fetched_ok,
        "total_quarterly_records": len(records),
    }
