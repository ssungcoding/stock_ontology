from __future__ import annotations

import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

from src.core.config import Settings
from src.core.repository import LocalFileRepository
from src.ingestion.opendart import OPENDART_BASE, save_bronze_parquet

REPRT_LABELS = {
    "11013": "1Q",
    "11012": "2Q(반기)",
    "11014": "3Q",
    "11011": "연간(4Q)",
}
REPRT_ORDER = ("11013", "11012", "11014", "11011")
MONTH_TO_REPRT = {"03": "11013", "06": "11012", "09": "11014", "12": "11011"}


def _parse_float(val: Any) -> float | None:
    if val is None:
        return None
    s = str(val).strip().replace(",", "")
    if not s or s in {"-", "N/A", "완전잠식"}:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def _parse_amount(val: Any) -> int | None:
    f = _parse_float(val)
    return int(round(f)) if f is not None else None


def _rcept_to_date(rcept_no: str) -> str | None:
    s = re.sub(r"\D", "", str(rcept_no or ""))
    if len(s) != 14:
        return None
    try:
        return date(int(s[:4]), int(s[4:6]), int(s[6:8])).isoformat()
    except ValueError:
        return None


def _conservative_filing_date(year: int, month: str) -> str:
    """법정 제출 마감일 기준 보수적 공개일(실제 공시 매칭 실패 시 미래 누수 방지)."""
    if month == "03":
        return f"{year}-05-16"
    if month == "06":
        return f"{year}-08-15"
    if month == "09":
        return f"{year}-11-15"
    return f"{year + 1}-04-01"


def summarize_financial_rows(rows: list[dict[str, Any]], entity_id: str, bsns_year: int, reprt_code: str) -> dict[str, Any] | None:
    """OpenDART fnlttMultiAcnt/fnlttSinglAcnt 행 목록을 시점(disclosed_date) 포함 1건 요약으로 변환."""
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
                    if prefer_add and r.get("thstrm_add_amount"):
                        v = _parse_amount(r.get("thstrm_add_amount"))
                        if v is not None:
                            return v
                    v = _parse_amount(r.get("thstrm_amount"))
                    if v is not None:
                        return v
        return None

    is_quarterly = reprt_code != "11011"
    revenue = _find_metric(("매출액", "영업수익", "순영업수익", "보험수익", "순이자손익", "이자수익"), prefer_add=is_quarterly)
    op_inc = _find_metric(("영업이익", "영업이익(손실)", "법인세차감전순이익", "법인세비용차감전순이익"), prefer_add=is_quarterly)
    net_inc = _find_metric(("당기순이익", "당기순이익(손실)", "지배기업소유주지분순이익", "분기순이익", "반기순이익"), prefer_add=is_quarterly)
    assets = _find_metric(("자산총계",))
    liabilities = _find_metric(("부채총계",))
    equity = _find_metric(("자본총계", "지배기업소유주지분"))

    debt_ratio = round(liabilities / equity * 100.0, 2) if (liabilities is not None and equity and equity > 0) else None
    op_margin = round(op_inc / revenue * 100.0, 2) if (op_inc is not None and revenue and revenue > 0) else None
    roe = round(net_inc / equity * 100.0, 2) if (net_inc is not None and equity and equity > 0 and not is_quarterly) else None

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
        "roe_pct": roe,
        "source": "opendart",
    }


def _load_periodic_filing_dates(bronze_dir: Path) -> dict[tuple[str, str], tuple[str, str]]:
    """로컬 disclosures.parquet에서 (corp_code, YYYYMM)별 실제 사업/반기/분기보고서 (rcept_no, disclosed_date) 추출."""
    p = bronze_dir / "disclosures.parquet"
    if not p.exists():
        return {}
    df = pd.read_parquet(p, columns=["corp_code", "rcept_no", "rcept_dt", "report_nm"])
    pat = re.compile(r"(사업보고서|반기보고서|분기보고서)\s*\((\d{4})\.(\d{2})\)")
    found: dict[tuple[str, str], tuple[str, str]] = {}
    for row in df.itertuples(index=False):
        rnm = str(row.report_nm or "")
        if "정정" in rnm:
            continue
        m = pat.search(rnm)
        if not m:
            continue
        ym = f"{m.group(2)}{m.group(3)}"
        rno = str(row.rcept_no or "").strip()
        dt = _rcept_to_date(rno)
        if not dt:
            continue
        key = (str(row.corp_code), ym)
        prev = found.get(key)
        # 최초 공개일 기준 (시장이 최초로 실적을 인지한 날짜)
        if prev is None or dt < prev[1]:
            found[key] = (rno, dt)
    return found


def _fetch_naver_stock_financials(
    entity_id: str, stock_code: str, filing_map: dict[tuple[str, str], tuple[str, str]]
) -> list[dict[str, Any]]:
    """OpenDART 연결 불가 시 네이버 금융 실적 API + 로컬 OpenDART 보고서 제출일 교차매칭 폴백."""
    headers = {"User-Agent": "Mozilla/5.0"}
    out: dict[tuple[int, str], dict[str, Any]] = {}
    for kind in ("annual", "quarter"):
        try:
            resp = httpx.get(
                f"https://m.stock.naver.com/api/stock/{stock_code}/finance/{kind}",
                headers=headers,
                timeout=15.0,
            )
            if resp.status_code != 200:
                continue
            fi = resp.json().get("financeInfo") or {}
        except Exception:
            continue

        titles = fi.get("trTitleList") or []
        row_map: dict[str, dict[str, str]] = {}
        for row in fi.get("rowList") or []:
            t = re.sub(r"\s+", "", str(row.get("title") or ""))
            row_map[t] = {k: str((v or {}).get("value") or "") for k, v in (row.get("columns") or {}).items()}

        def _val(keys: tuple[str, ...], col_key: str) -> float | None:
            for k in keys:
                if k in row_map and col_key in row_map[k]:
                    v = _parse_float(row_map[k][col_key])
                    if v is not None:
                        return v
            return None

        for tinfo in titles:
            if str(tinfo.get("isConsensus") or "N").upper() == "Y":
                continue  # 미래 컨센서스 추정치는 엄격히 제외 (누수 방지)
            col_key = str(tinfo.get("key") or "").strip()
            if not re.fullmatch(r"\d{6}", col_key):
                continue
            yr = int(col_key[:4])
            mo = col_key[4:6]
            if mo not in MONTH_TO_REPRT:
                continue
            rc = "11011" if kind == "annual" else MONTH_TO_REPRT[mo]
            # 연말 4분기 단독(quarter, 12월)보다 annual 사업보고서를 연간 키로 우선 보관
            if kind == "quarter" and mo == "12" and (yr, "11011") in out:
                continue

            rev_eok = _val(("매출액", "영업수익", "순영업수익", "보험수익", "이자수익"), col_key)
            op_eok = _val(("영업이익",), col_key)
            net_eok = _val(("당기순이익", "지배주주순이익", "당기순이익(지배)"), col_key)
            assets_eok = _val(("자산총계",), col_key)
            liab_eok = _val(("부채총계",), col_key)
            equity_eok = _val(("자본총계", "지배주주지분"), col_key)
            op_margin = _val(("영업이익률",), col_key)
            debt_ratio = _val(("부채비율",), col_key)
            roe = _val(("ROE",), col_key)
            eps = _val(("EPS",), col_key)
            bps = _val(("BPS",), col_key)
            dps = _val(("주당배당금",), col_key)
            if rev_eok is None and op_eok is None and net_eok is None:
                continue

            # EPS와 지배주주순이익으로 시점 기준 발행주식수 및 자본총계(BPS×주식수) 역산 (OpenDART 미수신 시 보완)
            dom_net_eok = _val(("지배주주순이익", "당기순이익"), col_key)
            implied_shares: int | None = None
            if dom_net_eok and eps and eps > 0 and dom_net_eok > 0:
                implied_shares = int(round((dom_net_eok * 100_000_000) / eps))
            if equity_eok is None and bps and bps > 0 and implied_shares and implied_shares > 0:
                equity_eok = (bps * implied_shares) / 100_000_000

            filing_info = filing_map.get((entity_id, col_key))
            if filing_info:
                rcept_no, disc_dt = filing_info
            else:
                disc_dt = _conservative_filing_date(yr, mo)
                rcept_no = f"FIN:{entity_id}:{col_key}"

            out[(yr, rc)] = {
                "entity_id": entity_id,
                "bsns_year": yr,
                "reprt_code": rc,
                "period_label": f"{yr}-{REPRT_LABELS.get(rc, rc)}",
                "fs_div": "CFS",
                "rcept_no": rcept_no,
                "disclosed_date": disc_dt,
                "revenue_krw": int(round(rev_eok * 100_000_000)) if rev_eok is not None else None,
                "operating_income_krw": int(round(op_eok * 100_000_000)) if op_eok is not None else None,
                "net_income_krw": int(round(net_eok * 100_000_000)) if net_eok is not None else None,
                "assets_krw": int(round(assets_eok * 100_000_000)) if assets_eok is not None else None,
                "liabilities_krw": int(round(liab_eok * 100_000_000)) if liab_eok is not None else None,
                "equity_krw": int(round(equity_eok * 100_000_000)) if equity_eok is not None else None,
                "debt_ratio_pct": debt_ratio,
                "op_margin_pct": op_margin,
                "roe_pct": roe,
                "eps_krw": round(eps, 2) if eps is not None else None,
                "bps_krw": round(bps, 2) if bps is not None else None,
                "dps_krw": round(dps, 2) if dps is not None else None,
                "shares_outstanding": implied_shares,
                "source": "naver_fallback",
            }
    return list(out.values())


def _probe_opendart(api_key: str) -> bool:
    try:
        resp = httpx.get(
            f"{OPENDART_BASE}/company.json",
            params={"crtfc_key": api_key, "corp_code": "00126380"},
            headers={"User-Agent": "Mozilla/5.0"},
            timeout=6.0,
        )
        return resp.status_code == 200 and resp.json().get("status") == "000"
    except Exception:
        return False


def _fetch_multi_batch(api_key: str, corp_codes: list[str], bsns_year: int, reprt_code: str) -> list[dict[str, Any]]:
    """OpenDART fnlttMultiAcnt.json (최대 100개사 일괄 조회)."""
    url = f"{OPENDART_BASE}/fnlttMultiAcnt.json"
    params = {
        "crtfc_key": api_key,
        "corp_code": ",".join(corp_codes),
        "bsns_year": str(bsns_year),
        "reprt_code": reprt_code,
    }
    for attempt in range(3):
        try:
            resp = httpx.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=20.0)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(1.0 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            status = payload.get("status")
            if status in ("013", "100"):
                return []
            if status == "020" and attempt < 2:
                time.sleep(1.5 * (attempt + 1))
                continue
            return payload.get("list", []) if status == "000" else []
        except httpx.HTTPError:
            if attempt < 2:
                time.sleep(1.0 * (attempt + 1))
                continue
            return []
    return []


def _parse_shares_total(rows: list[dict[str, Any]]) -> int | None:
    """stockTotqySttus.json 응답에서 총 발행주식수(합계 우선, 없으면 보통주+우선주 합산) 추출."""
    if not rows:
        return None
    for row in rows:
        if "합계" in str(row.get("se") or ""):
            val = _parse_amount(row.get("istc_totqy"))
            if val and val > 0:
                return val
    total = 0
    for row in rows:
        se = str(row.get("se") or "")
        if "보통주" in se or "우선주" in se:
            val = _parse_amount(row.get("istc_totqy"))
            if val and val > 0:
                total += val
    return total if total > 0 else None


def _fetch_shares_one(api_key: str, corp_code: str, bsns_year: int, reprt_code: str) -> int | None:
    url = f"{OPENDART_BASE}/stockTotqySttus.json"
    params = {"crtfc_key": api_key, "corp_code": corp_code, "bsns_year": str(bsns_year), "reprt_code": reprt_code}
    for attempt in range(3):
        try:
            resp = httpx.get(url, params=params, headers={"User-Agent": "Mozilla/5.0"}, timeout=15.0)
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            status = payload.get("status")
            if status in ("013", "100"):
                return None
            if status == "020" and attempt < 2:
                time.sleep(1.2 * (attempt + 1))
                continue
            return _parse_shares_total(payload.get("list", [])) if status == "000" else None
        except httpx.HTTPError:
            if attempt < 2:
                time.sleep(0.8 * (attempt + 1))
                continue
            return None
    return None


def _needs_opendart_upgrade(rec: dict[str, Any] | None) -> bool:
    if rec is None:
        return True
    # 기존 네이버 폴백 레코드(자본총계 미비 또는 합성 FIN: 접수번호)는 OpenDART 공식 재무로 업그레이드
    return rec.get("equity_krw") is None or str(rec.get("rcept_no") or "").startswith("FIN:")


def run_financials_enrichment(
    settings: Settings,
    *,
    start_year: int = 2021,
    end_year: int = 2026,
    universe_ids: list[str] | None = None,
    data_dir: Path | None = None,
) -> dict[str, Any]:
    """분기·연간 재무제표 + PIT 발행주식총수를 시점 누수 없이 수집·저장."""
    base_data = data_dir or settings.data_dir
    bronze_dir = base_data / "bronze" / "opendart"
    bronze_path = bronze_dir / "financials.parquet"
    repo = LocalFileRepository(base_data / "state")
    entities, _, _, _, _, gold_prices, _ = repo.load_gold()
    stock_by_id = {e.entity_id: str(e.stock_code).zfill(6) for e in entities if e.stock_code}

    if universe_ids:
        target_ids = sorted(set(universe_ids))
    elif not gold_prices.empty:
        target_ids = sorted(gold_prices["entity_id"].astype(str).unique().tolist())
    else:
        target_ids = sorted(e.entity_id for e in entities if e.entity_type == "Company" and e.stock_code)

    existing_gold = repo.load_financials()
    by_key: dict[tuple[str, int, str], dict[str, Any]] = {
        (str(r["entity_id"]), int(r["bsns_year"]), str(r["reprt_code"])): r for r in existing_gold
    }

    cur_year = date.today().year
    bronze_rows: list[dict[str, Any]] = []
    fetched_ok = 0
    shares_fetched = 0
    source_used = "opendart_multi"
    opendart_up = bool(settings.opendart_api_key and _probe_opendart(settings.opendart_api_key))

    if opendart_up:
        for yr in range(start_year, min(end_year, cur_year) + 1):
            for rc in REPRT_ORDER:
                missing = [cid for cid in target_ids if _needs_opendart_upgrade(by_key.get((cid, yr, rc)))]
                if not missing:
                    continue
                for offset in range(0, len(missing), 25):
                    batch = missing[offset : offset + 25]
                    rows = _fetch_multi_batch(settings.opendart_api_key, batch, yr, rc)
                    if rows:
                        bronze_rows.extend(rows)
                        grouped: dict[str, list[dict[str, Any]]] = {}
                        for r in rows:
                            cc = str(r.get("corp_code") or "").strip()
                            if cc:
                                grouped.setdefault(cc, []).append(r)
                        for cc, c_rows in grouped.items():
                            summary = summarize_financial_rows(c_rows, cc, yr, rc)
                            if summary:
                                prev = by_key.get((cc, yr, rc))
                                if prev and prev.get("shares_outstanding"):
                                    summary["shares_outstanding"] = prev["shares_outstanding"]
                                by_key[(cc, yr, rc)] = summary
                                fetched_ok += 1
                    time.sleep(0.35)

        # 누락된 분기/연간 레코드(예: 금융업 등 fnlttMultiAcnt 미반환)는 네이버 확정실적+DART 제출일로 보충
        missing_any = [
            cid for cid in target_ids
            if not any(k[0] == cid and k[1] == cur_year and k[2] == "11014" for k in by_key)
        ]
        if missing_any:
            filing_map = _load_periodic_filing_dates(bronze_dir)
            jobs = [(cid, stock_by_id[cid]) for cid in missing_any if cid in stock_by_id]
            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = [pool.submit(_fetch_naver_stock_financials, cid, sc, filing_map) for cid, sc in jobs]
                for fut in as_completed(futs):
                    for rec in fut.result():
                        k = (rec["entity_id"], int(rec["bsns_year"]), str(rec["reprt_code"]))
                        if k not in by_key:
                            by_key[k] = rec
                            fetched_ok += 1

        # PIT 발행주식총수(stockTotqySttus.json) 수집 — 최신 2024~cur_year 보고서 기준 (시총/PER/PBR 산출용)
        share_jobs = [
            (cid, yr, rc)
            for (cid, yr, rc), rec in by_key.items()
            if cid in set(target_ids) and yr >= max(start_year, cur_year - 2) and not rec.get("shares_outstanding")
        ]
        if share_jobs:
            def _load_sh(job: tuple[str, int, str]) -> tuple[tuple[str, int, str], int | None]:
                return job, _fetch_shares_one(settings.opendart_api_key, job[0], job[1], job[2])

            with ThreadPoolExecutor(max_workers=4) as pool:
                for job_k, sh in pool.map(_load_sh, share_jobs):
                    if sh:
                        by_key[job_k]["shares_outstanding"] = sh
                        shares_fetched += 1
    else:
        source_used = "naver_finance_with_dart_filing_dates"
        print("  [INFO] OpenDART 일시 연결 제한 → 네이버 금융 확정 실적 + 로컬 DART 보고서 제출일 교차매칭으로 수집", flush=True)
        filing_map = _load_periodic_filing_dates(bronze_dir)
        jobs = [(cid, stock_by_id[cid]) for cid in target_ids if cid in stock_by_id]
        with ThreadPoolExecutor(max_workers=8) as pool:
            futs = [pool.submit(_fetch_naver_stock_financials, cid, sc, filing_map) for cid, sc in jobs]
            for fut in as_completed(futs):
                for rec in fut.result():
                    k = (rec["entity_id"], int(rec["bsns_year"]), str(rec["reprt_code"]))
                    prev = by_key.get(k)
                    if prev is None:
                        by_key[k] = rec
                        fetched_ok += 1
                    elif prev.get("bps_krw") is None or prev.get("equity_krw") is None:
                        merged = dict(prev)
                        for fld in ("equity_krw", "assets_krw", "liabilities_krw", "roe_pct", "eps_krw", "bps_krw", "dps_krw", "shares_outstanding"):
                            if merged.get(fld) is None and rec.get(fld) is not None:
                                merged[fld] = rec[fld]
                        by_key[k] = merged
                        fetched_ok += 1

    if bronze_rows:
        save_bronze_parquet(bronze_rows, bronze_path, ["corp_code", "bsns_year", "reprt_code", "fs_div", "sj_div", "account_nm"])

    records = sorted(
        by_key.values(),
        key=lambda r: (r["entity_id"], r["disclosed_date"], r["bsns_year"], REPRT_ORDER.index(r["reprt_code"]) if r["reprt_code"] in REPRT_ORDER else 9),
    )
    repo.save_financials(records)
    covered = len({r["entity_id"] for r in records})
    return {
        "source": source_used,
        "target_companies": len(target_ids),
        "covered_companies": covered,
        "newly_fetched": fetched_ok,
        "shares_fetched": shares_fetched,
        "total_quarterly_records": len(records),
    }
