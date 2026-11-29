from __future__ import annotations

import re
import time
from pathlib import Path
from typing import Any
from urllib.parse import unquote

import httpx

from src.ingestion.opendart import save_bronze_parquet

FSC_STOCK_URL = "https://apis.data.go.kr/1160100/service/GetStockSecuritiesInfoService/getStockPriceInfo"
FSC_INDEX_URL = "https://apis.data.go.kr/1160100/service/GetMarketIndexInfoService/getStockMarketIndex"
KRX_PUBLIC_CHART_URL = "https://fchart.stock.naver.com/sise.nhn"
_ITEM_DATA_RE = re.compile(r'data="([^"]+)"')


def _fetch_krx_public_fallback(
    symbol: str, begin_bas_dt: str, end_bas_dt: str, is_index: bool = False
) -> list[dict[str, Any]]:
    """shortcut: public KRX adjusted OHLCV XML fallback while data.go.kr key is syncing (code 30)."""
    resp = httpx.get(
        KRX_PUBLIC_CHART_URL,
        params={"symbol": symbol, "timeframe": "day", "count": 1600, "requestType": 0},
        timeout=20.0,
    )
    resp.raise_for_status()
    text = resp.content.decode("cp949", errors="ignore")
    rows: list[dict[str, Any]] = []
    prev_close: float | None = None

    for raw in _ITEM_DATA_RE.findall(text):
        parts = raw.split("|")
        if len(parts) < 6:
            continue
        bas_dt, _, hipr, lopr, clpr_s, trqu = parts[:6]
        if not (begin_bas_dt <= bas_dt <= end_bas_dt):
            continue
        try:
            clpr = float(clpr_s)
        except ValueError:
            continue
        if clpr <= 0:
            continue
        flt_rt = round(((clpr / prev_close) - 1.0) * 100.0, 4) if (prev_close and prev_close > 0) else 0.0
        prev_close = clpr
        if is_index:
            rows.append(
                {"basDt": bas_dt, "idxNm": symbol, "clpr": clpr_s, "fltRt": f"{flt_rt:.4f}"}
            )
        else:
            rows.append(
                {
                    "basDt": bas_dt,
                    "srtnCd": symbol.zfill(6),
                    "clpr": clpr_s,
                    "hipr": hipr,
                    "lopr": lopr,
                    "trqu": trqu,
                    "fltRt": f"{flt_rt:.4f}",
                }
            )
    return rows


class FscPriceClient:
    """금융위 공공데이터포털 일별 시세·지수 수집기 (포털 code 30 대기 시 공개 KRX 수정주가 자동 폴백)."""

    def __init__(self, api_key: str, timeout: float = 20.0) -> None:
        if not api_key:
            raise ValueError("DATA_GO_KR_API_KEY가 비어 있습니다.")
        self.api_key = unquote(api_key.strip())
        self.timeout = timeout
        self._fsc_unregistered = False

    def _fetch_all_pages(
        self, url: str, params: dict[str, Any], num_of_rows: int = 1000, max_pages: int = 5
    ) -> list[dict[str, Any]]:
        if self._fsc_unregistered:
            return []
        collected: list[dict[str, Any]] = []
        for page_no in range(1, max_pages + 1):
            query = {
                "serviceKey": self.api_key,
                "resultType": "json",
                "numOfRows": num_of_rows,
                "pageNo": page_no,
                **params,
            }
            payload: dict[str, Any] | None = None
            for attempt in range(3):
                resp = httpx.get(url, params=query, timeout=self.timeout)
                if resp.status_code == 403 or "SERVICE_KEY_IS_NOT_REGISTERED_ERROR" in resp.text:
                    self._fsc_unregistered = True
                    print(
                        "  [INFO] 공공데이터포털 code 30(서비스키 미등록/동기화 대기) → 공개 KRX 수정주가 피드로 자동 폴백",
                        flush=True,
                    )
                    return []
                if resp.status_code in (429, 500, 502, 503, 504) and attempt < 2:
                    time.sleep(0.6 * (attempt + 1))
                    continue
                resp.raise_for_status()
                payload = resp.json()
                break

            if not payload:
                break
            body = payload.get("response", {}).get("body", {})
            items_box = body.get("items") or {}
            items = items_box.get("item", []) if isinstance(items_box, dict) else []
            batch = items if isinstance(items, list) else ([items] if items else [])
            collected.extend(batch)
            total_count = int(body.get("totalCount") or 0)
            if not batch or len(collected) >= total_count:
                break
        return collected

    def fetch_stock_prices(
        self, stock_code: str, begin_bas_dt: str, end_bas_dt: str
    ) -> list[dict[str, Any]]:
        code = str(stock_code).strip().lstrip("A").zfill(6)
        if not self._fsc_unregistered:
            rows = self._fetch_all_pages(
                FSC_STOCK_URL,
                {"srtnCd": code, "beginBasDt": begin_bas_dt, "endBasDt": end_bas_dt},
            )
            if rows:
                return rows
        return _fetch_krx_public_fallback(code, begin_bas_dt, end_bas_dt, is_index=False)

    def fetch_market_index(
        self, index_name: str, begin_bas_dt: str, end_bas_dt: str
    ) -> list[dict[str, Any]]:
        if not self._fsc_unregistered:
            rows = self._fetch_all_pages(
                FSC_INDEX_URL,
                {"idxNm": index_name, "beginBasDt": begin_bas_dt, "endBasDt": end_bas_dt},
            )
            if rows:
                return rows
        sym = "KOSDAQ" if "코스닥" in index_name or "KOSDAQ" in index_name.upper() else "KOSPI"
        return _fetch_krx_public_fallback(sym, begin_bas_dt, end_bas_dt, is_index=True)

    def save_stock_bronze(self, records: list[dict[str, Any]], out_path: Path) -> Path:
        return save_bronze_parquet(records, out_path, key_cols=["srtnCd", "basDt"])
