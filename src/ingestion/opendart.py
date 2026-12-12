from __future__ import annotations

import io
import re
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import date
from pathlib import Path
from typing import Any

import httpx
import pandas as pd

OPENDART_BASE = "https://opendart.fss.or.kr/api"
_XML_ENCODING_RE = re.compile(r'encoding=["\']([a-z0-9\-_]+)["\']', re.I)


def _decode_xml_bytes(raw: bytes) -> str:
    """Decode OpenDART XML bytes cleanly (handles 2021~2022 CP949/EUC-KR filings without mojibake)."""
    head = raw[:256].decode("ascii", errors="ignore")
    m = _XML_ENCODING_RE.search(head)
    order: list[str] = []
    if m:
        order.append(m.group(1).lower())
    order.extend(["utf-8", "cp949", "euc-kr"])
    for enc in dict.fromkeys(order):
        try:
            return raw.decode(enc)
        except (LookupError, UnicodeDecodeError):
            continue
    return raw.decode("utf-8", errors="replace")

# 정형 보고서명 키워드 → 표준 event_code 매핑 (비정형 HTML 본문 파싱 배제)
REPORT_EVENT_RULES: list[tuple[str, str]] = [
    ("회생절차", "REHAB_FILING"),
    ("부도발생", "REHAB_FILING"),
    ("기업개선작업", "REHAB_FILING"),
    ("워크아웃", "REHAB_FILING"),
    ("감사의견비적정", "AUDIT_NON_CLEAN"),
    ("감사의견거절", "AUDIT_NON_CLEAN"),
    ("상장폐지사유", "AUDIT_NON_CLEAN"),
    ("관리종목지정", "AUDIT_NON_CLEAN"),
    ("전환사채권발행결정", "DILUTIVE_CB_BW"),
    ("신주인수권부사채권발행결정", "DILUTIVE_CB_BW"),
    ("교환사채권발행결정", "DILUTIVE_CB_BW"),
    ("유상증자결정", "PAID_IN_CAPITAL"),
    ("합병결정", "MERGER_SPLIT"),
    ("분할결정", "MERGER_SPLIT"),
    ("주식교환", "MERGER_SPLIT"),
    ("단일판매ㆍ공급계약체결", "MAJOR_CONTRACT"),
    ("단일판매·공급계약체결", "MAJOR_CONTRACT"),
    ("최대주주변경", "MAX_SHAREHOLDER_CHANGE"),
    ("주식소각결정", "TREASURY_BURN"),
    ("자기주식소각", "TREASURY_BURN"),
]


def classify_report_nm(report_nm: str) -> tuple[str | None, bool]:
    """Return (event_code, is_correction) from an OpenDART report_nm."""
    is_correction = "[기재정정]" in report_nm or "[첨부정정]" in report_nm
    cleaned = report_nm.replace(" ", "")
    # 공급계약 해지·철회 공시가 호재(MAJOR_CONTRACT)로 오분류되지 않도록 방어
    if any(token in cleaned for token in ("해지", "철회", "해제", "취소")):
        return None, is_correction
    for keyword, code in REPORT_EVENT_RULES:
        if keyword.replace(" ", "") in cleaned:
            return code, is_correction
    # 이전 테스트 호환: '감사의견' 단독 표현도 비적정/거절 맥락 포함 시 분류
    if "감사의견" in cleaned and ("비적정" in cleaned or "거절" in cleaned or "한정" in cleaned):
        return "AUDIT_NON_CLEAN", is_correction
    return None, is_correction


def parse_corp_code_zip(zip_bytes: bytes) -> list[dict[str, str]]:
    """Parse OpenDART corpCode.xml ZIP payload into corp_master dicts."""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        xml_name = next(n for n in zf.namelist() if n.lower().endswith(".xml"))
        root = ET.fromstring(zf.read(xml_name))
    rows: list[dict[str, str]] = []
    for item in root.findall("list"):
        corp_code = (item.findtext("corp_code") or "").strip()
        corp_name = (item.findtext("corp_name") or "").strip()
        stock_code = (item.findtext("stock_code") or "").strip()
        if corp_code and corp_name:
            rows.append(
                {
                    "corp_code": corp_code,
                    "corp_name": corp_name,
                    "stock_code": stock_code or "",
                }
            )
    return rows


def save_bronze_parquet(records: list[dict[str, Any]], path: Path, key_cols: list[str]) -> Path:
    """Idempotently merge records into a Bronze Parquet file deduplicated by key_cols."""
    path.parent.mkdir(parents=True, exist_ok=True)
    new_df = pd.DataFrame(records)
    if new_df.empty:
        return path
    if path.exists():
        old_df = pd.read_parquet(path)
        merged = pd.concat([old_df, new_df], ignore_index=True)
    else:
        merged = new_df
    if key_cols:
        merged = merged.drop_duplicates(subset=key_cols, keep="last")
    merged.to_parquet(path, index=False)
    return path


class OpenDartClient:
    def __init__(self, api_key: str, timeout: float = 25.0) -> None:
        if not api_key:
            raise ValueError("OPENDART_API_KEY가 비어 있습니다.")
        self.api_key = api_key
        self.timeout = timeout

    def _get_payload(self, endpoint: str, params: dict[str, Any]) -> dict[str, Any]:
        query = {"crtfc_key": self.api_key, **params}
        url = f"{OPENDART_BASE}/{endpoint}"
        for attempt in range(4):
            try:
                resp = httpx.get(url, params=query, timeout=self.timeout)
            except httpx.HTTPError:
                if attempt < 3:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                raise
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(0.6 * (attempt + 1))
                continue
            resp.raise_for_status()
            payload = resp.json()
            status = payload.get("status")
            if status in ("013", "100"):  # 조회된 데이터 없음 또는 해당 연도 미공시
                return {"list": [], "total_page": 0}
            if status == "020" and attempt < 3:  # 단기 요청 제한 시 대기 재시도
                time.sleep(1.5 * (attempt + 1))
                continue
            if status != "000":
                raise RuntimeError(f"OpenDART error {status}: {payload.get('message')}")
            return payload
        return {"list": [], "total_page": 0}

    def fetch_corp_master(self) -> list[dict[str, str]]:
        resp = httpx.get(
            f"{OPENDART_BASE}/corpCode.xml",
            params={"crtfc_key": self.api_key},
            timeout=60.0,
        )
        resp.raise_for_status()
        return parse_corp_code_zip(resp.content)

    def fetch_disclosures(
        self,
        corp_code: str,
        bgn_de: str,
        end_de: str,
        page_count: int = 100,
    ) -> list[dict[str, Any]]:
        all_rows: list[dict[str, Any]] = []
        page_no = 1
        while True:
            payload = self._get_payload(
                "list.json",
                {
                    "corp_code": corp_code,
                    "bgn_de": bgn_de,
                    "end_de": end_de,
                    "page_no": page_no,
                    "page_count": page_count,
                },
            )
            rows = payload.get("list", [])
            all_rows.extend(rows)
            total_page = int(payload.get("total_page") or 1)
            if page_no >= total_page:
                return all_rows
            if not rows:
                raise RuntimeError(f"OpenDART 공시 페이지 누락: {corp_code} {page_no}/{total_page}")
            page_no += 1

    def fetch_periodic(
        self, endpoint: str, corp_code: str, bsns_year: str, reprt_code: str = "11011"
    ) -> list[dict[str, Any]]:
        """Fetch hyslrSttus.json, otrCprInvstmntSttus.json, or exctvSttus.json."""
        payload = self._get_payload(
            endpoint, {"corp_code": corp_code, "bsns_year": bsns_year, "reprt_code": reprt_code}
        )
        return payload.get("list", [])

    def fetch_stake_report(self, endpoint: str, corp_code: str) -> list[dict[str, Any]]:
        """Fetch majorstock.json or elestock.json."""
        payload = self._get_payload(endpoint, {"corp_code": corp_code})
        return payload.get("list", [])

    def fetch_company_overview(self, corp_code: str) -> dict[str, Any]:
        """Fetch OpenDART company.json (기업개황 — induty_code 업종코드 등)."""
        payload = self._get_payload("company.json", {"corp_code": corp_code})
        if not payload.get("corp_code"):
            return {}
        return {**payload, "observed_on": date.today().isoformat()}

    def fetch_stock_total_qty(
        self, corp_code: str, bsns_year: str, reprt_code: str = "11011"
    ) -> list[dict[str, Any]]:
        """Fetch OpenDART stockTotqySttus.json (주식의 총수 현황 — PIT 발행주식총수)."""
        payload = self._get_payload(
            "stockTotqySttus.json",
            {"corp_code": corp_code, "bsns_year": bsns_year, "reprt_code": reprt_code},
        )
        return payload.get("list", [])

    def fetch_document_xml(self, rcept_no: str, cache_dir: Path | None = None) -> str:
        """Fetch OpenDART document.xml ZIP and return decoded main XML text (with Bronze disk cache)."""
        if cache_dir is not None:
            cache_dir.mkdir(parents=True, exist_ok=True)
            cached = cache_dir / f"{rcept_no}.xml"
            if cached.exists():
                cached_text = cached.read_text(encoding="utf-8", errors="replace")
                # 과거 UTF-8 강제 디코딩으로 깨진 캐시(U+FFFD)는 자동 무효화 후 재다운로드
                if cached_text and "\ufffd" not in cached_text:
                    return cached_text

        url = f"{OPENDART_BASE}/document.xml"
        for attempt in range(4):
            try:
                resp = httpx.get(url, params={"crtfc_key": self.api_key, "rcept_no": rcept_no}, timeout=self.timeout)
            except httpx.HTTPError:
                if attempt < 3:
                    time.sleep(0.8 * (attempt + 1))
                    continue
                return ""
            if resp.status_code in (429, 500, 502, 503, 504) and attempt < 3:
                time.sleep(0.8 * (attempt + 1))
                continue
            resp.raise_for_status()
            if resp.content[:2] != b"PK":
                # OpenDART returns XML error payload when rate-limited (020) or missing (014)
                txt = resp.text
                if "020" in txt and attempt < 3:
                    time.sleep(1.5 * (attempt + 1))
                    continue
                return ""
            with zipfile.ZipFile(io.BytesIO(resp.content)) as zf:
                xml_names = [n for n in zf.namelist() if n.lower().endswith(".xml")]
                target = xml_names[0] if xml_names else zf.namelist()[0]
                raw = zf.read(target)
            xml_text = _decode_xml_bytes(raw)
            if cache_dir is not None and xml_text:
                (cache_dir / f"{rcept_no}.xml").write_text(xml_text, encoding="utf-8")
            return xml_text
        return ""
