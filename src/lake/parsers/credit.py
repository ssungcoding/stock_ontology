from __future__ import annotations

import html
import re
from datetime import date, timedelta
from typing import Any, Literal, TypeVar

from ontology.validator import CreditContractNode, EntityNode
from src.lake.entity_linking import EntityLinker, EntityMatchResult, normalize_corp_name

_TR_RE = re.compile(r"<TR[^>]*>(.*?)</TR>", flags=re.I | re.S)
_CELL_RE = re.compile(r"<T[DH][^>]*>(.*?)</T[DH]>", flags=re.I | re.S)
_TAG_RE = re.compile(r"<[^>]+>")
_DATE_RE = re.compile(r"(20\d{2})\s*[-./년]\s*(\d{1,2})\s*[-./월]\s*(\d{1,2})")
_NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_SUB_TITLE_RE = re.compile(r"자회사인\s+(.+?)\s*의\s*주요경영사항")

# 한국표준산업분류(KSIC) 주요 코드 → 읽기 쉬운 업종명 매핑 (5자리 우선, 2~3자리 폴백)
KSIC_EXACT_MAP: dict[str, str] = {
    "28202": "이차전지(축전지) 제조업",
    "26110": "반도체 제조업",
    "26410": "통신·방송장비 제조업",
    "26429": "기타 무선통신장비 제조업",
    "29119": "발전·터빈·기계장비 제조업",
    "30121": "승용차·자동차 제조업",
    "30310": "자동차 엔진·부품 제조업",
    "64992": "지주회사(금융·투자)",
    "71531": "경영 컨설팅·지주업",
}

KSIC_PREFIX2_MAP: dict[str, str] = {
    "10": "식료품 제조업",
    "11": "음료 제조업",
    "19": "석유정제·에너지",
    "20": "화학물질·화학제품",
    "21": "의약품·바이오",
    "22": "고무·플라스틱 제조업",
    "24": "철강·1차금속 제조업",
    "25": "금속가공제품 제조업",
    "26": "전자부품·반도체·통신",
    "27": "의료·정밀·광학기기",
    "28": "전기장비·이차전지",
    "29": "기계·장비 제조업",
    "30": "자동차·트레일러 제조업",
    "31": "조선·항공·기타 운송장비",
    "35": "전기·가스·에너지 공급업",
    "38": "폐기물·재활용(리사이클링)",
    "41": "종합 건설업",
    "42": "전문직별 공사업",
    "46": "도매·상품 중개업(상사)",
    "47": "소매업(유통)",
    "49": "육상운송업",
    "50": "해운·수상운송업",
    "51": "항공운송업",
    "58": "출판·소프트웨어 개발",
    "61": "통신업",
    "62": "IT·시스템 통합(SI)",
    "63": "정보서비스·플랫폼",
    "64": "금융·지주회사",
    "65": "보험·연금업",
    "66": "증권·자산운용",
    "68": "부동산업",
    "70": "연구개발업",
    "71": "전문서비스·지주회사",
}


def induty_code_to_name(induty_code: str | None) -> str | None:
    if not induty_code:
        return None
    code = re.sub(r"\D", "", str(induty_code))
    if not code:
        return None
    if code in KSIC_EXACT_MAP:
        return KSIC_EXACT_MAP[code]
    if len(code) >= 2 and code[:2] in KSIC_PREFIX2_MAP:
        return KSIC_PREFIX2_MAP[code[:2]]
    return f"업종코드 {code}"


def _clean_text(raw: str) -> str:
    s = html.unescape(_TAG_RE.sub(" ", raw))
    return re.sub(r"\s+", " ", s).strip()


def _extract_table_rows(xml_text: str) -> list[list[str]]:
    rows: list[list[str]] = []
    for m in _TR_RE.finditer(xml_text):
        cells = [_clean_text(c) for c in _CELL_RE.findall(m.group(1))]
        cells = [c for c in cells if c]
        if cells:
            rows.append(cells)
    return rows


def _parse_date_any(text: str) -> date | None:
    m = _DATE_RE.search(text or "")
    if not m:
        return None
    try:
        return date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def _parse_int_amount(text: str) -> int | None:
    m = _NUM_RE.search(text or "")
    if not m:
        return None
    try:
        val = int(round(float(m.group(0).replace(",", ""))))
        return val if val >= 0 else None
    except ValueError:
        return None


def _parse_float_pct(text: str) -> float | None:
    m = _NUM_RE.search(text or "")
    if not m:
        return None
    try:
        val = float(m.group(0).replace(",", ""))
        return round(val, 4) if 0.0 <= val <= 10000.0 else None
    except ValueError:
        return None


def _parse_rcept_date(rcept_dt: str) -> date:
    s = re.sub(r"\D", "", str(rcept_dt or ""))
    if len(s) >= 8:
        return date(int(s[:4]), int(s[4:6]), int(s[6:8]))
    return date(2020, 1, 1)


def _is_placeholder(val: str) -> bool:
    v = (val or "").strip()
    return not v or v in {"-", "--", "해당없음", "미정", "N/A", "없음"}


def classify_credit_contract_title(report_nm: str) -> Literal["DEBT_GUARANTEE", "MONEY_LOAN"] | None:
    cleaned = (report_nm or "").replace(" ", "")
    if "타인에대한채무보증결정" in cleaned or "채무보증결정" in cleaned:
        return "DEBT_GUARANTEE"
    if "금전대여결정" in cleaned:
        return "MONEY_LOAN"
    return None


def parse_credit_contract_xml(
    xml_text: str,
    filing: dict[str, Any],
    linker: EntityLinker,
) -> tuple[CreditContractNode | None, list[EntityNode], list[EntityMatchResult]]:
    """Parse one OpenDART DebtGuarantee or MoneyLoan XML into a bi-temporal CreditContractNode."""
    report_nm = str(filing.get("report_nm") or "")
    ctype = classify_credit_contract_title(report_nm)
    rcept_no = str(filing.get("rcept_no") or "").strip()
    filing_corp_id = str(filing.get("corp_code") or "").strip()
    filing_corp_name = str(filing.get("corp_name") or filing_corp_id).strip()
    if ctype is None or len(rcept_no) != 14 or not rcept_no.isdigit() or not filing_corp_id:
        return None, [], []
    if not xml_text:
        return None, [], []

    disclosed_from = _parse_rcept_date(str(filing.get("rcept_dt") or rcept_no[:8]))
    is_amendment = "[기재정정]" in report_nm or "[첨부정정]" in report_nm
    rows = _extract_table_rows(xml_text)
    if not rows:
        return None, [], []

    unlisted: list[EntityNode] = []
    match_logs: list[EntityMatchResult] = []

    provider_raw = filing_corp_name
    provider_id = filing_corp_id
    counterparty_raw = ""
    counterparty_relation = None
    counterparty_jurir_no: str | None = None
    counterparty_bizr_no: str | None = None
    creditor_name: str | None = None
    amount_krw: int | None = None
    equity_ratio_pct: float | None = None
    start_dt: date | None = None
    end_dt: date | None = None
    decision_dt: date | None = None
    amended_orig_date: date | None = None
    in_period_section = False
    is_subsidiary_filing = "자회사의" in report_nm.replace(" ", "")

    for cells in rows:
        joined = " ".join(cells)
        c0 = cells[0].replace(" ", "")

        # 1) 정정공시 원공시 제출일 (stop-word '관련공시' 검사보다 반드시 먼저 처리)
        if "정정관련공시서류제출일" in c0 and len(cells) >= 2:
            amended_orig_date = _parse_date_any(cells[-1])
            continue

        # 2) 자회사 주요경영사항: 실제 보증인/대여자 법인명 식별 (2셀 ['자회사인', '(주)OOO'] 및 1셀 모두 지원)
        if ("자회사인" in joined and "주요경영사항" in joined) or (
            len(cells) >= 2 and cells[0].strip() in {"자회사인", "자회사명", "종속회사명"}
        ):
            is_subsidiary_filing = True
            if len(cells) >= 2 and cells[0].strip() in {"자회사인", "자회사명", "종속회사명"}:
                cand = cells[1].strip()
                if not _is_placeholder(cand):
                    provider_raw = cand
            elif len(cells) >= 2 and "자회사인" in cells[0]:
                cand = cells[1].strip()
                if not _is_placeholder(cand):
                    provider_raw = cand
            else:
                m_sub = _SUB_TITLE_RE.search(joined)
                if m_sub and not _is_placeholder(m_sub.group(1)):
                    provider_raw = m_sub.group(1).strip()
            continue

        # 요약 재무상황 / 하단 기 보증잔액 표 진입 시 메인 계약 파싱 종료 (다른 채무자 덮어쓰기 방지)
        if c0.startswith(("관련공시", "※관련공시")) or any(
            stop in c0
            for stop in (
                "기타투자판단",
                "※관련공시",
                "인적사항",
                "자산총계",
                "채무보증잔액",
            )
        ):
            if counterparty_raw:
                break
            continue

        # 정정 전/후 비교표 행은 건너뛰어 하단 최신 확정 본문 테이블에서 정확히 읽음
        if "정정전" in joined and "정정후" in joined:
            continue

        # 3) 채무자 / 대여 상대방
        if ctype == "DEBT_GUARANTEE":
            if re.search(r"1\.\s*채무자", cells[0]) and len(cells) >= 2 and not counterparty_raw:
                if not _is_placeholder(cells[1]):
                    counterparty_raw = cells[1].strip()
                continue
            if re.search(r"2\.\s*채권자", cells[0]) and len(cells) >= 2 and not creditor_name:
                if not _is_placeholder(cells[1]):
                    creditor_name = cells[1].strip()[:200]
                continue
            if "채무보증금액" in joined and "잔액" not in joined and amount_krw is None:
                for cell in reversed(cells):
                    val = _parse_int_amount(cell)
                    if val is not None:
                        amount_krw = val
                        break
                continue
        else:
            if (
                re.search(r"1\.\s*(대여\s*상대|성명\(법인명\)|거래상대방|차입자)", cells[0])
                and len(cells) >= 2
                and not counterparty_raw
            ):
                if not _is_placeholder(cells[1]):
                    counterparty_raw = cells[1].strip()
                continue
            if "대여금액" in joined and "잔액" not in joined and amount_krw is None:
                for cell in reversed(cells):
                    val = _parse_int_amount(cell)
                    if val is not None:
                        amount_krw = val
                        break
                continue

        # 4) 자기자본 대비 비율(%)
        if counterparty_raw and len(cells) >= 2 and re.sub(r"[^가-힣]", "", c0) in {
            "회사와의관계", "회사와관계", "당사와의관계", "당사와관계",
        }:
            counterparty_relation = cells[-1].strip() or None
            continue
        if counterparty_raw and len(cells) >= 2 and "법인등록번호" in c0 and counterparty_jurir_no is None:
            m_jn = re.search(r"\d{6}-?\d{7}", cells[-1])
            if m_jn:
                counterparty_jurir_no = m_jn.group(0)
            continue
        if counterparty_raw and len(cells) >= 2 and "사업자등록번호" in c0 and counterparty_bizr_no is None:
            m_bn = re.search(r"\d{3}-?\d{2}-?\d{5}", cells[-1])
            if m_bn:
                counterparty_bizr_no = m_bn.group(0)
            continue
        if "자기자본대비" in c0 or any("자기자본대비" in c.replace(" ", "") for c in cells[:-1]):
            if equity_ratio_pct is None:
                equity_ratio_pct = _parse_float_pct(cells[-1])
            continue

        # 5) 보증기간 / 대여기간 시작일·종료일
        if "보증기간" in joined or "대여기간" in joined:
            in_period_section = True
            if "시작일" in joined:
                start_dt = _parse_date_any(cells[-1])
            if "종료일" in joined and end_dt is None:
                end_dt = _parse_date_any(cells[-1])
            continue
        if in_period_section:
            if "시작일" in c0 and start_dt is None:
                start_dt = _parse_date_any(cells[-1])
                continue
            if "종료일" in c0 and end_dt is None:
                end_dt = _parse_date_any(cells[-1])
                in_period_section = False
                continue

        # 6) 이사회결의일(결정일)
        if "이사회결의일" in c0 or "결정일" in c0:
            if decision_dt is None:
                decision_dt = _parse_date_any(cells[-1])
            continue

    if not counterparty_raw:
        return None, [], []

    # 자회사 공시인 경우 보증인/대여자 법인을 EntityLinker로 연결
    parse_status: Literal["OK", "NEEDS_REVIEW"] = "OK"
    if is_subsidiary_filing and normalize_corp_name(provider_raw) != normalize_corp_name(filing_corp_name):
        p_res = linker.link(provider_raw, reporting_corp_code=filing_corp_id)
        provider_id = p_res.matched_id
        match_logs.append(p_res)
        if p_res.entity_type == "UnlistedEntity":
            unlisted.append(
                EntityNode(entity_id=p_res.matched_id, entity_type="UnlistedEntity", entity_name=p_res.entity_name)
            )
        if p_res.match_stage == "MANUAL_REVIEW":
            parse_status = "NEEDS_REVIEW"

    # 채무자 / 차입자 법인을 EntityLinker로 연결 (공시 원문에 법인/사업자등록번호가 있으면 식별번호 우선 대조)
    cp_res = linker.link(
        counterparty_raw,
        reporting_corp_code=provider_id,
        jurir_no=counterparty_jurir_no,
        bizr_no=counterparty_bizr_no,
    )
    match_logs.append(cp_res)
    if cp_res.entity_type == "UnlistedEntity":
        unlisted.append(
            EntityNode(entity_id=cp_res.matched_id, entity_type="UnlistedEntity", entity_name=cp_res.entity_name)
        )
    if cp_res.match_stage == "MANUAL_REVIEW":
        parse_status = "NEEDS_REVIEW"

    valid_from = start_dt or decision_dt or disclosed_from
    valid_to = end_dt
    if valid_to is not None and valid_to < valid_from:
        valid_to = valid_from
        parse_status = "NEEDS_REVIEW"
    if amount_krw is None:
        parse_status = "NEEDS_REVIEW"

    # 원공시는 공시번호 기준으로 고유 계약 키 부여 (같은 날 체결된 별도 계약 병합 방지)
    contract_key = f"{ctype}:{rcept_no}"

    node = CreditContractNode(
        contract_id=f"{ctype}:{rcept_no}",
        contract_key=contract_key,
        contract_type=ctype,
        provider_entity_id=provider_id,
        provider_raw_name=provider_raw,
        counterparty_entity_id=cp_res.matched_id,
        counterparty_raw_name=counterparty_raw,
        counterparty_relation=counterparty_relation,
        creditor_name=creditor_name,
        amount_krw=amount_krw,
        equity_ratio_pct=equity_ratio_pct,
        valid_from=valid_from,
        valid_to=valid_to,
        disclosed_from=disclosed_from,
        disclosed_to=None,
        rcept_no=rcept_no,
        filing_corp_id=filing_corp_id,
        is_amendment=is_amendment,
        amended_orig_date=amended_orig_date,
        match_stage=cp_res.match_stage,
        parse_status=parse_status,
    )
    return node, unlisted, match_logs


def _norm_creditor(name: str | None) -> str:
    return normalize_corp_name(name or "")


CreditContractT = TypeVar("CreditContractT", bound=CreditContractNode)


def apply_bitemporal_contract_revisions(
    contracts: list[CreditContractT],
    *,
    collection_start_date: date | None = None,
) -> list[CreditContractT]:
    """Group original + amendment filings into one contract history and close superseded disclosed_to."""
    if not contracts:
        return []

    # 1) (contract_type, provider, counterparty) 안에서 정정공시만 원공시 contract_key에 연결
    #    원공시(is_amendment=False)는 각자 rcept_no 기반 고유 contract_key를 유지해 같은 날 별도 계약 병합 방지
    ordered = sorted(contracts, key=lambda c: (c.disclosed_from, c.rcept_no))
    pair_history: dict[tuple[str, str, str], list[CreditContractT]] = {}
    unified: list[CreditContractT] = []

    for c in ordered:
        pair = (c.contract_type, c.provider_entity_id, c.counterparty_entity_id)
        prev_list = pair_history.get(pair, [])
        if c.is_amendment:
            cands: list[CreditContractT] = []
            if c.amended_orig_date is not None:
                cands = [
                    p
                    for p in prev_list
                    if p.disclosed_from == c.amended_orig_date
                    or (p.is_amendment and p.amended_orig_date == c.amended_orig_date)
                ]
            if not cands:
                cands = [p for p in prev_list if p.valid_from == c.valid_from]

            # 같은 날/같은 시작일 복수 계약이 있으면 채권자·시작일·금액 순으로 명확히 식별
            if len({p.contract_key for p in cands}) > 1:
                c_cred = _norm_creditor(c.creditor_name)
                if c_cred:
                    cred_hits = [
                        p
                        for p in cands
                        if _norm_creditor(p.creditor_name)
                        and (c_cred == _norm_creditor(p.creditor_name) or c_cred in _norm_creditor(p.creditor_name) or _norm_creditor(p.creditor_name) in c_cred)
                    ]
                    if cred_hits:
                        cands = cred_hits
            if len({p.contract_key for p in cands}) > 1:
                vf_hits = [p for p in cands if p.valid_from == c.valid_from]
                if vf_hits:
                    cands = vf_hits
            if len({p.contract_key for p in cands}) > 1 and c.amount_krw is not None:
                amt_hits = [p for p in cands if p.amount_krw == c.amount_krw]
                if amt_hits:
                    cands = amt_hits

            matched_keys = list(dict.fromkeys(p.contract_key for p in cands))
            if len(matched_keys) == 1 and not matched_keys[0].startswith("ORPHAN_AMEND:"):
                updated = c.model_copy(update={"contract_key": matched_keys[0]})
            elif (
                collection_start_date is not None
                and c.amended_orig_date is not None
                and c.amended_orig_date < collection_start_date
                and c.parse_status == "OK"
            ):
                # 수집 시작연도 이전 원공시를 적법하게 연장·정정한 공시는 확정 본문이 완비된 독립 계약으로 보존
                updated = c.model_copy(
                    update={"contract_key": f"{c.contract_type}:PRE_{c.amended_orig_date.isoformat()}_{c.rcept_no}"}
                )
            else:
                # 원공시가 미확인 또는 모호한 정정은 기존 독립 계약을 닫지 않고 검수 대상으로 격리
                updated = c.model_copy(
                    update={"contract_key": f"ORPHAN_AMEND:{c.rcept_no}", "parse_status": "NEEDS_REVIEW"}
                )
        else:
            updated = c.model_copy(update={"contract_key": f"{c.contract_type}:{c.rcept_no}"})
        pair_history.setdefault(pair, []).append(updated)
        unified.append(updated)

    # 2) 같은 contract_key 버전들을 공개일 순으로 정렬해 정정 시 이전 버전의 disclosed_to를 닫음
    by_key: dict[str, list[CreditContractT]] = {}
    for c in unified:
        by_key.setdefault(c.contract_key, []).append(c)

    result: list[CreditContractT] = []
    for group in by_key.values():
        # 같은 계약(contract_key)에 같은 날 정정이 바로 나온 경우 더 늦은 rcept_no 1건만 당일 유효 버전으로 보존
        by_disc_day: dict[date, CreditContractT] = {}
        for item in sorted(group, key=lambda x: (x.disclosed_from, x.rcept_no)):
            by_disc_day[item.disclosed_from] = item
        deduped = sorted(by_disc_day.values(), key=lambda x: (x.disclosed_from, x.rcept_no))
        for idx, cur in enumerate(deduped):
            disc_to: date | None = None
            if idx + 1 < len(deduped):
                nxt = deduped[idx + 1]
                cand_end = nxt.disclosed_from - timedelta(days=1)
                disc_to = cand_end if cand_end >= cur.disclosed_from else cur.disclosed_from
            result.append(cur.model_copy(update={"disclosed_to": disc_to}))

    return sorted(result, key=lambda c: (c.disclosed_from, c.rcept_no))
