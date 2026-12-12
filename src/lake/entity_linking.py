from __future__ import annotations

import hashlib
import hmac
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from pathlib import Path
from typing import Literal

import yaml

DEFAULT_ALIASES_PATH = Path(__file__).resolve().parents[2] / "config" / "aliases.yaml"
MatchStage = Literal["OFFICIAL_ID", "EXACT", "NORMALIZED", "CROSS_ALIAS", "MANUAL_REVIEW", "UNLISTED_FALLBACK"]


@dataclass(frozen=True)
class EntityMatchResult:
    raw_name: str
    norm_name: str
    matched_id: str
    entity_type: Literal["Company", "UnlistedEntity"]
    entity_name: str
    match_stage: MatchStage
    confidence: float
    review_candidate_id: str | None = None
    review_candidate_name: str | None = None


_FOOTNOTE_RE = re.compile(
    r"[\(\[]\s*(?:주|주석|\*|상장|비상장|코스피|코스닥|해외|국내|종속|관계|계열|"
    r"보통주|우선주|전환우선주|상환전환우선주|종류주|종류주식|신주|구주)\s*\d*\s*[\)\]]"
)


def _norm_digits(value: str | None, expected_len: int) -> str | None:
    if not value:
        return None
    digits = "".join(re.findall(r"\d", str(value)))
    if len(digits) != expected_len or set(digits) == {"0"}:
        return None
    return digits


def _load_alias_config(path: Path = DEFAULT_ALIASES_PATH) -> tuple[list[str], dict[str, str], dict[str, str]]:
    if not path.exists():
        return ["(주)", "㈜", "주식회사", "(유)", "유한회사"], {}, {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return (
        data.get("strip_tokens", []),
        data.get("aliases", {}),
        {str(k): str(v).strip() for k, v in (data.get("verified_corp_codes") or {}).items() if v},
    )


def enrich_corp_master_with_overview(
    corp_master: list[dict[str, str]],
    overview_rows: list[dict[str, object]],
) -> list[dict[str, str]]:
    """Attach official OpenDART identifiers (jurir_no, bizr_no, corp_name_eng, stock_name) onto corp_master."""
    by_code: dict[str, dict[str, object]] = {}
    for row in overview_rows:
        code = str(row.get("corp_code") or "").strip()
        if code:
            by_code[code] = row
    if not by_code:
        return corp_master
    enriched: list[dict[str, str]] = []
    for row in corp_master:
        ov = by_code.get(str(row.get("corp_code") or "").strip())
        if not ov:
            enriched.append(row)
            continue
        merged = dict(row)
        for field in ("jurir_no", "bizr_no", "corp_name_eng", "stock_name"):
            val = ov.get(field)
            if val is not None and str(val).strip() and not merged.get(field):
                merged[field] = str(val).strip()
        enriched.append(merged)
    return enriched


def build_cross_verified_pairs(
    hyslr_rows: list[dict[str, object]],
    otrcpr_rows: list[dict[str, object]],
    corp_master: list[dict[str, str]],
    strip_tokens: list[str] | None = None,
) -> set[tuple[str, str]]:
    """Find mutually disclosed (reporting_corp_code, counterparty_corp_code) pairs across hyslr & otrcpr."""
    tokens = strip_tokens if strip_tokens is not None else _load_alias_config()[0]
    norm_to_codes: dict[str, set[str]] = {}
    for row in corp_master:
        cc = _norm_digits(row.get("corp_code"), 8)
        n = normalize_corp_name(str(row.get("corp_name") or ""), tokens)
        if cc and n:
            norm_to_codes.setdefault(n, set()).add(cc)

    hyslr_mentions: set[tuple[str, str]] = set()
    for row in hyslr_rows:
        target_cc = _norm_digits(str(row.get("corp_code") or ""), 8)
        holder_norm = normalize_corp_name(str(row.get("nm") or ""), tokens)
        if not target_cc or not holder_norm:
            continue
        for holder_cc in norm_to_codes.get(holder_norm, ()):
            if holder_cc != target_cc:
                hyslr_mentions.add((holder_cc, target_cc))

    pairs: set[tuple[str, str]] = set()
    for row in otrcpr_rows:
        holder_cc = _norm_digits(str(row.get("corp_code") or ""), 8)
        target_norm = normalize_corp_name(str(row.get("inv_prm") or ""), tokens)
        if not holder_cc or not target_norm:
            continue
        for target_cc in norm_to_codes.get(target_norm, ()):
            if (holder_cc, target_cc) in hyslr_mentions:
                pairs.add((holder_cc, target_cc))
                pairs.add((target_cc, holder_cc))
    return pairs


def normalize_corp_name(name: str, strip_tokens: list[str] | None = None) -> str:
    tokens = strip_tokens if strip_tokens is not None else _load_alias_config()[0]
    s = re.sub(r"[\r\n\t]+", " ", name).strip()
    # 공시 각주 표기 (주1), (*3), (상장), (보통주) 등 제거 후 법인 접미사 대소문자 무관 제거
    s = _FOOTNOTE_RE.sub("", s)
    for tok in tokens:
        if tok:
            s = re.sub(re.escape(tok), "", s, flags=re.IGNORECASE)
    s = re.sub(r"[\s·ㆍ.,\-_/()\[\]]+", "", s)
    return s.lower()


def make_unlisted_id(norm_name: str) -> str:
    digest = hashlib.sha1(norm_name.encode("utf-8")).hexdigest()[:12]
    return f"UL_{digest}"


def mask_korean_name(name: str) -> str:
    clean = re.sub(r"\s+", "", name.strip())
    if len(clean) <= 1:
        return "*"
    if len(clean) == 2:
        return clean[0] + "*"
    return clean[0] + ("*" * (len(clean) - 2)) + clean[-1]


def make_person_key(name: str, birth_ym: str, salt: str) -> tuple[str, str]:
    """Generate deterministic HMAC-SHA256 person_key and masked name; discards raw birth_ym."""
    if not salt:
        raise ValueError("PERSON_HMAC_SALT가 비어 있습니다.")
    norm_name = re.sub(r"\s+", "", name.strip()).lower()
    digits = "".join(re.findall(r"\d", birth_ym))
    if len(digits) < 6:
        raise ValueError(f"생년월(YYYYMM) 파싱 불가: {birth_ym!r}")
    norm_ym = digits[:6]
    key = hmac.new(
        salt.encode("utf-8"),
        f"{norm_name}:{norm_ym}".encode("utf-8"),
        hashlib.sha256,
    ).hexdigest()
    return key, mask_korean_name(name)


class EntityLinker:
    """공식 법인 식별번호 우선 + 4단계 법인 개체 연결 + 미매칭 비상장사/조합 UnlistedEntity 보존."""

    def __init__(
        self,
        corp_master: list[dict[str, str]],
        aliases_path: Path = DEFAULT_ALIASES_PATH,
        cross_verified_pairs: set[tuple[str, str]] | None = None,
        review_threshold: float = 0.82,
        verified_links: dict[str, str] | None = None,
    ) -> None:
        self.strip_tokens, raw_aliases, cfg_verified = _load_alias_config(aliases_path)
        self.review_threshold = review_threshold
        self.cross_verified_pairs = cross_verified_pairs or set()

        self.by_corp_code: dict[str, dict[str, str]] = {}
        self.by_stock_code: dict[str, dict[str, str]] = {}
        self.by_jurir_no: dict[str, dict[str, str]] = {}
        self.by_bizr_no: dict[str, dict[str, str]] = {}
        self._ambiguous_jurir: set[str] = set()
        self._ambiguous_bizr: set[str] = set()
        self.by_exact: dict[str, dict[str, str]] = {}
        self.by_norm: dict[str, dict[str, str]] = {}
        self.by_extra_norm: dict[str, dict[str, str]] = {}
        self.by_prefix2: dict[str, list[tuple[str, dict[str, str]]]] = {}
        for row in corp_master:
            name = row["corp_name"].strip()
            norm = normalize_corp_name(name, self.strip_tokens)
            cc = _norm_digits(row.get("corp_code"), 8)
            if cc:
                self.by_corp_code[cc] = row
            sc = _norm_digits(row.get("stock_code"), 6)
            if sc:
                self.by_stock_code[sc] = row
            jn = _norm_digits(row.get("jurir_no"), 13)
            if jn:
                if jn in self.by_jurir_no and self.by_jurir_no[jn]["corp_code"] != row["corp_code"]:
                    self._ambiguous_jurir.add(jn)
                else:
                    self.by_jurir_no[jn] = row
            bn = _norm_digits(row.get("bizr_no"), 10)
            if bn:
                if bn in self.by_bizr_no and self.by_bizr_no[bn]["corp_code"] != row["corp_code"]:
                    self._ambiguous_bizr.add(bn)
                else:
                    self.by_bizr_no[bn] = row
            # 상장사(stock_code 존재) 우선
            if name not in self.by_exact or row.get("stock_code"):
                self.by_exact[name] = row
            if norm not in self.by_norm or row.get("stock_code"):
                self.by_norm[norm] = row
            for extra_key in ("corp_name_eng", "stock_name"):
                extra_val = (row.get(extra_key) or "").strip()
                if extra_val:
                    extra_norm = normalize_corp_name(extra_val, self.strip_tokens)
                    if extra_norm and extra_norm not in self.by_extra_norm:
                        self.by_extra_norm[extra_norm] = row
        for jn in self._ambiguous_jurir:
            self.by_jurir_no.pop(jn, None)
        for bn in self._ambiguous_bizr:
            self.by_bizr_no.pop(bn, None)
        for norm, row in self.by_norm.items():
            if len(norm) >= 2:
                self.by_prefix2.setdefault(norm[:2], []).append((norm, row))

        self.aliases: dict[str, str] = {
            normalize_corp_name(k, self.strip_tokens): normalize_corp_name(v, self.strip_tokens)
            for k, v in raw_aliases.items()
        }
        merged_verified = {**cfg_verified, **(verified_links or {})}
        self.verified_links: dict[str, str] = {
            normalize_corp_name(k, self.strip_tokens): v
            for k, v in merged_verified.items()
            if v in self.by_corp_code
        }

    def _has_id_conflict(
        self,
        row: dict[str, str],
        *,
        corp_code: str | None,
        stock_code: str | None,
        jurir_no: str | None,
        bizr_no: str | None,
    ) -> bool:
        if corp_code and _norm_digits(row.get("corp_code"), 8) != corp_code:
            return True
        row_sc = _norm_digits(row.get("stock_code"), 6)
        if stock_code and row_sc and row_sc != stock_code:
            return True
        row_jn = _norm_digits(row.get("jurir_no"), 13)
        if jurir_no and row_jn and row_jn != jurir_no:
            return True
        row_bn = _norm_digits(row.get("bizr_no"), 10)
        if bizr_no and row_bn and row_bn != bizr_no:
            return True
        return False

    def link(
        self,
        raw_name: str,
        reporting_corp_code: str | None = None,
        *,
        corp_code: str | None = None,
        stock_code: str | None = None,
        jurir_no: str | None = None,
        bizr_no: str | None = None,
    ) -> EntityMatchResult:
        cleaned = raw_name.strip()
        norm = normalize_corp_name(cleaned, self.strip_tokens)

        cc = _norm_digits(corp_code, 8)
        sc = _norm_digits(stock_code, 6)
        jn = _norm_digits(jurir_no, 13)
        bn = _norm_digits(bizr_no, 10)

        # 0단계: 공식 법인 식별번호(corp_code / stock_code / 법인등록번호 / 사업자등록번호) 대조
        id_hits: list[dict[str, str]] = []
        if cc and cc in self.by_corp_code:
            id_hits.append(self.by_corp_code[cc])
        if sc and sc in self.by_stock_code:
            id_hits.append(self.by_stock_code[sc])
        if jn and jn in self.by_jurir_no:
            id_hits.append(self.by_jurir_no[jn])
        if bn and bn in self.by_bizr_no:
            id_hits.append(self.by_bizr_no[bn])
        if id_hits:
            hit_codes = {r["corp_code"] for r in id_hits}
            if len(hit_codes) == 1 and not self._has_id_conflict(
                id_hits[0], corp_code=cc, stock_code=sc, jurir_no=jn, bizr_no=bn
            ):
                row = id_hits[0]
                return EntityMatchResult(
                    cleaned, norm, row["corp_code"], "Company", row["corp_name"], "OFFICIAL_ID", 1.0
                )
            # 공식 식별번호 간 충돌 시 타사 오병합 차단을 위해 즉시 비상장 분리
            return EntityMatchResult(
                cleaned, norm, make_unlisted_id(norm or cleaned), "UnlistedEntity", cleaned, "UNLISTED_FALLBACK", 0.50
            )
        if cc:
            # 명시된 corp_code가 마스터에 없으면 이름으로 강제 연결하지 않음
            return EntityMatchResult(
                cleaned, norm, make_unlisted_id(norm or cleaned), "UnlistedEntity", cleaned, "UNLISTED_FALLBACK", 0.50
            )

        # 사전에 공식 식별번호로 검수 승인된 매핑
        if norm in self.verified_links:
            row = self.by_corp_code[self.verified_links[norm]]
            if not self._has_id_conflict(row, corp_code=cc, stock_code=sc, jurir_no=jn, bizr_no=bn):
                return EntityMatchResult(
                    cleaned, norm, row["corp_code"], "Company", row["corp_name"], "OFFICIAL_ID", 1.0
                )

        # 1단계: 정확 일치
        if cleaned in self.by_exact:
            row = self.by_exact[cleaned]
            if self._has_id_conflict(row, corp_code=cc, stock_code=sc, jurir_no=jn, bizr_no=bn):
                return EntityMatchResult(
                    cleaned, norm, make_unlisted_id(norm or cleaned), "UnlistedEntity", cleaned, "UNLISTED_FALLBACK", 0.50
                )
            return EntityMatchResult(
                cleaned, norm, row["corp_code"], "Company", row["corp_name"], "EXACT", 1.0
            )

        # 2단계: 표기 정규화 일치 (공식 국문명 + 기업개황 영문/종목명)
        if norm in self.by_norm or norm in self.by_extra_norm:
            row = self.by_norm.get(norm) or self.by_extra_norm[norm]
            if self._has_id_conflict(row, corp_code=cc, stock_code=sc, jurir_no=jn, bizr_no=bn):
                return EntityMatchResult(
                    cleaned, norm, make_unlisted_id(norm or cleaned), "UnlistedEntity", cleaned, "UNLISTED_FALLBACK", 0.50
                )
            return EntityMatchResult(
                cleaned, norm, row["corp_code"], "Company", row["corp_name"], "NORMALIZED", 0.95
            )

        # 3단계: 별칭 사전 및 양방향 공시 교차검증
        alias_target = self.aliases.get(norm)
        if alias_target and alias_target in self.by_norm:
            row = self.by_norm[alias_target]
            if not self._has_id_conflict(row, corp_code=cc, stock_code=sc, jurir_no=jn, bizr_no=bn):
                return EntityMatchResult(
                    cleaned, norm, row["corp_code"], "Company", row["corp_name"], "CROSS_ALIAS", 0.90
                )
        if reporting_corp_code and self.cross_verified_pairs:
            for cand_norm, row in self.by_norm.items():
                if (reporting_corp_code, row["corp_code"]) in self.cross_verified_pairs and (
                    norm in cand_norm or cand_norm in norm
                ):
                    if not self._has_id_conflict(row, corp_code=cc, stock_code=sc, jurir_no=jn, bizr_no=bn):
                        return EntityMatchResult(
                            cleaned,
                            norm,
                            row["corp_code"],
                            "Company",
                            row["corp_name"],
                            "CROSS_ALIAS",
                            0.90,
                        )

        # 4단계: 유사도 사람 검수 후보 (0.82 이상, 단 4글자 이하 영문 약어(HMMR/SME 등)는 유사도 오탐 차단)
        best_score = 0.0
        best_row: dict[str, str] | None = None
        skip_short_ascii = len(norm) <= 4 and norm.isascii()
        candidates = [] if skip_short_ascii else (self.by_prefix2.get(norm[:2], []) if len(norm) >= 2 else [])
        nlen = len(norm)
        for cand_norm, row in candidates:
            if abs(len(cand_norm) - nlen) > 3:
                continue
            if self._has_id_conflict(row, corp_code=cc, stock_code=sc, jurir_no=jn, bizr_no=bn):
                continue
            score = SequenceMatcher(None, norm, cand_norm).ratio()
            if score > best_score:
                best_score, best_row = score, row
        if best_row is not None and best_score >= self.review_threshold:
            # 4단계 유사도 후보는 타사 오병합 방지를 위해 UnlistedEntity로 격리하고 검수 후보만 기록
            return EntityMatchResult(
                cleaned,
                norm,
                make_unlisted_id(norm),
                "UnlistedEntity",
                cleaned,
                "MANUAL_REVIEW",
                round(best_score, 3),
                review_candidate_id=best_row["corp_code"],
                review_candidate_name=best_row["corp_name"],
            )

        # 미매칭 비상장 법인·SPC·투자조합도 UnlistedEntity로 보존해 2~3홉 우회 경로 유지
        return EntityMatchResult(
            cleaned, norm, make_unlisted_id(norm), "UnlistedEntity", cleaned, "UNLISTED_FALLBACK", 0.50
        )
