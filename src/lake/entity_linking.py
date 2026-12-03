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
MatchStage = Literal["EXACT", "NORMALIZED", "CROSS_ALIAS", "MANUAL_REVIEW", "UNLISTED_FALLBACK"]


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
    r"[\(\[]\s*(?:주|주석|\*|상장|비상장|코스피|코스닥|해외|국내|종속|관계|계열)\s*\d*\s*[\)\]]"
)


def _load_alias_config(path: Path = DEFAULT_ALIASES_PATH) -> tuple[list[str], dict[str, str]]:
    if not path.exists():
        return ["(주)", "㈜", "주식회사", "(유)", "유한회사"], {}
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    return data.get("strip_tokens", []), data.get("aliases", {})


def normalize_corp_name(name: str, strip_tokens: list[str] | None = None) -> str:
    tokens = strip_tokens if strip_tokens is not None else _load_alias_config()[0]
    s = re.sub(r"[\r\n\t]+", " ", name).strip()
    # 공시 각주 표기 (주1), (*3), (상장) 등 제거 후 법인 접미사 제거
    s = _FOOTNOTE_RE.sub("", s)
    for tok in tokens:
        s = s.replace(tok, "")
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
    """4단계 법인 개체 연결 + 미매칭 비상장사/조합 UnlistedEntity 보존."""

    def __init__(
        self,
        corp_master: list[dict[str, str]],
        aliases_path: Path = DEFAULT_ALIASES_PATH,
        cross_verified_pairs: set[tuple[str, str]] | None = None,
        review_threshold: float = 0.82,
    ) -> None:
        self.strip_tokens, raw_aliases = _load_alias_config(aliases_path)
        self.review_threshold = review_threshold
        self.cross_verified_pairs = cross_verified_pairs or set()

        self.by_exact: dict[str, dict[str, str]] = {}
        self.by_norm: dict[str, dict[str, str]] = {}
        self.by_prefix2: dict[str, list[tuple[str, dict[str, str]]]] = {}
        for row in corp_master:
            name = row["corp_name"].strip()
            norm = normalize_corp_name(name, self.strip_tokens)
            # 상장사(stock_code 존재) 우선
            if name not in self.by_exact or row.get("stock_code"):
                self.by_exact[name] = row
            if norm not in self.by_norm or row.get("stock_code"):
                self.by_norm[norm] = row
        for norm, row in self.by_norm.items():
            if len(norm) >= 2:
                self.by_prefix2.setdefault(norm[:2], []).append((norm, row))

        self.aliases: dict[str, str] = {
            normalize_corp_name(k, self.strip_tokens): normalize_corp_name(v, self.strip_tokens)
            for k, v in raw_aliases.items()
        }

    def link(self, raw_name: str, reporting_corp_code: str | None = None) -> EntityMatchResult:
        cleaned = raw_name.strip()
        norm = normalize_corp_name(cleaned, self.strip_tokens)

        # 1단계: 정확 일치
        if cleaned in self.by_exact:
            row = self.by_exact[cleaned]
            return EntityMatchResult(
                cleaned, norm, row["corp_code"], "Company", row["corp_name"], "EXACT", 1.0
            )

        # 2단계: 표기 정규화 일치
        if norm in self.by_norm:
            row = self.by_norm[norm]
            return EntityMatchResult(
                cleaned, norm, row["corp_code"], "Company", row["corp_name"], "NORMALIZED", 0.95
            )

        # 3단계: 별칭 사전 및 양방향 공시 교차검증
        alias_target = self.aliases.get(norm)
        if alias_target and alias_target in self.by_norm:
            row = self.by_norm[alias_target]
            return EntityMatchResult(
                cleaned, norm, row["corp_code"], "Company", row["corp_name"], "CROSS_ALIAS", 0.90
            )
        if reporting_corp_code and self.cross_verified_pairs:
            for cand_norm, row in self.by_norm.items():
                if (reporting_corp_code, row["corp_code"]) in self.cross_verified_pairs and (
                    norm in cand_norm or cand_norm in norm
                ):
                    return EntityMatchResult(
                        cleaned,
                        norm,
                        row["corp_code"],
                        "Company",
                        row["corp_name"],
                        "CROSS_ALIAS",
                        0.90,
                    )

        # 4단계: 유사도 사람 검수 후보 (0.82 이상, 11만 법인 대상 2글자 접두·길이 버킷으로 고속 필터)
        best_score = 0.0
        best_row: dict[str, str] | None = None
        candidates = self.by_prefix2.get(norm[:2], []) if len(norm) >= 2 else []
        nlen = len(norm)
        for cand_norm, row in candidates:
            if abs(len(cand_norm) - nlen) > 3:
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
