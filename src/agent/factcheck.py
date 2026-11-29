from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import date

BANNED_HYPE_PATTERN = re.compile(
    r"(무조건|폭등\s*보장|폭등\s*확정|목표주가|매수\s*추천|강력\s*매수|100%\s*확실|원금\s*보장|반드시\s*오른)"
)
RCEPT_IN_TEXT_RE = re.compile(r"\b\d{14}\b")
STAKE_IN_TEXT_RE = re.compile(r"(?:지분율|지분|피출자)[^\d%]{0,8}(\d+(?:\.\d+)?)\s*%")


@dataclass(frozen=True)
class SignalDraft:
    signal_id: str
    signal_date: date
    target_entity_id: str
    source_rcept_no: str
    rule_id: str
    horizon: str
    direction: str
    relation_path: str
    match_stage: str
    evidence_rcept_nos: tuple[str, ...]
    cited_stake_pct: float | None
    sample_count: int
    hist_mean_car_pct: float | None
    draft_summary: str


@dataclass(frozen=True)
class FactCheckContext:
    valid_rcept_nos: set[str]
    expected_stake_pct: float | None
    latest_valid_from: date
    disclosed_date: date
    valid_stake_pcts: set[float] | None = None


def verify_signal_draft(
    draft: SignalDraft, ctx: FactCheckContext, min_samples: int = 15
) -> tuple[bool, list[str]]:
    """Verify BOTH structured fields and free-text summary (rcept_no, stake %, leakage, sample gate, hype)."""
    errors: list[str] = []

    # 1. 근거 공시번호 실존 검증 (구조화 필드 + 생성 문장 본문 모두 검사)
    if not draft.evidence_rcept_nos:
        errors.append("근거 공시번호(evidence_rcept_nos)가 비어 있습니다.")
    else:
        missing = [r for r in draft.evidence_rcept_nos if r not in ctx.valid_rcept_nos]
        if missing:
            errors.append(f"존재하지 않는 공시번호 인용: {missing}")

    bad_in_text = [r for r in RCEPT_IN_TEXT_RE.findall(draft.draft_summary) if r not in ctx.valid_rcept_nos]
    if bad_in_text:
        errors.append(f"요약 본문에 존재하지 않는 공시번호 포함: {bad_in_text}")

    # 2. 지분율 정확성 검증 (구조화 필드 + 생성 문장 본문 모두 검사)
    if draft.cited_stake_pct is not None and ctx.expected_stake_pct is not None:
        if abs(draft.cited_stake_pct - ctx.expected_stake_pct) > 0.01:
            errors.append(
                f"지분율 불일치: 초안 {draft.cited_stake_pct}% != 실데이터 {ctx.expected_stake_pct}%"
            )

    allowed_stakes = set(ctx.valid_stake_pcts) if ctx.valid_stake_pcts is not None else set()
    if ctx.expected_stake_pct is not None:
        allowed_stakes.add(ctx.expected_stake_pct)
    if allowed_stakes:
        for raw_pct in STAKE_IN_TEXT_RE.findall(draft.draft_summary):
            val = float(raw_pct)
            if not any(abs(val - s) <= 0.1 for s in allowed_stakes):
                errors.append(f"요약 본문에 실데이터와 다른 지분율({val}%) 포함")

    # 3. 시점 누수(Look-ahead bias) 차단
    if ctx.latest_valid_from > draft.signal_date or ctx.disclosed_date > draft.signal_date:
        errors.append(
            f"시점 누수 감지: 기준일({draft.signal_date}) 이후 데이터 사용 "
            f"(관계={ctx.latest_valid_from}, 공시={ctx.disclosed_date})"
        )

    # 4. 최소 표본 수(15건) 게이트
    if draft.hist_mean_car_pct is not None and draft.sample_count < min_samples:
        errors.append(
            f"표본 수 부족({draft.sample_count} < {min_samples}): 과거 CAR 통계 인용 차단"
        )

    # 5. 과장·예측·투자권유 금지 표현 차단
    match = BANNED_HYPE_PATTERN.search(draft.draft_summary)
    if match:
        errors.append(f"금지된 과장/권유 표현 포함: '{match.group(0)}'")

    return len(errors) == 0, errors
