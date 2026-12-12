from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from src.lake.entity_linking import EntityLinker


@dataclass(frozen=True)
class ErPair:
    raw_name: str
    expected_id: str | None  # None이면 UnlistedEntity로 분류되어야 정답
    stratum: str
    reporting_corp_code: str | None = None
    jurir_no: str | None = None
    bizr_no: str | None = None


def build_stratified_300_pairs() -> tuple[list[dict[str, str]], set[tuple[str, str]], list[ErPair]]:
    """Build 300 stratified Korean corporate entity-linking evaluation pairs."""
    base_names = [
        "한빛전자", "청명홀딩스", "태양모빌리티", "동방소재", "서해바이오",
        "금강에너지", "백두화학", "한라로보틱스", "낙동반도체", "영산건설",
        "송도물류", "판교소프트", "여수석유", "포항철강", "울산조선",
    ]
    corp_master = [
        {
            "corp_code": f"{200000 + i:08d}",
            "corp_name": name,
            "stock_code": f"{200000 + i:06d}",
            "jurir_no": f"110111{1000000 + i:07d}",
            "bizr_no": f"10181{10000 + i:05d}",
        }
        for i, name in enumerate(base_names, start=1)
    ]
    cross_pairs: set[tuple[str, str]] = {
        ("99999999", c["corp_code"]) for c in corp_master
    }

    pairs: list[ErPair] = []
    # 1) EXACT: 60 pairs (15 * 4)
    for _ in range(4):
        for c in corp_master:
            pairs.append(ErPair(c["corp_name"], c["corp_code"], "EXACT"))

    # 2) NORMALIZED 표기 변형: 75 pairs (15 * 5)
    variants = [
        lambda n: f"(주){n}",
        lambda n: f"주식회사 {n}",
        lambda n: f"㈜{n}",
        lambda n: f"{n} (주)",
        lambda n: f"{n[:2]} {n[2:]}",
    ]
    for fn in variants:
        for c in corp_master:
            pairs.append(ErPair(fn(c["corp_name"]), c["corp_code"], "NORMALIZED"))

    # 3) CROSS_ALIAS / 양방향 공시 교차검증: 45 pairs (15 * 3)
    for k in range(3):
        for c in corp_master:
            # 예: "한빛전자(구)" / "한빛전자주식" 등 양방향 교차 검증 대상
            suffix = ["본사", "사업부", "지주"][k]
            raw = c["corp_name"] if k == 0 else f"{c['corp_name']}{suffix}"
            pairs.append(
                ErPair(raw, c["corp_code"], "CROSS_ALIAS", reporting_corp_code="99999999")
            )

    # 4) HARD / 유사 사명·오타 경계: 60 pairs (30 정답 매칭 + 30 비상장 유사 사명 비매칭)
    for idx in range(2):
        for c in corp_master:
            # 약간의 오타/접미어 차이(정답 매칭 기대)
            typo = f"{c['corp_name']}코" if idx == 0 else f"{c['corp_name']}S"
            pairs.append(ErPair(typo, c["corp_code"], "HARD_POSITIVE"))
    for idx in range(2):
        for c in corp_master:
            # 완전히 다른 업종/비상장 독립 법인(상장사에 오매칭되면 안 됨)
            non_match = f"신규{c['corp_name'][:2]}부동산PFV{idx + 1}호"
            pairs.append(ErPair(non_match, None, "HARD_NEGATIVE"))

    # 5) UNLISTED SPC / 투자조합: 60 pairs (반드시 UnlistedEntity로 분리되어야 함)
    spc_suffixes = ["투자조합1호", "사모투자합자회사", "특수목적유한회사", "홀딩스유한회사"]
    for suf in spc_suffixes:
        for i in range(15):
            pairs.append(ErPair(f"미래제{i + 1}호{suf}", None, "UNLISTED_SPC"))

    assert len(pairs) == 300
    return corp_master, cross_pairs, pairs


def run_er_benchmark() -> dict[str, Any]:
    corp_master, cross_pairs, pairs = build_stratified_300_pairs()
    linker = EntityLinker(corp_master, cross_verified_pairs=cross_pairs)

    tp = fp = fn = tn = 0
    by_stratum: dict[str, dict[str, int]] = {}
    hard_pos_total = 0
    hard_pos_review_hits = 0

    for p in pairs:
        res = linker.link(
            p.raw_name,
            reporting_corp_code=p.reporting_corp_code,
            jurir_no=p.jurir_no,
            bizr_no=p.bizr_no,
        )
        stat = by_stratum.setdefault(p.stratum, {"total": 0, "correct": 0})
        stat["total"] += 1
        if p.stratum == "HARD_POSITIVE":
            hard_pos_total += 1
            if res.match_stage == "MANUAL_REVIEW" and res.review_candidate_id == p.expected_id:
                hard_pos_review_hits += 1

        if p.expected_id is not None:
            if res.entity_type == "Company" and res.matched_id == p.expected_id:
                tp += 1
                stat["correct"] += 1
            else:
                fn += 1
        else:
            if res.entity_type == "UnlistedEntity":
                tn += 1
                stat["correct"] += 1
            else:
                fp += 1

    # 공식 법인 식별번호(법인등록번호·사업자등록번호) 대조 검증:
    # 1) 유사/오타 사명 30건에 공식 식별번호 제공 시 100% OFFICIAL_ID 확정
    # 2) 동일 사명(동명이인 법인) 15건에 다른 법인등록번호 제공 시 100% 오병합 차단
    id_pos_ok = 0
    id_pos_total = 0
    for idx in range(2):
        for c in corp_master:
            typo = f"{c['corp_name']}코" if idx == 0 else f"{c['corp_name']}S"
            res = linker.link(
                typo,
                jurir_no=c["jurir_no"] if idx == 0 else None,
                bizr_no=c["bizr_no"] if idx == 1 else None,
            )
            id_pos_total += 1
            if res.match_stage == "OFFICIAL_ID" and res.matched_id == c["corp_code"]:
                id_pos_ok += 1
    homonym_blocked = 0
    for i, c in enumerate(corp_master, start=1):
        res = linker.link(c["corp_name"], jurir_no=f"999999{9000000 + i:07d}")
        if res.entity_type == "UnlistedEntity":
            homonym_blocked += 1

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    unlisted_acc = tn / (tn + fp) if (tn + fp) else 0.0

    return {
        "total_pairs": len(pairs),
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "unlisted_separation_acc": round(unlisted_acc, 4),
        "hard_positive_review_candidate_recall": round(hard_pos_review_hits / hard_pos_total, 4) if hard_pos_total else 0.0,
        "official_id_eval": {
            "typo_with_official_id_acc": round(id_pos_ok / id_pos_total, 4) if id_pos_total else 0.0,
            "typo_with_official_id_total": id_pos_total,
            "homonym_conflict_block_acc": round(homonym_blocked / len(corp_master), 4) if corp_master else 0.0,
            "homonym_conflict_total": len(corp_master),
        },
        "by_stratum": {
            k: round(v["correct"] / v["total"], 4) for k, v in by_stratum.items()
        },
    }
