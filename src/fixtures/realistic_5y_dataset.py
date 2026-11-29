from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any


@dataclass(frozen=True)
class SyntheticRawDataset:
    corp_master: list[dict[str, str]]
    disclosures: list[dict[str, Any]]
    hyslr_rows: list[dict[str, Any]]
    otrcpr_rows: list[dict[str, Any]]
    exctv_rows: list[dict[str, Any]]
    majorstock_rows: list[dict[str, Any]]
    fsc_stock_rows: list[dict[str, Any]]
    fsc_index_rows: list[dict[str, Any]]
    forward_disclosures_by_date: dict[date, list[dict[str, Any]]]
    forward_stock_rows_by_date: dict[date, list[dict[str, Any]]]
    forward_index_by_date: dict[date, dict[str, Any]]
    forward_dates: list[date]


def _weekdays(start: date, count: int) -> list[date]:
    days: list[date] = []
    cur = start
    while len(days) < count:
        if cur.weekday() < 5:
            days.append(cur)
        cur += timedelta(days=1)
    return days


def generate_realistic_5y_raw_dataset() -> SyntheticRawDataset:
    """Generate raw OpenDART + FSC JSON fixtures spanning 2021~2026 (20 listed + 8 unlisted SPCs)."""
    # 5개 기업집단 × 4개 상장사 = 20개 상장사
    groups = [
        ("알파", "DISTRESSED"),
        ("베타", "DISTRESSED"),
        ("감마", "GOVERNANCE"),
        ("델타", "POSITIVE"),
        ("엡실론", "CONTROL"),
    ]
    roles = ["홀딩스", "전자", "모빌리티", "소재"]
    corp_master: list[dict[str, str]] = []
    group_corps: dict[str, list[dict[str, str]]] = {}

    idx = 1
    for g_name, _ in groups:
        g_list: list[dict[str, str]] = []
        for r_name in roles:
            c = {
                "corp_code": f"{100000 + idx:08d}",
                "stock_code": f"{100000 + idx:06d}",
                "corp_name": f"{g_name}{r_name}",
            }
            corp_master.append(c)
            g_list.append(c)
            idx += 1
        group_corps[g_name] = g_list

    # 지배구조(타법인출자 + 최대주주 + 비상장 SPC 우회 + 임원 겸직 + 요약행 '합계' 포함)
    hyslr_rows: list[dict[str, Any]] = []
    otrcpr_rows: list[dict[str, Any]] = []
    exctv_rows: list[dict[str, Any]] = []
    majorstock_rows: list[dict[str, Any]] = []

    for g_idx, (g_name, _) in enumerate(groups):
        hold, elec, mob, mat = group_corps[g_name]
        spc_name = f"{g_name}투자조합1호"  # 미매칭 비상장 SPC → UnlistedEntity 노드

        # 모회사 -> 전자(42%), 모회사 -> 비상장 SPC(60%), SPC -> 모빌리티(35%), 모회사 -> 소재(28%)
        r_base = f"20210331{g_idx + 1:06d}"
        otrcpr_rows.extend(
            [
                {
                    "rcept_no": r_base,
                    "corp_code": hold["corp_code"],
                    "inv_prm": f"(주){elec['corp_name']}",
                    "trmend_blce_qota_rt": "42.00",
                },
                {
                    "rcept_no": r_base,
                    "corp_code": hold["corp_code"],
                    "inv_prm": spc_name,
                    "trmend_blce_qota_rt": "60.00",
                },
                {
                    "rcept_no": r_base,
                    "corp_code": hold["corp_code"],
                    "inv_prm": f"주식회사 {mat['corp_name']}",
                    "trmend_blce_qota_rt": "28.00",
                },
                # OpenDART 실데이터의 요약행("합계") 필터링 검증용
                {
                    "rcept_no": r_base,
                    "corp_code": hold["corp_code"],
                    "inv_prm": "합계",
                    "trmend_blce_qota_rt": "100.00",
                },
            ]
        )
        hyslr_rows.extend(
            [
                {
                    "rcept_no": f"20210331{20 + g_idx:06d}",
                    "corp_code": mob["corp_code"],
                    "nm": spc_name,
                    "relate": "최대주주",
                    "trmend_posesn_stock_qota_rt": "35.00",
                },
                {
                    "rcept_no": f"20210331{20 + g_idx:06d}",
                    "corp_code": mob["corp_code"],
                    "nm": "계",
                    "relate": "-",
                    "trmend_posesn_stock_qota_rt": "35.00",
                },
            ]
        )
        # 동일 임원 겸직(전자 ↔ 소재) + 동명이인(다른 생년월) 포함
        exctv_rows.extend(
            [
                {
                    "rcept_no": f"20210331{40 + g_idx:06d}",
                    "corp_code": elec["corp_code"],
                    "nm": f"김대표{g_idx}",
                    "birth_ym": f"196{g_idx}년 05월",
                    "ofcps": "대표이사",
                    "rgist_exctv_at": "등기임원",
                },
                {
                    "rcept_no": f"20210331{50 + g_idx:06d}",
                    "corp_code": mat["corp_code"],
                    "nm": f"김대표{g_idx}",
                    "birth_ym": f"196{g_idx}년 05월",
                    "ofcps": "기타비상무이사",
                    "rgist_exctv_at": "등기임원",
                },
            ]
        )
        majorstock_rows.append(
            {
                "rcept_no": f"20230615{g_idx + 1:06d}",
                "rcept_dt": "20230615",
                "corp_code": elec["corp_code"],
                "repror": hold["corp_name"],
                "stkrt": "43.50",
                "stkrt_irds": "1.50",
            }
        )

    # 2021~2025 거래일 400일 + 2026 포워드 25거래일 생성 (총 425 거래일)
    all_days = _weekdays(date(2021, 4, 5), 425)
    hist_days = all_days[:400]
    fwd_days = all_days[400:]

    # 과거 공시 이벤트 생성 (REHAB_FILING >= 20 노출, DILUTIVE_CB_BW >= 20 노출, MAJOR_CONTRACT >= 18 노출, MERGER_SPLIT < 15 차단)
    disclosures: list[dict[str, Any]] = []
    # (event_day_idx, source_corp_code, group_name, event_code, report_nm, shock_dir)
    scheduled_events: list[tuple[int, str, str, str, str, float]] = []

    seq = 1
    # 독립 공시 사건 15건 이상 조건을 충족하도록 8회 × 2그룹 = 16건 독립 REHAB_FILING 원공시 생성
    for rep in range(8):
        base_d = 10 + rep * 45
        for g_name in ("알파", "베타"):
            src = group_corps[g_name][2]  # 모빌리티 (비상장 SPC 경유!)
            dt = hist_days[base_d]
            rno = f"{dt.strftime('%Y%m%d')}{seq:06d}"
            seq += 1
            disclosures.append(
                {
                    "rcept_no": rno,
                    "rcept_dt": dt.strftime("%Y%m%d"),
                    "corp_code": src["corp_code"],
                    "report_nm": "회생절차 개시신청",
                }
            )
            scheduled_events.append((base_d, src["corp_code"], g_name, "REHAB_FILING", "", -0.14))

        # 감마 그룹 CB 발행 (원공시 8건 + 정정공시 2건 포함, 정정 제외 시 8건 < 15 차단 확인)
        src_g = group_corps["감마"][1]
        dt_g = hist_days[base_d + 10]
        rno_g = f"{dt_g.strftime('%Y%m%d')}{seq:06d}"
        seq += 1
        disclosures.append(
            {
                "rcept_no": rno_g,
                "rcept_dt": dt_g.strftime("%Y%m%d"),
                "corp_code": src_g["corp_code"],
                "report_nm": "전환사채권발행결정" if rep < 6 else "[기재정정]전환사채권발행결정",
            }
        )
        scheduled_events.append((base_d + 10, src_g["corp_code"], "감마", "DILUTIVE_CB_BW", "", -0.09))

        # 델타 그룹 대형 수주 (8건 × 2개사 = 16건 독립 원공시 >= 15 GO 확인)
        for role_i in (1, 3):
            src_d = group_corps["델타"][role_i]
            dt_d = hist_days[base_d + 15 + role_i]
            rno_d = f"{dt_d.strftime('%Y%m%d')}{seq:06d}"
            seq += 1
            disclosures.append(
                {
                    "rcept_no": rno_d,
                    "rcept_dt": dt_d.strftime("%Y%m%d"),
                    "corp_code": src_d["corp_code"],
                    "report_nm": "단일판매ㆍ공급계약체결",
                }
            )
            scheduled_events.append((base_d + 15 + role_i, src_d["corp_code"], "델타", "MAJOR_CONTRACT", "", +0.08))

    # 희소 이벤트: MERGER_SPLIT 2건만 발생 → 노출 6건 (< 15건 게이트 차단 확인용)
    for k in range(2):
        dt_m = hist_days[40 + k * 100]
        rno_m = f"{dt_m.strftime('%Y%m%d')}{seq:06d}"
        seq += 1
        disclosures.append(
            {
                "rcept_no": rno_m,
                "rcept_dt": dt_m.strftime("%Y%m%d"),
                "corp_code": group_corps["엡실론"][1]["corp_code"],
                "report_nm": "분할결정",
            }
        )

    # 포워드(일일 배치 리허설용) 신규 공시 2건: Day 1에 알파모빌리티 회생, Day 5에 델타전자 대형 수주
    fwd_disclosures: dict[date, list[dict[str, Any]]] = {}
    d1, d5 = fwd_days[0], fwd_days[4]
    fwd_disclosures[d1] = [
        {
            "rcept_no": f"{d1.strftime('%Y%m%d')}900001",
            "rcept_dt": d1.strftime("%Y%m%d"),
            "corp_code": group_corps["알파"][2]["corp_code"],
            "report_nm": "회생절차 개시신청",
        }
    ]
    fwd_disclosures[d5] = [
        {
            "rcept_no": f"{d5.strftime('%Y%m%d')}900002",
            "rcept_dt": d5.strftime("%Y%m%d"),
            "corp_code": group_corps["델타"][1]["corp_code"],
            "report_nm": "단일판매ㆍ공급계약체결",
        }
    ]

    # 시세 시뮬레이션 (결정론적 사인파 + 이벤트 드리프트 + 액면분할 fltRt + 거래정지)
    group_shocks: dict[tuple[str, int], float] = {}
    halt_days: set[tuple[str, int]] = set()
    for ev_day, _, g_name, ev_code, _, shock in scheduled_events:
        for offset in range(2, 23):
            group_shocks[(g_name, ev_day + offset)] = shock / 20.0
        if ev_code in ("REHAB_FILING", "AUDIT_NON_CLEAN"):
            halt_days.add((g_name, ev_day + 1))  # T+1 거래정지(체결 유예 검증)
    # 포워드 이벤트 충격 및 T+1 거래정지
    halt_days.add(("알파", 401))
    for offset in range(2, 24):
        group_shocks[("알파", 400 + offset)] = -0.012
        group_shocks[("델타", 404 + offset)] = +0.006

    fsc_stock_rows: list[dict[str, Any]] = []
    fwd_stock_by_date: dict[date, list[dict[str, Any]]] = {d: [] for d in fwd_days}
    fsc_index_rows: list[dict[str, Any]] = []
    fwd_index_by_date: dict[date, dict[str, Any]] = {}

    bench_val = 2500.0
    for di, dt in enumerate(all_days):
        b_ret = 0.0005 * math.sin(di / 7.0)
        bench_val = round(bench_val * (1.0 + b_ret), 2)
        b_row = {
            "basDt": dt.strftime("%Y%m%d"),
            "idxNm": "코스피",
            "clpr": str(bench_val),
            "fltRt": f"{b_ret * 100.0:.2f}",
        }
        if di < 400:
            fsc_index_rows.append(b_row)
        else:
            fwd_index_by_date[dt] = b_row

    for g_idx, (g_name, _) in enumerate(groups):
        for r_idx, c in enumerate(group_corps[g_name]):
            px = 20000.0 + (g_idx * 2000) + (r_idx * 500)
            for di, dt in enumerate(all_days):
                # 감마홀딩스 di=50에 2:1 액면분할(raw_close 반토막, fltRt=+0.50% 정상) 삽입
                is_split = g_name == "감마" and r_idx == 0 and di == 50
                is_halt = (g_name, di) in halt_days
                drift = group_shocks.get((g_name, di), 0.0)
                noise = 0.003 * math.sin((di + g_idx + r_idx) / 5.0)
                ret = 0.0 if is_halt else (0.005 if is_split else (drift + noise))
                if is_split:
                    px = round((px / 2.0) * (1.0 + ret), 0)
                else:
                    px = max(500.0, round(px * (1.0 + ret), 0))
                vol = 0 if is_halt else 150000
                item = {
                    "basDt": dt.strftime("%Y%m%d"),
                    "srtnCd": f"A{c['stock_code']}",  # 공공데이터포털 선행 'A' 포맷 검증
                    "itmsNm": c["corp_name"],
                    "clpr": str(int(px)),
                    "hipr": str(int(px * 1.01)),
                    "lopr": str(int(px * 0.99)),
                    "trqu": str(vol),
                    "fltRt": f"{ret * 100.0:.2f}",
                }
                if di < 400:
                    fsc_stock_rows.append(item)
                else:
                    fwd_stock_by_date[dt].append(item)

    return SyntheticRawDataset(
        corp_master=corp_master,
        disclosures=disclosures,
        hyslr_rows=hyslr_rows,
        otrcpr_rows=otrcpr_rows,
        exctv_rows=exctv_rows,
        majorstock_rows=majorstock_rows,
        fsc_stock_rows=fsc_stock_rows,
        fsc_index_rows=fsc_index_rows,
        forward_disclosures_by_date=fwd_disclosures,
        forward_stock_rows_by_date=fwd_stock_by_date,
        forward_index_by_date=fwd_index_by_date,
        forward_dates=fwd_days,
    )
