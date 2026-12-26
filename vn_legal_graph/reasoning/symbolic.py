"""Deterministic symbolic pre-calculator & statutory invariants (SymbCoT / Logic-LM).

Computes exact boundary math and surfaces invariant Vietnamese criminal-law
rules *before* the LLM reasons, eliminating arithmetic and hard-rule errors
at zero LLM cost.
"""
from __future__ import annotations

import datetime
import re
from typing import Dict, List, Optional, Tuple

# Exhaustive list of BLHS articles whose KHOẢN 1 ONLY is prosecuted on victim
# request under Điều 155 khoản 1 BLTTHS, as worded in the BLTTHS text the graph
# is built from ("khoản 1 các điều 134, 135, 136, 138, 139, 141, 143, 155 và
# 156"). Điều 226 was in the 2015 wording but is not in the current one; the
# old list kept it (tests/test_symbolic.py checks this against the graph).
BLTTHS_155_K1_CRIMES = frozenset({134, 135, 136, 138, 139, 141, 143, 155, 156})

_MONTH_UNIT = r"(?:tháng|thg|th)"
_YEAR_UNIT = r"(?:năm|nam)"

_SENTENCE_TOTAL_RE = re.compile(
    rf"(?:tuyên\s+án|mức\s+án|bị\s+án|phạt\s+tù|án\s+tù)\s*(?:là\s*)?(\d+(?:[.,]\d+)?)\s*({_MONTH_UNIT}|{_YEAR_UNIT})",
    re.I,
)
_SENTENCE_SERVED_RE = re.compile(
    rf"(?:đã\s*)?(?:chấp\s+hành|tạm\s+giam|giam|ở\s+tù)\s*(?:được|đc|dc)?\s*(\d+(?:[.,]\d+)?)\s*({_MONTH_UNIT}|{_YEAR_UNIT})",
    re.I,
)

_APPEAL_DAYS_RE = re.compile(
    r"(?:mới\s*(?:xử|sử)\s*(?:xong|song)|tuyên\s+án|sau\s+khi\s+(?:xử|sử|tuyên\s+án)|kháng\s+cáo\s+sau)"
    r"[^\d\n]{0,25}(\d{1,3})\s*ngày",
    re.I,
)

_BIRTH_MY_RE = re.compile(
    r"sinh\s*(?:vào\s*)?(?:ngày\s*\d{1,2}\s*[/\-]\s*)?(?:tháng\s*)?(\d{1,2})\s*[/\-]\s*((?:19|20)\d{2})",
    re.I,
)
_BIRTH_Y_RE = re.compile(r"sinh\s*(?:vào\s*)?(?:năm\s*)?((?:19|20)\d{2})\b", re.I)
_PREGNANT_RE = re.compile(r"(?:có\s+thai|mang\s+thai|bầu)\s*(?:được\s*|khoảng\s*)?(\d{1,2})\s*tháng", re.I)

_MULT_USD_RE = re.compile(
    r"(\d{1,4})\s*người[^\d\n]{0,30}(?:mỗi\s+người|x|×|\*)?\s*(\d{1,3}(?:[.,]\d{3})+|\d+)\s*(?:usd|đô(?:\s*la)?|\$)",
    re.I,
)

_WITHDRAW_RE = re.compile(
    r"rút\s+đơn|bãi\s+nại|xin\s+không\s+khởi\s+tố|không\s+kiện\s+cáo|hòa\s+giải|hoà\s+giải",
    re.I,
)
_BLHS_ARTICLE_RE = re.compile(r"(?:BLHS|Bộ luật Hình sự)[^\d]{0,12}Điều\s+(\d{1,3})", re.I)
_CLAUSE_SPLIT_RE = re.compile(r"(?:^|\n)\s*(\d{1,2})\.\s+")


def _to_float(s: str) -> float:
    return float(s.replace(",", "."))


def _to_months(val: float, unit: str) -> float:
    return val * 12.0 if re.match(_YEAR_UNIT, unit, re.I) else val


def check_sentence_reduction_ratio(question: str) -> Optional[Dict]:
    """Check Điều 63 khoản 1 BLHS 1/3 minimum served-time boundary."""
    m_tot = _SENTENCE_TOTAL_RE.search(question)
    m_srv = _SENTENCE_SERVED_RE.search(question)
    if not m_tot or not m_srv:
        return None
    total_m = _to_months(_to_float(m_tot.group(1)), m_tot.group(2))
    served_m = _to_months(_to_float(m_srv.group(1)), m_srv.group(2))
    if total_m <= 0 or served_m <= 0 or served_m > total_m:
        return None
    one_third = total_m / 3.0
    reached = served_m + 1e-9 >= one_third
    status = "ĐÃ ĐẠT" if reached else "CHƯA ĐẠT"
    boundary_note = (
        f"{served_m:g} >= {one_third:g} là ĐÃ ĐẠT, KHÔNG viết chưa đủ"
        if abs(served_m - one_third) < 1e-6
        else f"{served_m:g} vs {one_third:.2f}"
    )
    fact = (
        f"[Toán học Điều 63 BLHS] Tổng án = {total_m:g} tháng; 1/3 thời hạn = {one_third:.2f} tháng; "
        f"đã chấp hành = {served_m:g} tháng ({served_m / total_m * 100:.1f}%) → "
        f"{status} mốc tối thiểu ít nhất 1/3 thời hạn để xét giảm án lần đầu ({boundary_note})."
    )
    return {
        "total_months": total_m,
        "served_months": served_m,
        "one_third_months": one_third,
        "reached_one_third": reached,
        "fact": fact,
    }


def check_appeal_window(question: str) -> Optional[Dict]:
    """Check Điều 333 khoản 1 BLTTHS 15-day appeal window."""
    m = _APPEAL_DAYS_RE.search(question)
    if not m:
        return None
    days = int(m.group(1))
    if days <= 0 or days > 365:
        return None
    within = days <= 15
    # Điều 333 khoản 1: for a defendant or party absent at the hearing the 15
    # days run from receipt of the judgment or its posting, not from the
    # pronouncement; the question rarely says which, so the fact says both.
    absent_note = (
        " Lưu ý: nếu bị cáo/đương sự VẮNG MẶT tại phiên tòa thì 15 ngày tính từ ngày họ nhận được bản án "
        "hoặc ngày bản án được niêm yết (Điều 333 khoản 1 BLTTHS)."
    )
    if within:
        fact = (
            f"[Thời hạn Điều 333 BLTTHS] Bản án sơ thẩm mới tuyên {days} ngày (<= 15 ngày) → "
            f"VẪN TRONG thời hạn kháng cáo (15 ngày kể từ ngày tuyên án), nên bản án có thể CHƯA có hiệu lực pháp luật "
            f"(chưa đương nhiên chuyển sang cưỡng chế thi hành án ngay nếu chưa hết hạn kháng cáo/kháng nghị)."
        )
    else:
        fact = (
            f"[Thời hạn Điều 333 & 335 BLTTHS] Đã quá {days} ngày (> 15 ngày kể từ ngày tuyên án) → "
            f"nếu người kháng cáo có mặt khi tuyên án thì đã hết thời hạn kháng cáo thông thường; chỉ được xem xét "
            f"kháng cáo quá hạn theo Điều 335 BLTTHS nếu có lý do bất khả kháng hoặc trở ngại khách quan."
        )
    fact += absent_note
    return {"days_since_judgment": days, "within_15_days": within, "fact": fact}


def check_birth_age_and_pregnancy(
    question: str, ref_year: int, ref_month: int
) -> List[Dict]:
    """Compute exact age at reference date and (if pregnant) at time of act."""
    out: List[Dict] = []
    preg_m = _PREGNANT_RE.search(question)
    preg_months = int(preg_m.group(1)) if preg_m else 0

    act_total_m = ref_year * 12 + ref_month - preg_months
    act_year, act_month = divmod(act_total_m - 1, 12)
    act_month += 1

    seen_spans: List[Tuple[int, int]] = []
    for m in _BIRTH_MY_RE.finditer(question):
        bm, by = int(m.group(1)), int(m.group(2))
        if not (1 <= bm <= 12 and 1940 <= by <= ref_year):
            continue
        seen_spans.append(m.span())
        age_now = (ref_year * 12 + ref_month - (by * 12 + bm)) / 12.0
        age_act = (act_total_m - (by * 12 + bm)) / 12.0
        # 14 is the age of criminal liability (BLHS Điều 12 khoản 2); 13 and 16
        # are victim-age marks (Điều 142, 145). The old "13 to under 16"
        # bracket hid the 14 mark.
        bracket_act = (
            "dưới 13 tuổi" if age_act < 13 else
            "từ đủ 13 đến dưới 14 tuổi" if age_act < 14 else
            "từ đủ 14 đến dưới 16 tuổi" if age_act < 16 else
            "từ đủ 16 đến dưới 18 tuổi" if age_act < 18 else
            "từ đủ 18 tuổi trở lên"
        )
        extra = (
            f"; trừ {preg_months} tháng mang thai → thời điểm hành vi khoảng tháng {act_month}/{act_year}, tuổi ≈ {age_act:.2f} ({bracket_act})"
            if preg_months else f" ({bracket_act})"
        )
        fact = f"[Tính tuổi] Sinh tháng {bm}/{by}: đến tháng {ref_month}/{ref_year} là {age_now:.2f} tuổi{extra}."
        out.append({
            "birth_year": by,
            "birth_month": bm,
            "age_now": round(age_now, 2),
            "age_at_act": round(age_act, 2),
            "bracket_at_act": bracket_act,
            "fact": fact,
        })

    for m in _BIRTH_Y_RE.finditer(question):
        ms, me = m.span()
        if any(s <= ms and me <= e for s, e in seen_spans):
            continue
        by = int(m.group(1))
        if not (1940 <= by <= ref_year):
            continue
        age_approx = ref_year - by
        if 10 <= age_approx <= 25:
            fact = (
                f"[Tính tuổi] Sinh năm {by}: đến tháng {ref_month}/{ref_year} khoảng {age_approx - 1}–{age_approx} tuổi "
                f"(cần đối chiếu chính xác ngày/tháng sinh với mốc 13, 14, 16, 18 tuổi tại thời điểm hành vi)."
            )
            out.append({"birth_year": by, "age_approx": age_approx, "fact": fact})
    return out


def check_multiplied_amounts(question: str) -> List[Dict]:
    """Compute N people x amount USD so LLM does not forget multiplication."""
    out: List[Dict] = []
    for m in _MULT_USD_RE.finditer(question):
        n_people = int(m.group(1))
        raw_amt = m.group(2).replace(".", "").replace(",", "")
        amt = int(raw_amt)
        if n_people >= 2 and amt >= 100:
            total_usd = n_people * amt
            est_vnd = total_usd * 25_000
            if est_vnd >= 1_000_000_000:
                vnd_s = f"~{est_vnd / 1_000_000_000:.2f} tỷ đồng"
            else:
                vnd_s = f"~{est_vnd / 1_000_000:.1f} triệu đồng"
            if est_vnd >= 500_000_000:
                bracket = ", vượt mốc 500 triệu đồng"
            elif est_vnd >= 200_000_000:
                bracket = ", thuộc khoảng từ 200 triệu đến dưới 500 triệu đồng"
            elif est_vnd >= 50_000_000:
                bracket = ", thuộc khoảng từ 50 triệu đến dưới 200 triệu đồng"
            else:
                bracket = ""
            fact = (
                f"[Tổng giá trị tài sản] {n_people} người × {amt:,} USD = {total_usd:,} USD "
                f"(ước tính {vnd_s} theo tỷ giá tham khảo 25.000đ/USD{bracket})."
            )
            out.append({"n": n_people, "unit_usd": amt, "total_usd": total_usd, "est_vnd": est_vnd, "fact": fact})
    return out


def check_victim_withdrawal_rule(question: str, shown_laws: Dict[str, str]) -> Optional[Dict]:
    """Provide exact Điều 155 khoản 1 BLTTHS eligibility for shown BLHS crimes."""
    if not _WITHDRAW_RE.search(question):
        return None
    blhs_arts: List[int] = []
    for label in shown_laws:
        m = _BLHS_ARTICLE_RE.search(label)
        if m:
            num = int(m.group(1))
            if num >= 108 and num not in blhs_arts:
                blhs_arts.append(num)
    if not blhs_arts:
        return None

    eligible = [a for a in blhs_arts if a in BLTTHS_155_K1_CRIMES]
    non_eligible = [a for a in blhs_arts if a not in BLTTHS_155_K1_CRIMES]
    parts = []
    if eligible:
        arts_s = ", ".join(f"Điều {a}" for a in eligible)
        parts.append(
            f"THUỘC diện khởi tố theo yêu cầu bị hại (Điều 155 khoản 1 BLTTHS — CHỈ áp dụng cho KHOẢN 1, "
            f"nếu rút đơn tự nguyện thì đình chỉ; từ khoản 2 trở lên KHÔNG đình chỉ): {arts_s}."
        )
    if non_eligible:
        arts_s = ", ".join(f"Điều {a}" for a in non_eligible)
        parts.append(
            f"KHÔNG thuộc Điều 155 BLTTHS (bị hại rút đơn/bãi nại KHÔNG làm chấm dứt hoặc không khởi tố vụ án, "
            f"chỉ là tình tiết giảm nhẹ theo Điều 51 BLHS / NQ 04/2025): {arts_s}."
        )
    return {
        "eligible_k1": eligible,
        "non_eligible": non_eligible,
        "fact": "[Quy tắc cứng Điều 155 BLTTHS] " + " ".join(parts),
    }


def parse_article_clause_roles(shown_laws: Dict[str, str]) -> List[Dict]:
    """Inspect shown BLHS articles and flag accessory-penalty or preparation clauses
    so the model does not hallucinate main prison brackets for them (e.g., Đ251 k5)."""
    notes: List[Dict] = []
    for label, text in shown_laws.items():
        if not _BLHS_ARTICLE_RE.search(label):
            continue
        matches = list(_CLAUSE_SPLIT_RE.finditer(text))
        if not matches:
            continue
        for idx, m in enumerate(matches):
            k_num = int(m.group(1))
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(text)
            body = text[start:end].strip()
            low = body.lower()
            if "người phạm tội còn có thể bị phạt tiền" in low or "hình phạt bổ sung" in low:
                notes.append({
                    "label": label,
                    "clause": k_num,
                    "role": "hinh_phat_bo_sung",
                    "fact": (
                        f"[Cấu trúc {label}] Khoản {k_num} là HÌNH PHẠT BỔ SUNG (phạt tiền/cấm đảm nhiệm chức vụ/tịch thu tài sản), "
                        f"KHÔNG phải khung hình phạt tù chính."
                    ),
                })
    return notes


def check_procedural_invariants(question: str, shown_laws: Dict[str, str]) -> List[str]:
    """Return targeted, non-redundant Vietnamese criminal-law invariants triggered
    by the question's legal topic."""
    q = question.lower()
    invariants: List[str] = []

    # 1. Prosecution vs investigation authority (BLTTHS: VKS prosecutes, CQĐT investigates)
    if ("công an" in q or "cqđt" in q or "cơ quan điều tra" in q or "hồ sơ" in q) and any(
        w in q for w in ("giải quyết", "truy tố", "khởi tố", "chuyển lên", "tố giác", "điều tra")
    ):
        invariants.append(
            "[Thẩm quyền tố tụng] Công an / Cơ quan điều tra có thẩm quyền tiếp nhận tố giác, khởi tố vụ án/bị can và điều tra; "
            "VIỆN KIỂM SÁT mới có thẩm quyền ra quyết định TRUY TỐ (lập cáo trạng). KHÔNG viết công an ra quyết định truy tố."
        )

    # 2. Relative merit mitigation scope (BLHS Điều 51 khoản 1 điểm x vs khoản 2)
    if any(
        w in q for w in ("người có công", "công cách mạng", "liệt sĩ", "thương binh", "bệnh binh", "gia đình chính sách")
    ) and (
        any("Điều 51" in lbl for lbl in shown_laws)
        or any(w in q for w in ("giảm nhẹ", "tình tiết", "hình phạt", "án treo", "khởi tố", "xét xử", "tạm giam"))
    ):
        invariants.append(
            "[Quy tắc Điều 51 BLHS] Điểm x khoản 1 Điều 51 CHỈ áp dụng khi BẢN THÂN người phạm tội là người có công với cách mạng "
            "hoặc là cha, mẹ, vợ, chồng, con của liệt sĩ. Thân nhân khác có công cách mạng (ông/bà nội ngoại, hoặc thân nhân là thương/bệnh binh "
            "không thuộc diện cha, mẹ, vợ, chồng, con liệt sĩ) KHÔNG thuộc điểm x khoản 1, mà được Tòa án xem xét theo KHOẢN 2 Điều 51 BLHS."
        )

    # 3. Confusable crime guard: BLHS Điều 321 vs Điều 322
    if "đánh bạc" in q and "tổ chức đánh bạc" not in q and "gá bạc" not in q:
        invariants.append(
            "[Phân biệt tội danh] Câu hỏi hỏi về Tội đánh bạc (Điều 321 BLHS: khoản 2 là 03–07 năm tù), "
            "KHÔNG nhầm sang Tội tổ chức đánh bạc hoặc gá bạc (Điều 322 BLHS: khoản 2 là 05–10 năm tù)."
        )

    # 4. Confusable crime guard: BLHS Điều 171 (Cướp giật) vs Điều 168 (Cướp)
    if any(w in q for w in ("cướp giật", "điều 171")) or any("Điều 171" in lbl for lbl in shown_laws):
        invariants.append(
            "[Phân biệt cấu thành Điều 171 vs Điều 168] Tội cướp giật tài sản (Điều 171) là hành vi công khai, nhanh chóng chiếm đoạt "
            "tài sản rồi tẩu thoát — KHÔNG yêu cầu yếu tố dùng vũ lực (dùng vũ lực/đe dọa ngay tức khắc để chiếm đoạt là Tội cướp tài sản Điều 168). "
            "Không dùng vũ lực KHÔNG biến hành vi giật tài sản thành tranh chấp dân sự."
        )

    # 5. Confusable crime guard: BLHS Điều 341 (tài liệu giả) vs Điều 342 (tài liệu thật)
    if any(w in q for w in ("bằng giả", "giấy tờ giả", "tài liệu giả", "con dấu giả", "làm giả")) or any(
        "Điều 341" in lbl or "Điều 342" in lbl for lbl in shown_laws
    ):
        invariants.append(
            "[Phân biệt Điều 341 vs Điều 342] Mua/làm/sử dụng bằng cấp, giấy tờ GIẢ xét theo Điều 341 BLHS "
            "(Tội làm giả con dấu, tài liệu của cơ quan, tổ chức; tội sử dụng con dấu hoặc tài liệu giả), "
            "KHÔNG áp Điều 342 (chiếm đoạt, mua bán con dấu/tài liệu THẬT)."
        )

    # 6. Statutory criminal-vs-administrative threshold for property offenses (BLHS Đ173/174/175/178 vs NĐ 282)
    has_nd282 = any("282/2025" in lbl or "ND282" in lbl.upper() for lbl in shown_laws)
    has_prop_crime = any(
        "BLHS" in lbl and bool(re.search(r"\bĐiều\s+(?:173|174|175|178)\b", lbl))
        for lbl in shown_laws
    )
    if has_nd282 and has_prop_crime:
        invariants.append(
            "[Ranh giới hình sự – hành chính về tài sản] Theo BLHS, hành vi trộm cắp (Đ173), lừa đảo (Đ174), "
            "hủy hoại/cố ý làm hư hỏng tài sản (Đ178) có giá trị từ 2.000.000 đồng trở lên (hoặc từ 4.000.000 đồng "
            "trở lên đối với Đ175) cấu thành TỘI PHẠM HÌNH SỰ khi thỏa mãn đầy đủ dấu hiệu cấu thành tội phạm "
            "(lỗi cố ý đối với Đ178; thủ đoạn gian dối, bỏ trốn hoặc cố tình không trả dù có điều kiện đối với Đ175 — "
            "nếu chỉ là tranh chấp dân sự hoặc lỗi vô ý dưới 100 triệu đồng theo Đ180 thì không cấu thành các tội này); "
            "chỉ dưới ngưỡng giá trị (và không có tình tiết định tội đặc biệt khác) mới xử phạt hành chính theo Nghị định 282/2025/NĐ-CP."
        )

    return invariants


def build_symbolic_brief(
    question: str,
    shown_laws: Dict[str, str],
    ref_year: Optional[int] = None,
    ref_month: Optional[int] = None,
) -> Dict:
    """Run all deterministic symbolic calculators & statutory invariant checks."""
    today = datetime.date.today()
    ry = ref_year or today.year
    rm = ref_month or today.month

    structured: Dict = {}
    facts: List[str] = []

    ratio = check_sentence_reduction_ratio(question)
    if ratio:
        structured["sentence_ratio"] = ratio
        facts.append(ratio["fact"])

    appeal = check_appeal_window(question)
    if appeal:
        structured["appeal_window"] = appeal
        facts.append(appeal["fact"])

    ages = check_birth_age_and_pregnancy(question, ry, rm)
    if ages:
        structured["ages"] = ages
        facts.extend(a["fact"] for a in ages)

    amounts = check_multiplied_amounts(question)
    if amounts:
        structured["amounts"] = amounts
        facts.extend(a["fact"] for a in amounts)

    withdraw = check_victim_withdrawal_rule(question, shown_laws)
    if withdraw:
        structured["victim_withdrawal"] = withdraw
        facts.append(withdraw["fact"])

    clause_roles = parse_article_clause_roles(shown_laws)
    if clause_roles:
        structured["clause_roles"] = clause_roles
        facts.extend(c["fact"] for c in clause_roles)

    invariants = check_procedural_invariants(question, shown_laws)
    if invariants:
        structured["invariants"] = invariants
        facts.extend(invariants)

    text = ""
    if facts:
        text = "KIỂM CHỨNG SỐ LIỆU & QUY TẮC PHÁP LÝ BẮT BUỘC (tính toán chính xác — KHÔNG được mâu thuẫn):\n" + "\n".join(
            f"- {f}" for f in facts
        )
    return {"facts": facts, "structured": structured, "text": text}
