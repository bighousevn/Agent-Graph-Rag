"""Penalty frames (khung hình phạt) read from the text of each khoản.

A khoản of a crime article states the frame in words, e.g. "thì bị phạt tù từ
02 năm đến 06 năm" or "phạt tù 20 năm, tù chung thân hoặc tử hình". This
module turns that wording into numbers so rules (Điều 9, 27, 57) can be applied
without asking the LLM to compute anything.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional

_NUM = r"(\d{1,2})"
_UNIT = r"(năm|tháng)"

# "phạt tù từ 06 tháng đến 03 năm", "phạt tù từ 02 năm đến 06 năm"
_RANGE = re.compile(rf"phạt tù từ {_NUM} {_UNIT} đến {_NUM} {_UNIT}")
# "phạt tù đến 03 năm"
_UPTO = re.compile(rf"phạt tù đến {_NUM} {_UNIT}")
# "phạt tù 20 năm, tù chung thân hoặc tử hình"
_FIXED = re.compile(rf"phạt tù {_NUM} {_UNIT}(?! đến)")
_NON_CUSTODIAL = re.compile(rf"cải tạo không giam giữ (?:từ {_NUM} {_UNIT} )?đến {_NUM} {_UNIT}")

KIND_INDIVIDUAL = "ca_nhan"      # main frame for a natural person
KIND_LEGAL_ENTITY = "phap_nhan"  # "Pháp nhân thương mại phạm tội ... thì bị phạt"
KIND_ADDITIONAL = "bo_sung"      # "Người phạm tội còn có thể bị ..."
KIND_PREPARATION = "chuan_bi"    # "Người chuẩn bị phạm tội này ..." / "Người nào chuẩn bị ..."
KIND_OTHER = "khac"


def _months(n: str, unit: str) -> int:
    return int(n) * (12 if unit == "năm" else 1)


def khoan_kind(text: str) -> str:
    t = (text or "").strip().lower()
    if t.startswith("pháp nhân thương mại"):
        return KIND_LEGAL_ENTITY
    if t.startswith("người phạm tội còn có thể bị") or t.startswith("người phạm tội còn bị"):
        return KIND_ADDITIONAL
    if t.startswith("người chuẩn bị phạm tội") or (t.startswith("người nào chuẩn bị") and "nhằm" in t):
        return KIND_PREPARATION
    return KIND_INDIVIDUAL


def parse_frame(text: str) -> Optional[Dict]:
    """The main-penalty frame stated in one khoản, or None when the khoản states
    no penalty (a definition, or a list continued in its điểm)."""
    t = (text or "").lower()
    # Only the sentence that imposes the penalty ("thì bị ..." or the start for
    # khoản such as "Phạm tội ... thì bị phạt tù ..."); điểm texts never carry it.
    tail = t.split("thì bị", 1)[1] if "thì bị" in t else t
    frame: Dict = {"tu_min_thang": None, "tu_max_thang": None, "chung_than": "chung thân" in tail,
                   "tu_hinh": "tử hình" in tail, "cai_tao_max_thang": None,
                   "phat_tien": "phạt tiền" in tail, "canh_cao": "cảnh cáo" in tail}
    m = _RANGE.search(tail)
    if m:
        frame["tu_min_thang"] = _months(m.group(1), m.group(2))
        frame["tu_max_thang"] = _months(m.group(3), m.group(4))
    else:
        m = _UPTO.search(tail)
        if m:
            frame["tu_min_thang"] = 3  # Điều 38: tù có thời hạn tối thiểu 03 tháng
            frame["tu_max_thang"] = _months(m.group(1), m.group(2))
        else:
            m = _FIXED.search(tail)
            if m:
                frame["tu_min_thang"] = frame["tu_max_thang"] = _months(m.group(1), m.group(2))
    m = _NON_CUSTODIAL.search(tail)
    if m:
        frame["cai_tao_max_thang"] = _months(m.group(3), m.group(4))
    has_any = (frame["tu_max_thang"] is not None or frame["chung_than"] or frame["tu_hinh"]
               or frame["cai_tao_max_thang"] is not None or frame["phat_tien"] or frame["canh_cao"])
    return frame if has_any else None


def frame_text(frame: Dict) -> str:
    parts = []
    if frame.get("phat_tien"):
        parts.append("phạt tiền")
    if frame.get("cai_tao_max_thang"):
        parts.append(f"cải tạo không giam giữ đến {_fmt_months(frame['cai_tao_max_thang'])}")
    if frame.get("tu_max_thang") is not None:
        lo, hi = frame.get("tu_min_thang"), frame["tu_max_thang"]
        parts.append(f"tù từ {_fmt_months(lo)} đến {_fmt_months(hi)}" if lo and lo != hi else f"tù {_fmt_months(hi)}")
    if frame.get("chung_than"):
        parts.append("tù chung thân")
    if frame.get("tu_hinh"):
        parts.append("tử hình")
    return ", ".join(parts) or "không rõ"


def _fmt_months(m: Optional[int]) -> str:
    if m is None:
        return "?"
    if m % 12 == 0:
        return f"{m // 12:02d} năm"
    if m > 12:
        return f"{m // 12} năm {m % 12} tháng"
    return f"{m:02d} tháng"


def khoan_list(article: Dict) -> List[Dict]:
    """The khoản of an article; an article written as one paragraph (no
    numbered khoản, text in "preamble") counts as a single khoản 1."""
    k = article.get("khoan") or []
    if not k and (article.get("preamble") or "").strip():
        return [{"so": 1, "text": article["preamble"].strip(), "diem": []}]
    return k


def article_frames(khoan: List[Dict]) -> List[Dict]:
    """[{khoan, kind, frame, diem: [ky_hieu...]}] for each khoản of an article
    (structured as in data/processed/criminal_law_vn.json)."""
    out = []
    for k in khoan or []:
        text = k.get("text", "")
        out.append({
            "khoan": int(k["so"]),
            "kind": khoan_kind(text),
            "frame": parse_frame(text),
            "diem": [p.get("ky_hieu", "") for p in k.get("diem") or []],
        })
    return out


def top_of_frame_months(frame: Optional[Dict]) -> Optional[float]:
    """The highest penalty of a frame on one scale: months of imprisonment, with
    life imprisonment and death above any fixed term."""
    if not frame:
        return None
    if frame.get("tu_hinh"):
        return float("inf")
    if frame.get("chung_than"):
        return 10_000.0
    if frame.get("tu_max_thang") is not None:
        return float(frame["tu_max_thang"])
    return 0.0  # only fine, non-custodial reform or warning
