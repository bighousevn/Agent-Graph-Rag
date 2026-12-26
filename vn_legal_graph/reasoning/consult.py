"""Consultation-style reasoning after JurisMA (Lu et al., "From Query to
Counsel: Structured Reasoning with a Multi-Agent Framework and Dataset for
Legal Consultation", ACL 2026), without its DPO training:

1. Element Agent: the question becomes a structured sheet (characters,
   events with time and figures, relations, stage of the case, what the
   asker wants, key facts, legal issues, facts still missing). The sheet is
   context for the answer prompt; it states no legal conclusion, unlike the
   symbolic engine (engine.py), whose "proven" conclusions hurt when a fact
   was mapped to the wrong point.
2. Draft, then LawSearch: after the first answer, the LLM names the legal
   bases the draft needs but the documents lack; they are looked up in the
   graph and the answer is rewritten once with them (JurisMA's Manager loop,
   one round).

The "con_thieu" field (facts that would change the answer) follows the work
on underspecified consultations (LeCoDe 2025; Intelligent Legal Assistant,
WWW 2025 Companion): the answer prompt is asked to answer case by case and
ask for those facts.
"""
from __future__ import annotations

import json
from typing import Callable, Dict, List, Optional

from ..prompts.vi import CONSULT_ELEMENTS_PROMPT, CONSULT_LAW_SEARCH_PROMPT

CODES = ("BLHS", "BLTTHS", "THAHS", "BLDS", "XLVPHC")
_LIST_FIELDS = ("quan_he", "nguoi_hoi_muon", "tinh_tiet_then_chot", "van_de_phap_ly", "con_thieu")


def _parse(text: str) -> Optional[Dict]:
    first, last = (text or "").find("{"), (text or "").rfind("}")
    if first == -1 or last < first:
        return None
    try:
        obj = json.loads(text[first:last + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _clean_list(v, limit: int = 6) -> List[str]:
    if not isinstance(v, list):
        return []
    out = []
    for x in v:
        s = " ".join(str(x).split()) if x is not None else ""
        if s and s.lower() not in ("null", "none", "không có") and s not in out:
            out.append(s[:240])
    return out[:limit]


def clean_elements(raw: Optional[Dict]) -> Dict:
    raw = raw or {}
    out: Dict = {}
    people = []
    for p in raw.get("nhan_vat") or []:
        if isinstance(p, dict) and (p.get("vai") or p.get("thong_tin")):
            people.append({"vai": str(p.get("vai") or "")[:80], "thong_tin": str(p.get("thong_tin") or "")[:200]})
    out["nhan_vat"] = people[:6]
    events = []
    for e in raw.get("su_kien") or []:
        if isinstance(e, dict) and e.get("hanh_vi"):
            events.append({k: (str(e.get(k))[:240] if e.get(k) not in (None, "", "null") else None)
                           for k in ("hanh_vi", "thoi_diem", "hau_qua_so_lieu")})
    out["su_kien"] = events[:6]
    stage = raw.get("giai_doan_xu_ly")
    out["giai_doan_xu_ly"] = str(stage)[:200] if stage not in (None, "", "null") else None
    for k in _LIST_FIELDS:
        out[k] = _clean_list(raw.get(k), 3 if k == "con_thieu" else 6)
    return out


def extract_elements(question: str, generate: Callable[..., str], max_tokens: int = 1200) -> Dict:
    raw = generate(CONSULT_ELEMENTS_PROMPT.format(question=question), max_tokens=max_tokens, think=None)
    parsed = _parse(raw)
    el = clean_elements(parsed)
    el["_json_loi"] = parsed is None
    return el


def render_elements(el: Optional[Dict]) -> str:
    """The sheet as the block put before the answer prompt ("" when empty)."""
    if not el or el.get("_json_loi"):
        return ""
    lines = []
    for p in el.get("nhan_vat") or []:
        lines.append(f"- Nhân vật: {p['vai']}" + (f" — {p['thong_tin']}" if p.get("thong_tin") else ""))
    for e in el.get("su_kien") or []:
        extra = "; ".join(x for x in (e.get("thoi_diem"), e.get("hau_qua_so_lieu")) if x)
        lines.append(f"- Sự kiện: {e['hanh_vi']}" + (f" ({extra})" if extra else ""))
    for label, key in (("Quan hệ", "quan_he"), ("Người hỏi muốn", "nguoi_hoi_muon"),
                       ("Tình tiết then chốt", "tinh_tiet_then_chot"), ("Vấn đề pháp lý", "van_de_phap_ly")):
        if el.get(key):
            lines.append(f"- {label}: " + "; ".join(el[key]))
    if el.get("giai_doan_xu_ly"):
        lines.append(f"- Giai đoạn xử lý: {el['giai_doan_xu_ly']}")
    if el.get("con_thieu"):
        lines.append("- Tình tiết còn thiếu: " + "; ".join(el["con_thieu"]))
    if not lines:
        return ""
    head = ("PHIẾU YẾU TỐ TÌNH HUỐNG (hệ thống trích từ câu hỏi để hiểu đúng tình huống; không phải kết luận pháp lý; "
            "chỗ nào khác với câu hỏi thì theo câu hỏi):")
    tail = []
    if el.get("con_thieu"):
        tail.append("Nếu tình tiết còn thiếu có thể làm thay đổi kết luận, trả lời theo từng trường hợp và đề nghị "
                    "người hỏi cung cấp thêm các tình tiết đó.")
    return "\n".join([head, *lines, *tail])


def plan_law_search(question: str, elements_text: str, shown_labels: List[str], draft: str,
                    generate: Callable[..., str], max_tokens: int = 600) -> Dict:
    """{"can_them": [{"van_ban", "dieu", "noi_dung"}], "_json_loi": bool}."""
    prompt = CONSULT_LAW_SEARCH_PROMPT.format(
        question=question, elements=elements_text or "(không có)",
        shown="\n".join(f"- {x}" for x in shown_labels) or "(không có)", draft=draft or "(trống)")
    parsed = _parse(generate(prompt, max_tokens=max_tokens, think=None))
    needs = []
    for n in (parsed or {}).get("can_them") or []:
        if not isinstance(n, dict):
            continue
        code = str(n.get("van_ban") or "").upper().strip()
        art = n.get("dieu")
        try:
            art = str(int(art)) if art not in (None, "", "null") else None
        except (TypeError, ValueError):
            art = None
        content = " ".join(str(n.get("noi_dung") or "").split())[:160]
        if content or art:
            needs.append({"van_ban": code if code in CODES else None, "dieu": art, "noi_dung": content})
    return {"can_them": needs[:3], "_json_loi": parsed is None}
