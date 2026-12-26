"""LLM fact extraction for the symbolic engine (Logic-LM "problem formulator").

The LLM fills a fixed JSON form; every fact must carry a verbatim quote from
the question, and facts whose quote is not in the question are dropped, so the
engine never reasons from an invented fact. An answer that is not valid JSON
gets one retry with the parse error (Logic-LM self-refinement).
"""
from __future__ import annotations

import json
import re
import unicodedata
from typing import Callable, Dict, List, Optional, Sequence

from ..ontology.penalty import KIND_INDIVIDUAL, article_frames, frame_text
from ..prompts.vi import SYMBOLIC_FACTS_PROMPT
from .engine import article_structure, node_attrs

ASKED_CODES = ("khung_hinh_phat", "thoi_hieu", "tuoi_chiu_trach_nhiem", "giai_doan_pham_toi",
               "tong_hop_hinh_phat", "phap_nhan", "hieu_luc_theo_thoi_gian")
_SUBJECTS = ("ca_nhan", "phap_nhan_thuong_mai")
_STAGES = ("chuan_bi", "chua_dat", "hoan_thanh")
_SENTENCES = ("tu_co_thoi_han", "cai_tao_khong_giam_giu", "tu_chung_than", "tu_hinh")


def element_list(g, entries: Sequence[str], max_chars: int = 220) -> str:
    """The Chain-of-Logic element list shown to the LLM: each điểm of each
    individual penalty khoản, plus khoản ≥ 2 that state their condition inline."""
    blocks = []
    for entry in entries:
        art = article_structure(g, entry)
        if not art:
            continue
        lines = [f"Điều {entry}. {art.get('title', '')}"]
        kinds = {f["khoan"]: f for f in article_frames(art.get("khoan") or [])}
        for k in art.get("khoan") or []:
            so = int(k["so"])
            f = kinds.get(so)
            if not f or f["kind"] != KIND_INDIVIDUAL or not f["frame"]:
                continue
            head = f"  Khoản {so} ({frame_text(f['frame'])})"
            if k.get("diem"):
                lines.append(head + ":")
                for p in k["diem"]:
                    lines.append(f"    {so}.{p['ky_hieu']}) {p['text'][:max_chars]}")
            elif so > 1:
                lines.append(f"{head}: [{so}] {k['text'][:max_chars]}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) or "(không có)"


def build_facts_prompt(g, question: str, entries: Sequence[str], ref_label: str) -> str:
    return SYMBOLIC_FACTS_PROMPT.format(ref_date=ref_label, question=question, elements=element_list(g, entries))


def _norm(s: str) -> str:
    s = unicodedata.normalize("NFC", (s or "").lower())
    return " ".join(re.findall(r"[0-9a-zà-ỹđ]+", s))


def quote_in_question(quote: str, question: str) -> bool:
    """True when the quote is in the question (ignoring case, punctuation and
    spacing), or when at least 80% of its words are and it is short."""
    q, src = _norm(quote), _norm(question)
    if not q:
        return False
    if q in src:
        return True
    words = q.split()
    src_words = set(src.split())
    return len(words) <= 25 and sum(w in src_words for w in words) >= 0.8 * len(words)


def _parse(text: str) -> Optional[Dict]:
    first, last = (text or "").find("{"), (text or "").rfind("}")
    if first == -1 or last < first:
        return None
    try:
        obj = json.loads(text[first:last + 1])
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def _valid_codes(g, entry: str) -> set:
    art = article_structure(g, entry) or {}
    out = set()
    for k in art.get("khoan") or []:
        so = int(k["so"])
        out.add(str(so))
        out |= {f"{so}.{p['ky_hieu']}" for p in k.get("diem") or []}
    return out


def validate_facts(raw: Optional[Dict], question: str, g, entries: Sequence[str]) -> Dict:
    """Keep only well-formed facts whose quote is in the question."""
    raw = raw or {}
    out: Dict = {"van_de_hoi": [c for c in raw.get("van_de_hoi") or [] if c in ASKED_CODES], "bo_loai": []}

    def keep(name: str, allowed=None, numeric=False):
        v = raw.get(name) or {}
        if not isinstance(v, dict):  # e.g. a list of ages for several people: not one fact
            out["bo_loai"].append(f"{name}: không đúng dạng ({type(v).__name__})")
            return
        val, quote = v.get("gia_tri"), str(v.get("trich") or "")
        if val in (None, "", "null"):
            return
        if allowed and val not in allowed:
            out["bo_loai"].append(f"{name}: giá trị không hợp lệ {val!r}")
            return
        if numeric and not isinstance(val, (int, float)):
            try:
                val = float(str(val).replace(",", "."))
            except ValueError:
                out["bo_loai"].append(f"{name}: không phải số {val!r}")
                return
        if not quote_in_question(quote, question):
            out["bo_loai"].append(f"{name}: trích dẫn không có trong câu hỏi {quote[:60]!r}")
            return
        out[name] = {**v, "gia_tri": val, "trich": quote}

    keep("chu_the", _SUBJECTS)
    keep("ngay_sinh")
    keep("tuoi", numeric=True)
    keep("ngay_thuc_hien_hanh_vi")
    keep("giai_doan", _STAGES)
    sentences = []
    for s in raw.get("hinh_phat_da_tuyen") or []:
        if not isinstance(s, dict) or s.get("loai") not in _SENTENCES:
            continue
        if not quote_in_question(str(s.get("trich") or ""), question):
            out["bo_loai"].append(f"hinh_phat_da_tuyen: trích dẫn không có trong câu hỏi {str(s.get('trich'))[:60]!r}")
            continue
        if s["loai"] in ("tu_co_thoi_han", "cai_tao_khong_giam_giu"):
            try:
                s = {**s, "so_thang": float(s.get("so_thang"))}
            except (TypeError, ValueError):
                continue
        sentences.append(s)
    out["hinh_phat_da_tuyen"] = sentences
    arts = []
    wanted = {str(e) for e in entries}
    for a in raw.get("dieu_luat") or []:
        if not isinstance(a, dict) or str(a.get("dieu")) not in wanted:
            continue
        codes = _valid_codes(g, str(a["dieu"]))
        elems = []
        for e in a.get("diem") or []:
            if not isinstance(e, dict) or str(e.get("ma")) not in codes or e.get("ket_qua") not in ("dung", "chua_ro"):
                continue
            if e["ket_qua"] == "dung" and not quote_in_question(str(e.get("trich") or ""), question):
                out["bo_loai"].append(f"tình tiết {e.get('ma')}: trích dẫn không có trong câu hỏi")
                e = {**e, "ket_qua": "chua_ro"}
            elems.append({"ma": str(e["ma"]), "ket_qua": e["ket_qua"], "trich": str(e.get("trich") or "")})
        arts.append({"dieu": str(a["dieu"]), "diem": elems})
    out["dieu_luat"] = arts
    return out


def extract_facts(g, question: str, entries: Sequence[str], ref_label: str,
                  generate: Callable[..., str], max_tokens: int = 1500) -> Dict:
    prompt = build_facts_prompt(g, question, entries, ref_label)
    raw_text = generate(prompt, max_tokens=max_tokens, think=None)
    parsed = _parse(raw_text)
    retried = False
    if parsed is None:
        retried = True
        fix = (prompt + "\n\nLần trước bạn trả về nội dung không phải JSON hợp lệ. Chỉ trả về đúng một đối tượng JSON "
               "theo mẫu trên.")
        raw_text = generate(fix, max_tokens=max_tokens, think=None)
        parsed = _parse(raw_text)
    facts = validate_facts(parsed, question, g, entries)
    facts["_raw"] = raw_text[:4000]
    facts["_json_loi"] = parsed is None
    facts["_thu_lai"] = retried
    return facts


def crime_entries_from(g, nodes: Sequence[str], limit: int = 2) -> List[str]:
    """BLHS articles about specific crimes (Phần thứ hai) among the answer's laws."""
    out = []
    for n in nodes:
        d = node_attrs(g, n)
        if not d or d.get("bo_luat", "BLHS") != "BLHS" or d.get("phan") != "Phần thứ hai":
            continue
        e = f"{d['entry']}{d.get('suffix') or ''}"
        if e not in out:
            out.append(e)
        if len(out) >= limit:
            break
    return out
