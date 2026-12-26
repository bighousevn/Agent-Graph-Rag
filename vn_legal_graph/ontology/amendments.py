"""Amendment history (Action events) read from the footnotes of a consolidated
text (văn bản hợp nhất, VBHN).

A VBHN marks every changed component with a footnote such as "Khoản này được
sửa đổi, bổ sung theo quy định tại khoản 3 Điều 1 của Luật số 12/2017/QH14 ...,
có hiệu lực kể từ ngày 01 tháng 01 năm 2018." Following the LRMoo-style model
of SAT-Graph RAG (de Martim, arXiv:2505.00039), each footnote becomes an Action
that ends one temporal version of the component and starts the next one on
the effective date. The VBHN holds only the newest wording, so the earlier
versions exist as dated boundaries, not as text.
"""
from __future__ import annotations

import re
import zipfile
from pathlib import Path
from typing import Dict, Iterable, List, Optional

_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

_ARTICLE = re.compile(r"^Điều (\d+)([a-zđ]?)\.")
_KHOAN = re.compile(r"^(\d{1,2})\.\s")
_DIEM = re.compile(r"^([a-zđ])\)\s")
_LAW = re.compile(r"(Luật|Nghị quyết) số (\d+/\d{4}/QH\d+)")
_EFFECTIVE = re.compile(r"có hiệu lực (?:thi hành )?(?:kể )?từ ngày (\d{1,2}) tháng (\d{1,2}) năm (\d{4})")
_LEVELS = (("Điều này", "dieu"), ("Khoản này", "khoan"), ("Điểm này", "diem"), ("Đoạn này", "doan"),
           ("Cụm từ", "cum_tu"), ("Tên", "ten"), ("Chương", "chuong"), ("Mục", "muc"))
_ACTIONS = (("bãi bỏ", "bai_bo"), ("thay thế", "thay_the"), ("sửa đổi", "sua_doi"), ("bổ sung", "bo_sung"),
            ("đính chính", "dinh_chinh"))


def _member(z: zipfile.ZipFile, name: str) -> Optional[str]:
    for n in z.namelist():
        if n.replace("\\", "/").endswith(name):
            return n
    return None


def _text(el) -> str:
    return "".join(t.text or "" for t in el.iter(f"{_W}t"))


def parse_footnote(text: str) -> Dict:
    """{level, action, source, effective (YYYY-MM-DD) or None, text}."""
    t = " ".join((text or "").split())
    level = next((code for word, code in _LEVELS if t.startswith(word)), "khac")
    action = next((code for word, code in _ACTIONS if word in t[:160]), "khac")
    law = _LAW.search(t)
    eff = _EFFECTIVE.search(t)
    return {
        "level": level,
        "action": action,
        "source": f"{law.group(1)} số {law.group(2)}" if law else None,
        "effective": f"{int(eff.group(3)):04d}-{int(eff.group(2)):02d}-{int(eff.group(1)):02d}" if eff else None,
        "text": t[:400],
    }


def footnote_actions(docx_path: Path) -> Dict[str, List[Dict]]:
    """{"<article><suffix>": [action, ...]} for one VBHN .docx, each action with
    the khoản / điểm it sits in (None for the article itself)."""
    import xml.etree.ElementTree as ET

    with zipfile.ZipFile(docx_path) as z:
        doc_name, fn_name = _member(z, "word/document.xml"), _member(z, "word/footnotes.xml")
        if not doc_name or not fn_name:
            return {}
        notes = {}
        for fn in ET.fromstring(z.read(fn_name)).iter(f"{_W}footnote"):
            notes[fn.get(f"{_W}id")] = _text(fn)
        body = ET.fromstring(z.read(doc_name))
    out: Dict[str, List[Dict]] = {}
    article = khoan = diem = None
    for p in body.iter(f"{_W}p"):
        para = _text(p).strip()
        m = _ARTICLE.match(para)
        if m:
            article, khoan, diem = f"{m.group(1)}{m.group(2)}", None, None
        elif article:
            mk, md = _KHOAN.match(para), _DIEM.match(para)
            if mk:
                khoan, diem = int(mk.group(1)), None
            elif md:
                diem = md.group(1)
        if not article:
            continue
        for ref in p.iter(f"{_W}footnoteReference"):
            note = notes.get(ref.get(f"{_W}id"))
            if not note:
                continue
            act = parse_footnote(note)
            if act["source"] is None:
                continue  # notes on the basis for enactment, not on a change
            act.update({"khoan": khoan, "diem": diem})
            out.setdefault(article, []).append(act)
    return out


def merge_actions(parts: Iterable[Dict[str, List[Dict]]]) -> Dict[str, List[Dict]]:
    merged: Dict[str, List[Dict]] = {}
    for part in parts:
        for art, acts in part.items():
            merged.setdefault(art, []).extend(acts)
    return merged


def versions_from_actions(actions: List[Dict], base_start: str) -> List[Dict]:
    """Temporal versions of one component: [{valid_from, valid_to, actions}],
    the first starting at base_start (the code's own entry into force) and one
    more after each distinct effective date. valid_to is exclusive; None = open."""
    dates = sorted({a["effective"] for a in actions if a.get("effective") and a["effective"] > base_start})
    bounds = [base_start] + dates
    out = []
    for i, start in enumerate(bounds):
        end = bounds[i + 1] if i + 1 < len(bounds) else None
        out.append({"valid_from": start, "valid_to": end,
                    "actions": [a for a in actions if a.get("effective") == start]})
    return out
