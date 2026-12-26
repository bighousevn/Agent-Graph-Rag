"""Chapter (Chương) of every Law node, from the parsed laws and the source .docx.

Law nodes kept only the article title ("Xóa án tích"), so an article of a
special chapter looked like a general rule: BLHS Điều 89 "Xóa án tích" is in
Chương XI (pháp nhân thương mại phạm tội), BLTTHS Điều 460 "Điều tra" in
Chương XXXI (thủ tục rút gọn). attach_chapters stores the chapter numeral,
its title and the part (Phần) on each Law node, so retrieval can keep those
chapters to questions about their subject (qa/scope.py) and the answer
prompt can show where an article sits.
"""
from __future__ import annotations

import glob
import html
import json
import os
import re
import zipfile
from typing import Dict, Iterable, List

CHAPTER_RE = re.compile(r"^Chương\s+([IVXLC]+)\s*$")

# code -> (parsed law file in data/processed, source .docx glob patterns in data/raw/law)
CODE_SOURCES = {
    "BLHS": ("law_to_crime_vn.json", ["*_BLHS_p*.docx"]),
    "BLTTHS": ("law_bltths_vn.json", ["*_BLTTHS.docx"]),
    "BLDS": ("law_blds_vn.json", ["*_BLDS.docx"]),
    "TGTG": ("law_tgtg_vn.json", ["*_TGTG.docx"]),
    "THAHS": ("law_thahs_vn.json", ["*_THAHS.docx"]),
    "TTLT01": ("law_ttlt01_vn.json", ["*_TTLT_*.docx"]),
    "ND250": ("law_nd250_vn.json", ["*_250_ND-CP.docx"]),
    "ND282": ("law_nd282_vn.json", ["*_282_ND-CP.docx"]),
    "XLVPHC": ("law_xlvphc_vn.json", ["*_XLVPHC.docx"]),
}


def docx_paragraphs(path: str) -> List[str]:
    """Non-empty paragraph texts. Falls back to reading word/document.xml
    directly: two VBHN files store their zip members with Windows
    backslashes ("word\\document.xml"), which python-docx cannot open."""
    try:
        from docx import Document

        return [p.text.strip() for p in Document(path).paragraphs if p.text.strip()]
    except Exception:  # noqa: BLE001 - any python-docx failure -> raw XML
        z = zipfile.ZipFile(path)
        name = next(n for n in z.namelist() if n.replace("\\", "/") == "word/document.xml")
        xml = z.read(name).decode("utf-8")
        out = []
        for para in re.findall(r"<w:p[ >].*?</w:p>", xml, re.S):
            text = html.unescape("".join(re.findall(r"<w:t[^>]*>(.*?)</w:t>", para, re.S))).strip()
            if text:
                out.append(text)
        return out


def chapter_titles(paragraphs: Iterable[str]) -> Dict[str, str]:
    """{"XI": "NHỮNG QUY ĐỊNH ĐỐI VỚI PHÁP NHÂN THƯƠNG MẠI PHẠM TỘI", ...}: the
    line after "Chương XI", plus the next one when the title wraps (upper
    case, not a new heading). First occurrence wins."""
    paras = list(paragraphs)
    titles: Dict[str, str] = {}
    for i, text in enumerate(paras):
        m = CHAPTER_RE.match(text)
        if not m or i + 1 >= len(paras):
            continue
        parts = [paras[i + 1]]
        if (i + 2 < len(paras) and paras[i + 2].isupper()
                and not paras[i + 2].startswith(("Điều", "Mục", "Chương", "Phần"))):
            parts.append(paras[i + 2])
        titles.setdefault(m.group(1), " ".join(" ".join(parts).split()))
    return titles


def chapter_index(processed_dir: str, raw_law_dir: str) -> Dict[tuple, Dict[str, str]]:
    """(code, article id lower-case) -> {"chuong", "chuong_title", "phan"}."""
    index: Dict[tuple, Dict[str, str]] = {}
    for code, (parsed, patterns) in CODE_SOURCES.items():
        path = os.path.join(processed_dir, parsed)
        if not os.path.exists(path):
            continue
        titles: Dict[str, str] = {}
        for pattern in patterns:
            for docx_path in sorted(glob.glob(os.path.join(raw_law_dir, pattern))):
                for k, v in chapter_titles(docx_paragraphs(docx_path)).items():
                    titles.setdefault(k, v)
        for art in json.load(open(path, encoding="utf-8")):
            key = (code, f"{art['id']}{art.get('suffix') or ''}".lower())
            chuong = str(art.get("chuong") or "")
            index[key] = {"chuong": chuong, "chuong_title": titles.get(chuong, ""), "phan": str(art.get("phan") or "")}
    return index


def attach_chapters(g, index: Dict[tuple, Dict[str, str]]) -> Dict[str, int]:
    """Set chuong / chuong_title / phan on every Law node found in index."""
    done = missing = 0
    for n in g.nodes_of("Law"):
        d = g.node(n)
        info = index.get((d.get("bo_luat", "BLHS"), f"{d['entry']}{d.get('suffix') or ''}".lower()))
        if info is None:
            missing += 1
            continue
        g.graph.nodes[n].update(info)  # HierarGraph.node() returns a copy
        done += 1
    return {"law_nodes_with_chapter": done, "law_nodes_without": missing}
