"""Check the khoản/điểm the answer cites against the article text it was given.

QA_ANSWER_PROMPT asks for each citation's "trich_dan", a verbatim piece of
the cited khoản/điểm. Finding that piece in the article text tells whether
the quote is real, and the khoản/điểm markers before it ("1.", "a)") tell
where it actually sits, so a citation like "khoản 6 điểm a Điều 134"
(khoản 6 has no points) shows up as a mismatch. Nothing is changed in the
answer; the result is reported next to it. No LLM, no graph change: the
markers are read from the stored article text.
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

from .batch import normalize_statute_label

KHOAN_RE = re.compile(r"^\s*(\d+)\.\s", re.M)
DIEM_RE = re.compile(r"^\s*([a-zđ])\)\s", re.M)
MIN_QUOTE_CHARS = 12
MARKER_SLACK = 6  # longest marker tail after its first char: "12. " / "đ) "


def _norm(text: str) -> str:
    return unicodedata.normalize("NFC", text).lower()


def _fragments(quote: str) -> List[str]:
    """Pieces of the quote between ellipses, longest first, quote marks and
    spaces evened out; pieces shorter than MIN_QUOTE_CHARS are dropped."""
    pieces = re.split(r"\.\.\.|…", _norm(quote))
    out = [" ".join(p.split()).strip(" \"'“”‘’,.;:") for p in pieces]
    return sorted((p for p in out if len(p) >= MIN_QUOTE_CHARS), key=len, reverse=True)


def quote_places(article_text: str, quote: str) -> List[Tuple[str, str]]:
    """Every (khoản, điểm) where the quote occurs in the article text ("" when
    it is before any khoản, or in a khoản without a point); [] when it is not
    in the text. The longest piece of the quote that is found decides."""
    text = _norm(article_text)
    # one space for any run of spaces/newlines, keeping a map back to text
    flat_chars, index = [], []
    prev_space = False
    for i, ch in enumerate(text):
        if ch.isspace():
            if prev_space:
                continue
            prev_space = True
            flat_chars.append(" ")
        else:
            prev_space = False
            flat_chars.append(ch)
        index.append(i)
    flat = "".join(flat_chars)
    for piece in _fragments(quote):
        places, pos = [], flat.find(piece)
        while pos != -1:
            at = index[pos]
            # a marker may start at the quote itself ("a) Vay, mượn..."), so the
            # search runs a little past it and keeps markers starting by `at`
            khoan, khoan_at = "", -1
            for m in KHOAN_RE.finditer(text, 0, at + MARKER_SLACK):
                if m.start(1) <= at:
                    khoan, khoan_at = m.group(1), m.start()
            diem = ""
            for m in DIEM_RE.finditer(text, max(khoan_at, 0), at + MARKER_SLACK):
                if m.start(1) <= at:
                    diem = m.group(1)
            if (khoan, diem) not in places:
                places.append((khoan, diem))
            pos = flat.find(piece, pos + 1)
        if places:
            return places
    return []


def locate_quote(article_text: str, quote: str) -> Optional[Tuple[str, str]]:
    """First place of the quote (see quote_places), or None."""
    places = quote_places(article_text, quote)
    return places[0] if places else None


def _code(luat: str) -> str:
    return normalize_statute_label(luat)


def label_key(label: str) -> str:
    """Form under which two article labels are compared."""
    return _norm(label)


def citation_label(c: Dict) -> str:
    """Article label of a citation, e.g. "BLHS Điều 134"."""
    return f"{_code(c.get('luat'))} Điều {str(c.get('dieu') or '').strip()}"


def check_citations(citations: Sequence, laws: Dict[str, str]) -> List[Dict]:
    """laws: label ("BLHS Điều 134") -> article text, for the articles the
    answer prompt showed. One row per citation:
      cite          the citation as text
      trong_tai_lieu  the cited article was among those shown
      trich_dan_co_that  the quote was found in that article (None: no quote)
      vi_tri        "khoản K điểm d" where the quote sits, or None
      khop_vi_tri   that place is the cited khoản (and điểm, if one is cited)
    """
    by_label = {_norm(k): v for k, v in laws.items()}
    rows = []
    for c in citations:
        if not isinstance(c, dict):
            continue
        khoan = str(c.get("khoan") or "").strip()
        diem = _norm(str(c.get("diem") or "").strip())
        label = citation_label(c)
        cite = label + (f" khoản {khoan}" if khoan else "") + (f" điểm {diem}" if diem else "")
        text = by_label.get(_norm(label))
        quote = str(c.get("trich_dan") or "").strip()
        row = {"cite": cite, "trong_tai_lieu": text is not None, "trich_dan_co_that": None,
               "vi_tri": None, "khop_vi_tri": None}
        if text is not None and quote:
            places = quote_places(text, quote)
            row["trich_dan_co_that"] = bool(places)
            if places:
                fits = [(k, d) for k, d in places if (not khoan or khoan == k) and (not diem or diem == d)]
                k, d = (fits or places)[0]  # a repeated phrase counts if any occurrence fits
                row["vi_tri"] = " ".join(x for x in (f"khoản {k}" if k else "", f"điểm {d}" if d else "") if x)
                row["khop_vi_tri"] = bool(fits)
        rows.append(row)
    return rows


ARTICLE_RE = re.compile(r"\bĐiều\s+(\d+[a-z]?)\b")
CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]+")


def find_cjk(text: str) -> List[str]:
    """Chinese/CJK tokens leaked into a Vietnamese answer (seen in Qwen3.6-35B)."""
    seen: List[str] = []
    for m in CJK_RE.finditer(text or ""):
        tok = m.group(0)
        if tok not in seen:
            seen.append(tok)
    return seen


def mentioned_not_cited(answer: Dict) -> List[str]:
    """Articles named in the answer text ("Điều 174") that are missing from
    its "dieu_luat" list. On the FB run, 21 of the 30 answers with an empty
    list named an article in the text: the prompt said to list only the
    articles "used", and a "not a crime" answer listed none."""
    cited = {str(c.get("dieu") or "").strip().lower() for c in answer.get("dieu_luat", []) if isinstance(c, dict)}
    out: List[str] = []
    for m in ARTICLE_RE.finditer(unicodedata.normalize("NFC", str(answer.get("cau_tra_loi") or ""))):
        n = m.group(1).lower()
        if n not in cited and f"Điều {n}" not in out:
            out.append(f"Điều {n}")
    return out


def answer_issues(answer: Optional[Dict], laws: Dict[str, str]) -> List[str]:
    """Actionable errors detected deterministically from the answer JSON and
    the shown article texts: hallucinated articles, fake/misplaced quotes,
    and leaked CJK characters. Used to decide whether to ask the LLM to
    self-correct once."""
    if not answer:
        return ["Đầu ra không đúng định dạng JSON hợp lệ."]
    issues: List[str] = []
    for row in check_citations(answer.get("dieu_luat", []), laws):
        if not row["trong_tai_lieu"]:
            issues.append(f"{row['cite']}: điều luật không có trong tài liệu được cung cấp.")
        elif row["trich_dan_co_that"] is False:
            issues.append(f"{row['cite']}: đoạn trích dẫn không có nguyên văn trong điều luật.")
        elif row["khop_vi_tri"] is False:
            where = row["vi_tri"] or "phần đầu điều"
            issues.append(f"{row['cite']}: lệch khoản/điểm (đoạn trích thực tế nằm ở {where}).")
    # Also catch articles named in prose that are neither in dieu_luat nor in any shown law
    shown_nums = {
        m.group(1).lower()
        for label in laws
        for m in ARTICLE_RE.finditer(unicodedata.normalize("NFC", label))
    }
    shown_blob = _norm("\n".join(laws.values()))
    for art in mentioned_not_cited(answer):
        num = art.split()[-1].lower()
        if num not in shown_nums and f"điều {num}" not in shown_blob:
            issues.append(f"{art} nêu trong câu trả lời không có trong tài liệu được cung cấp.")
    cjk_parts = [str(answer.get("cau_tra_loi") or "")]
    cjk_parts.extend(str(t) for t in (answer.get("toi_danh") or []))
    for item in answer.get("dieu_luat") or []:
        if isinstance(item, dict):
            cjk_parts.extend(str(v or "") for v in item.values())
    cjk = find_cjk(" ".join(cjk_parts))
    if cjk:
        issues.append(f"Câu trả lời có ký tự chữ Hán ({', '.join(cjk)}); phải viết hoàn toàn bằng tiếng Việt.")
    return issues
