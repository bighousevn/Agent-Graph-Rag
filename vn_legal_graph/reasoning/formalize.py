"""Statute formalization after L4L (Chen, Cai, Hou, Dong, "Towards Trustworthy
Legal AI through LLM Agents and Formal Reasoning", arXiv:2511.21033, §2.1).

L4L writes every article i as an article guard art_i (who and what act the
article covers) and one clause guard cl_ij per clause, with the Horn clause
    art_i(a, α, κ) ∧ cl_ij(κ) → prohibited(a, α, κ) ∧ penalty = p_ij.

Here a crime article of BLHS becomes:
- hành vi: the act described at the start of khoản 1 (an atom, art_i);
- one guard per khoản that states a penalty for an individual (cl_ij), built
  from the article's own structure: the điểm of a khoản are OR-ed; khoản ≥ 2
  ("Phạm tội thuộc một trong các trường hợp sau đây") also need the crime to be
  constituted (the khoản-1 conditions without their upper bounds); a khoản "không
  thuộc các trường hợp quy định tại khoản N" is the negation of khoản N.
- amounts (đồng), injury percentages (%), drug weights and volumes are numeric
  constraints on typed quantities, compared by the solver, never by the LLM;
  every other condition is an atom whose text is the law text verbatim.

This is done by code from the article text (L4L uses an LLM for this step), so
it costs nothing and always gives the same formulas. lint() checks every
formula against the text; selftest() makes, for each điểm, the facts that
satisfy only that điểm and checks the solver picks its khoản (L4L validates the
formal knowledge base on cases with known outcomes; this check needs no LLM).
"""
from __future__ import annotations

import re
import unicodedata
from typing import Dict, List, Optional, Sequence, Tuple

from ..ontology.penalty import KIND_INDIVIDUAL, article_frames, top_of_frame_months

TRUE: List = ["true"]
FALSE: List = ["false"]

LETTERS = ["a", "b", "c", "d", "đ", "e", "g", "h", "i", "k", "l", "m", "n", "o", "p", "q", "r", "s", "t", "u",
           "v", "x", "y"]

_NUM = r"\d{1,3}(?:\.\d{3})+|\d+(?:,\d+)?"
_U = r"(đồng|%|kilôgam|gam|mililít|lít)"
_Q = rf"({_NUM})\s*{_U}"
_RANGE_RE = re.compile(rf"từ {_Q} đến dưới {_Q}|từ {_Q} đến {_Q}|{_Q} trở lên|dưới {_Q}")
# unit -> (quantity kind, factor to the base unit, base unit)
UNITS = {"đồng": ("tien", 1.0, "đồng"), "%": ("ty_le", 1.0, "%"), "gam": ("khoi_luong", 1.0, "gam"),
         "kilôgam": ("khoi_luong", 1000.0, "gam"), "mililít": ("the_tich", 1.0, "mililít"),
         "lít": ("the_tich", 1000.0, "mililít")}
_MONEY_KEYS = ("thu lợi bất chính", "thiệt hại", "trị giá", "số tiền", "giá trị")
_PCT_KEYS = ("tỷ lệ tổn thương cơ thể", "tỷ lệ tổn thương", "tỷ lệ")
_MASS_KEYS = (" có khối lượng", " khối lượng", " có thể tích", " thể tích")
_REF_RE = re.compile(
    r"(?:thuộc )?một trong các trường hợp quy định tại (?:các )?điểm (?:từ )?([a-zđ])(?: đến ([a-zđ]))?"
    r"((?:,\s*[a-zđ])*(?:\s+và\s+[a-zđ])?)\s+khoản (\d+)(?: Điều này)?")
_RESIDUAL_RE = re.compile(r"không thuộc (?:các |một trong các )?trường hợp quy định tại (?:các )?khoản "
                          r"((?:\d+(?:,\s*|\s+và\s+|\s+hoặc\s+))*\d+)")
_LIST_MARK = "một trong các trường hợp sau đây"
_ACT_LIST = "một trong các hành vi sau đây"
# Words that carry no condition of their own in a điểm whose condition is a
# number (e.g. "Chiếm đoạt tài sản trị giá từ ... đồng"): such a điểm is a pure
# numeric constraint; any other word makes it an atom as well.
_NEUTRAL = set("""chiếm đoạt tài sản trị giá gây thương tích hoặc tổn hại cho sức khỏe của người khác mà tỷ lệ
tổn thương cơ thể có khối lượng thể tích thiệt hại về thu lợi bất chính phạm tội số tiền giá đối với nhưng là
từ đến dưới trở lên và thuộc một trong các trường hợp quy định tại""".split())


def norm(s: str) -> str:
    s = unicodedata.normalize("NFC", (s or "").lower())
    return " ".join(re.findall(r"[0-9a-zà-ỹđ%]+", s))


def num_value(s: str) -> float:
    if re.fullmatch(r"\d{1,3}(?:\.\d{3})+", s):
        return float(s.replace(".", ""))
    return float(s.replace(",", "."))


# ----------------------------------------------------------------- expressions

def AND(*xs) -> List:
    out = []
    for x in xs:
        if x == FALSE:
            return FALSE
        if x == TRUE or x is None:
            continue
        out.extend(x[1:] if x[0] == "and" else [x])
    if not out:
        return TRUE
    return out[0] if len(out) == 1 else ["and", *out]


def OR(*xs) -> List:
    out = []
    for x in xs:
        if x == TRUE:
            return TRUE
        if x == FALSE or x is None:
            continue
        out.extend(x[1:] if x[0] == "or" else [x])
    if not out:
        return FALSE
    return out[0] if len(out) == 1 else ["or", *out]


def NOT(x) -> List:
    if x == TRUE:
        return FALSE
    if x == FALSE:
        return TRUE
    return ["not", x]


def ATOM(i: str) -> List:
    return ["atom", i]


def RANGE(var: str, lo, lo_inc: bool, hi, hi_inc: bool) -> List:
    return ["range", var, lo, lo_inc, hi, hi_inc]


def relax(e: List) -> List:
    """The constitutive minimum of a khoản-1 condition: upper bounds dropped
    ("từ 2.000.000 đến dưới 50.000.000 đồng" -> "từ 2.000.000 đồng"), so a later
    khoản with a larger amount still counts as the crime being constituted. The
    other alternatives of khoản 1 ("hoặc đã bị xử phạt vi phạm hành chính ...")
    stay: without the amount, one of them is still needed."""
    op = e[0]
    if op == "range":
        _, v, lo, lo_inc, hi, hi_inc = e
        return TRUE if lo is None else RANGE(v, lo, lo_inc, None, False)
    if op == "and":
        return AND(*(relax(x) for x in e[1:]))
    if op == "or":
        return OR(*(relax(x) for x in e[1:]))
    return e


def atoms_in(e: List) -> List[str]:
    if e[0] == "atom":
        return [e[1]]
    if e[0] in ("and", "or", "not"):
        return [a for x in e[1:] for a in atoms_in(x)]
    return []


def vars_in(e: List) -> List[str]:
    if e[0] == "range":
        return [e[1]]
    if e[0] in ("and", "or", "not"):
        return [v for x in e[1:] for v in vars_in(x)]
    return []


def show(e: List, atoms: Dict[str, Dict], qty: Dict[str, Dict]) -> str:
    """Readable form of a formula (for the proof roadmap and the thesis)."""
    op = e[0]
    if op in ("true", "false"):
        return "ĐÚNG" if op == "true" else "SAI"
    if op == "atom":
        return f"[{e[1]}]"
    if op == "range":
        _, v, lo, lo_inc, hi, hi_inc = e
        unit = qty.get(v, {}).get("don_vi", "")
        parts = []
        if lo is not None:
            parts.append(f"{v} {'≥' if lo_inc else '>'} {_fmt_num(lo)}{unit and ' ' + unit}")
        if hi is not None:
            parts.append(f"{v} {'≤' if hi_inc else '<'} {_fmt_num(hi)}{unit and ' ' + unit}")
        return " ∧ ".join(parts)
    if op == "not":
        return f"¬({show(e[1], atoms, qty)})"
    sep = " ∧ " if op == "and" else " ∨ "
    return "(" + sep.join(show(x, atoms, qty) for x in e[1:]) + ")"


def _fmt_num(x: float) -> str:
    if float(x).is_integer():
        return f"{int(x):,}".replace(",", ".")
    return str(x).replace(".", ",")


# ----------------------------------------------------------------- formalizer

class _Formalizer:
    def __init__(self, entry: str):
        self.entry = entry
        self.atoms: Dict[str, Dict] = {}
        self.qty: Dict[str, Dict] = {}
        self._qkey: Dict[Tuple[str, str], str] = {}
        self._last_by_kind: Dict[str, str] = {}
        self.diem_cond: Dict[Tuple[int, str], List] = {}
        self.problems: List[str] = []

    def atom(self, aid: str, text: str, role: str, axiom: Optional[List] = None) -> List:
        self.atoms[aid] = {"text": text.strip(), "vai_tro": role, **({"he_qua_so": axiom} if axiom else {})}
        return ATOM(aid)

    def var(self, kind: str, head: str, unit: str) -> str:
        key = (kind, norm(head))
        if key not in self._qkey:
            vid = f"{self.entry}.q{len(self.qty) + 1}"
            self._qkey[key] = vid
            self.qty[vid] = {"loai": kind, "mo_ta": head.strip(), "don_vi": unit}
        vid = self._qkey[key]
        self._last_by_kind[kind] = vid
        return vid

    def _head(self, t: str, start: int, prev_end: int, kind: str) -> Tuple[Optional[str], Optional[Tuple[int, int]]]:
        seg = t[prev_end:start]
        if kind == "tien":
            hits = [(seg.rfind(k), k) for k in _MONEY_KEYS if seg.rfind(k) >= 0]
            if hits:
                pos, k = max(hits)
                return k, (prev_end + pos, prev_end + pos + len(k))
            return None, None
        if kind == "ty_le":
            hits = [(seg.rfind(k), k) for k in _PCT_KEYS if seg.rfind(k) >= 0]
            if hits:
                pos, k = max(hits, key=lambda h: (h[0], len(h[1])))
                tail = seg[pos:]
                head = k + (" của mỗi người" if "mỗi người" in tail else "")
                return head, (prev_end + pos, start)
            return None, None
        hits = [(seg.rfind(k), k) for k in _MASS_KEYS if seg.rfind(k) >= 0]
        if hits:
            pos, k = max(hits, key=lambda h: (h[0], len(h[1])))
            sub_start = 0 if prev_end == 0 else prev_end
            substance = seg[:pos].strip(" ,;:")
            substance = re.sub(r"^(?:và|hoặc|mà)\s+", "", substance)
            substance = re.sub(r"\s+có$", "", substance)
            return (substance or "chất"), (sub_start, start)
        return None, None

    def numeric(self, t: str) -> Tuple[List[List], List[Tuple[int, int]]]:
        """Range constraints in t (several ranges on one quantity are OR-ed) and
        the text spans they and their heads cover."""
        by_var: Dict[str, List[List]] = {}
        spans: List[Tuple[int, int]] = []
        prev_end = 0
        for m in _RANGE_RE.finditer(t):
            g = m.groups()
            if g[0]:
                a, ua, b, ub = g[0:4]
                lo_v, hi_v = num_value(a) * UNITS[ua][1], num_value(b) * UNITS[ub][1]
                unit, lo, lo_inc, hi, hi_inc = ua, lo_v, True, hi_v, False
            elif g[4]:
                a, ua, b, ub = g[4:8]
                unit, lo, lo_inc, hi, hi_inc = ua, num_value(a) * UNITS[ua][1], True, num_value(b) * UNITS[ub][1], True
            elif g[8]:
                a, ua = g[8:10]
                unit, lo, lo_inc, hi, hi_inc = ua, num_value(a) * UNITS[ua][1], True, None, False
            else:
                a, ua = g[10:12]
                unit, lo, lo_inc, hi, hi_inc = ua, None, False, num_value(a) * UNITS[ua][1], False
            kind, _, base_unit = UNITS[unit]
            head, hspan = self._head(t, m.start(), prev_end, kind)
            if head is None and kind in ("khoi_luong", "the_tich"):
                # "Đưa từ 1.000 kilôgam đến dưới 3.000 kilôgam chất thải nguy hại ...": the thing weighed follows
                after = re.match(r"\s*([^,;:]+?)(?=\s+(?:có|theo|vượt|hoặc|mà|của)\b|[,;:]|$)", t[m.end():])
                words = (after.group(1).split() if after else [])[:5]
                if words:
                    head = " ".join(words)
            if head is None:
                vid = self._last_by_kind.get(kind)
                if vid is None:
                    head = {"tien": "số tiền", "ty_le": "tỷ lệ", "khoi_luong": "khối lượng",
                            "the_tich": "thể tích"}[kind]
                    vid = self.var(kind, head, base_unit)
            else:
                vid = self.var(kind, head, base_unit)
                if hspan:
                    spans.append(hspan)
            by_var.setdefault(vid, []).append(RANGE(vid, lo, lo_inc, hi, hi_inc))
            spans.append((m.start(), m.end()))
            prev_end = m.end()
        return [OR(*rs) for rs in by_var.values()], spans

    def refs(self, t: str) -> Tuple[List[List], List[Tuple[int, int]]]:
        out, spans = [], []
        for m in _REF_RE.finditer(t):
            rest = t[m.end():]
            if not m.group(0).endswith("Điều này") and re.match(r"\s*(?:của\s+)?Điều\s+\d", rest):
                continue  # a điểm of another article: left to the atom
            a, b, more, kh = m.group(1), m.group(2), m.group(3), int(m.group(4))
            if b and a in LETTERS and b in LETTERS:
                letters = LETTERS[LETTERS.index(a):LETTERS.index(b) + 1]
            else:
                letters = [a] + re.findall(r"[a-zđ]", more or "")
            conds = [self.diem_cond.get((kh, x)) for x in letters]
            if any(c is None for c in conds):
                self.problems.append(f"Điều {self.entry}: tham chiếu chưa giải được '{m.group(0)[:60]}'")
                continue
            out.append(OR(*conds))
            spans.append((m.start(), m.end()))
        return out, spans

    def condition(self, text: str, code: str, chapeau: bool = False) -> List:
        """A condition text as a formula. A điểm that states a number and more
        becomes atom ∧ number, and its atom implies the number (so a label that
        contradicts a quoted number is a conflict). In a khoản chapeau the atom
        is only the words around the number, with no such implication, because
        later khoản keep the chapeau's words but not its upper bound."""
        t = text.strip().rstrip(";.:").strip()
        if not t or "được bãi bỏ" in t:
            return FALSE if "được bãi bỏ" in t else TRUE
        nums, nspans = self.numeric(t)
        refs, rspans = self.refs(t)
        keep = list(t)
        for s, e in nspans + rspans:
            for i in range(s, min(e, len(keep))):
                keep[i] = "\0"
        residual = [w for w in norm("".join(c if c != "\0" else " " for c in keep)).split() if w not in _NEUTRAL]
        if not residual and not nums and not refs:
            return TRUE
        parts: List[List] = []
        if residual or not (nums or refs):
            if chapeau and (nums or refs):
                runs = [r.strip(" ,;:") for r in "".join(keep).split("\0")]
                runs = [r for r in runs if any(w not in _NEUTRAL for w in norm(r).split())]
                parts.append(self.atom(code, " … ".join(runs), "dieu_kien_chung"))
            else:
                parts.append(self.atom(code, t, "dieu_kien_chung" if chapeau else "tinh_tiet",
                                       AND(*nums) if nums and not chapeau else None))
        return AND(*parts, *nums, *refs)


def _khoan_head(text: str) -> str:
    t = (text or "").strip()
    i = t.find(" thì bị")
    head = t[:i] if i >= 0 else t
    return head.rstrip(", :").strip()


def _behavior_end(head: str) -> int:
    cands = [len(head)]
    for m in _RANGE_RE.finditer(head):
        seg = head[:m.start()]
        hits = [seg.rfind(k) for k in _MONEY_KEYS + _PCT_KEYS + _MASS_KEYS if seg.rfind(k) >= 0]
        cands.append(max(hits) if hits else m.start())
        break
    for mark in (" thuộc " + _LIST_MARK, " mà tỷ lệ", " " + _LIST_MARK):
        i = head.find(mark)
        if i >= 0:
            cands.append(i)
    return min(cands)


# "từ X đến dưới Y đồng hoặc đã bị xử phạt ... hoặc dưới X đồng nhưng ...": a
# chapeau with a number lists alternatives joined by "hoặc" + a new verb phrase.
_ALT_SPLIT = re.compile(r"\s+hoặc\s+(?=(?:đã bị|đã từng|dưới \d|gây|làm|dẫn đến)\b)")


def _split_alternatives(rest: str) -> List[str]:
    m = _RANGE_RE.search(rest)
    if not m:
        return [rest]
    tail = rest[m.end():]
    pieces = _ALT_SPLIT.split(tail)
    return [rest[:m.end()] + pieces[0]] + pieces[1:]


def _k1_alternative(F: "_Formalizer", alt: str, code: str, diem1: Optional[List]) -> List:
    m = re.match(r"dưới\s+(.+?)\s+nhưng\s+(.+)$", alt.strip())
    if m:
        below, _ = F.numeric("dưới " + m.group(1))
        tail = m.group(2)
        cond = diem1 if (_LIST_MARK in tail and diem1 is not None) else F.condition(tail, code, chapeau=True)
        return AND(*below, cond)
    if _LIST_MARK in alt and diem1 is not None:
        pre = alt.split("thuộc " + _LIST_MARK)[0].split(_LIST_MARK)[0]
        return AND(F.condition(pre, code, chapeau=True), diem1)
    return F.condition(alt, code, chapeau=True)


def formalize_article(entry: str, art: Optional[Dict]) -> Dict:
    """The formal model of one crime article (JSON-serializable)."""
    art = art or {}
    khoans = art.get("khoan") or []
    frames = {f["khoan"]: f for f in article_frames(khoans)}
    indiv = [k for k in khoans if frames.get(int(k["so"]), {}).get("kind") == KIND_INDIVIDUAL
             and frames[int(k["so"])].get("frame")]
    base_out = {"dieu": entry, "ten": art.get("title", ""), "dang_ky_hieu": "L4L art/clause guards"}
    if not indiv:
        return {**base_out, "ok": False, "ly_do": "không có khoản quy định hình phạt cho cá nhân"}
    F = _Formalizer(entry)
    # điểm conditions first, so references ("các điểm từ a đến k khoản 1") resolve
    for k in indiv:
        so = int(k["so"])
        for p in k.get("diem") or []:
            F.diem_cond[(so, p["ky_hieu"])] = F.condition(p["text"], f"{entry}.{so}.{p['ky_hieu']}")
    k1 = indiv[0]
    so1 = int(k1["so"])
    head1 = _khoan_head(k1["text"])
    cut = _behavior_end(head1)
    hv_text = re.sub(r"\s+(?:mà|có|trị giá)$", "", head1[:cut].strip(" ,"))
    rest = head1[cut:].strip(" ,")
    diem1 = OR(*(F.diem_cond[(so1, p["ky_hieu"])] for p in k1.get("diem") or [])) if k1.get("diem") else None
    acts = None
    if _ACT_LIST in hv_text and diem1 is not None:
        # "Người nào thực hiện một trong các hành vi sau đây chiếm đoạt ...": the điểm of
        # khoản 1 are the acts themselves, so every khoản needs one of them.
        acts, diem1 = diem1, None
        before, after = hv_text.split(_ACT_LIST, 1)
        before = re.sub(r"\s+(?:thực hiện|có)$", "", before.strip())
        hv_text = " … ".join(x for x in (before.strip(" ,"), after.strip(" ,")) if x)
    hv = AND(F.atom(f"{entry}.hv", hv_text, "hanh_vi"), acts)
    spec1 = OR(*(_k1_alternative(F, alt, f"{entry}.{so1}.ct{i or ''}", diem1)
                 for i, alt in enumerate(_split_alternatives(rest))))
    specs: Dict[int, List] = {so1: spec1}
    residual: Dict[int, List[int]] = {}
    own_act: set = set()
    for k in indiv[1:]:
        so = int(k["so"])
        head = _khoan_head(k["text"])
        m_res = _RESIDUAL_RE.search(head)
        if m_res:
            residual[so] = [int(x) for x in re.findall(r"\d+", m_res.group(1))]
            continue
        if head.lower().startswith("người nào"):
            own_act.add(so)  # a khoản with its own act ("Người nào ... đối với ...")
            specs[so] = F.condition(head, f"{entry}.{so}")
            continue
        body = re.sub(r"^Phạm tội\s*", "", head)
        if k.get("diem"):
            pre = body.split("thuộc " + _LIST_MARK)[0].split(_LIST_MARK)[0]
            specs[so] = AND(F.condition(pre, f"{entry}.{so}.ct", chapeau=True),
                            OR(*(F.diem_cond[(so, p["ky_hieu"])] for p in k["diem"])))
        else:
            specs[so] = F.condition(body, f"{entry}.{so}")
    base = hv if residual else AND(hv, relax(spec1))
    out_k = []
    for k in indiv:
        so = int(k["so"])
        if so == so1:
            guard = AND(hv, spec1)
        elif so in residual:
            refs = [specs[r] for r in residual[so] if r in specs]
            guard = AND(hv, NOT(OR(*refs))) if refs else AND(hv)
        elif so in own_act:
            guard = specs[so]
        else:
            guard = AND(base, specs[so])
        diem = [{"ma": f"{so}.{p['ky_hieu']}", "text": p["text"], "dk": F.diem_cond[(so, p["ky_hieu"])]}
                for p in k.get("diem") or []]
        f = frames[so]
        out_k.append({"so": so, "khung": f["frame"], "nang": top_of_frame_months(f["frame"]),
                      "dk_rieng": specs.get(so), "guard": guard, "diem": diem,
                      "con_lai_cua": residual.get(so), "hanh_vi_rieng": so in own_act})
    return {**base_out, "ok": True, "hanh_vi": f"{entry}.hv", "co_ban": base, "khoan": out_k,
            "menh_de": F.atoms, "dai_luong": F.qty, "van_de": F.problems}


# ----------------------------------------------------------------- checks

def lint(model: Dict, art: Optional[Dict]) -> List[str]:
    """Every atom's text is in the article; every number of a numeric
    constraint is written in the article; every khoản has a guard."""
    if not model.get("ok"):
        return []
    whole = norm(" ".join([k.get("text", "") + " " + " ".join(p["text"] for p in k.get("diem") or [])
                           for k in (art or {}).get("khoan") or []]))
    probs = list(model.get("van_de") or [])
    for aid, a in model["menh_de"].items():
        if any(norm(part) not in whole for part in a["text"].split(" … ")):
            probs.append(f"{aid}: lời văn mệnh đề không có trong điều luật")
    nums_in_text = {num_value(x) * f for x, u in re.findall(_Q, " ".join(
        [k.get("text", "") + " " + " ".join(p["text"] for p in k.get("diem") or []) for k in (art or {}).get("khoan") or []]))
        for f in [UNITS[u][1]]}
    for k in model["khoan"]:
        if k["guard"] in (TRUE, FALSE):
            probs.append(f"khoản {k['so']}: điều kiện rỗng")
        for e in _ranges(k["guard"]):
            for x in (e[2], e[4]):
                if x is not None and x not in nums_in_text:
                    probs.append(f"khoản {k['so']}: số {x} không có trong điều luật")
    return probs


def _ranges(e: List) -> List[List]:
    if e[0] == "range":
        return [e]
    if e[0] in ("and", "or", "not"):
        return [r for x in e[1:] for r in _ranges(x)]
    return []


def _witness(model: Dict, expr: List) -> Optional[Tuple[Dict[str, bool], Dict[str, float]]]:
    """Facts that make expr true: the atoms of expr may be true, every other
    atom is false, and each quantity is as small as possible (z3 Optimize)."""
    import z3
    from .solver import _Ctx, to_z3
    c = _Ctx()
    opt = z3.Optimize()
    free = set(atoms_in(expr))
    for a, m in model["menh_de"].items():
        if m.get("he_qua_so"):
            opt.add(z3.Implies(c.atom(a), to_z3(m["he_qua_so"], c)))
        if a not in free:
            opt.add(z3.Not(c.atom(a)))
    for v in model["dai_luong"]:
        opt.add(c.var(v) >= 0)
    opt.add(to_z3(expr, c))
    for v in model["dai_luong"]:
        opt.minimize(c.var(v))
    if opt.check() != z3.sat:
        return None
    mdl = opt.model()
    atoms = {a: z3.is_true(mdl.eval(c.atom(a), model_completion=True)) for a in model["menh_de"]}
    nums = {}
    for v in model["dai_luong"]:
        if v in vars_in(expr):
            val = mdl.eval(c.var(v), model_completion=True)
            nums[v] = float(val.as_fraction()) if hasattr(val, "as_fraction") else float(str(val))
    return atoms, nums


def selftest(model: Dict) -> List[str]:
    """For each điểm d of khoản k: the facts that make "guard of k and d" true
    with everything else false or minimal must make the solver choose k (or a
    heavier khoản, when the same facts also satisfy it)."""
    from .solver import evaluate_article  # z3 only when checking
    if not model.get("ok"):
        return []
    probs = []
    for k in model["khoan"]:
        targets = [(d["ma"], d["dk"]) for d in k["diem"]] or [(str(k["so"]), TRUE)]
        for code, dk in targets:
            if dk == FALSE:
                continue
            w = _witness(model, AND(k["guard"], dk))
            if w is None:
                probs.append(f"{code}: không dựng được dữ kiện thỏa mãn")
                continue
            res = evaluate_article(model, w[0], {v: (x, x) for v, x in w[1].items()})
            got = res.get("khoan_ap_dung")
            if got is None:
                probs.append(f"{code}: không khoản nào được chứng minh")
            elif got != k["so"]:
                heavier = next((x for x in model["khoan"] if x["so"] == got), {})
                if (heavier.get("nang") or 0) <= (k.get("nang") or 0):
                    probs.append(f"{code}: chọn khoản {got} thay vì khoản {k['so']}")
    return probs
