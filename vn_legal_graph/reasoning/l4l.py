"""Neuro-symbolic step after L4L (Chen, Cai, Hou, Dong, "Towards Trustworthy
Legal AI through LLM Agents and Formal Reasoning", arXiv:2511.21033).

The steps of the paper and where they are here:
- §2.1 law formalization: articles -> article guard + clause guards
  (formalize.py, by code, validated by lint() and selftest()).
- §2.2 dual fact extractors: a prosecutor and a defence attorney read the same
  question with opposite aims and fill the same schema, each fact with a
  verbatim quote and a confidence (this module, one LLM call each).
- §2.3 autoformalizer + Z3: the facts become constraints, Stage I checks the
  article, Stage II each khoản, an unsat core starts the revision loop
  (solver.py).
- §2.4 judge rendering: the proof goes to the answer prompt, which writes the
  answer from it (pipeline.py, IRAC prompt).

Two things the paper leaves open are fixed here and stated as our choices:
- Merging the two extractors (the paper attaches agent ids and confidences but
  gives no rule): a fact against the person is taken only when both agree; a
  fact in their favour ("sai" for an aggravating atom) is taken from one side
  unless the other contradicts it, following the presumption of innocence
  (BLTTHS Điều 13: doubts are resolved in favour of the accused). Differing
  numbers become an interval, so the solver says which khoản they decide.
- Incomplete facts: a khoản is proven, open or excluded (solver.py), and the
  open conditions are what the answer must state or ask for (the thesis
  proposal's "thiếu dữ kiện thì hỏi lại người dùng"; L4L reads full case files
  and has no such step).
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..ontology.penalty import frame_text
from ..prompts.vi import L4L_EXTRACT_PROMPT, L4L_ROLE_DEFENSE, L4L_ROLE_PROSECUTOR
from .engine import CONDITIONAL, MISSING, PROVEN as S_PROVEN, _fmt_date, age_range, article_structure, parse_date, run_engine
from .facts import _parse, quote_in_question, validate_facts
from .formalize import _fmt_num, formalize_article, show
from .solver import EXCLUDED, OPEN, PROVEN, evaluate_article, open_items

ROLES = {"kiem_sat": L4L_ROLE_PROSECUTOR, "bao_chua": L4L_ROLE_DEFENSE}
ROLE_NAMES = {"kiem_sat": "bên buộc tội", "bao_chua": "bên bào chữa", "code": "tuổi tính bằng code"}
MIN_CONFIDENCE = 0.5
_GENERAL = ("chu_the", "ngay_sinh", "tuoi", "ngay_thuc_hien_hanh_vi", "giai_doan")

_models: Dict[Tuple[int, str], Dict] = {}


def formal_model(g, entry: str) -> Dict:
    key = (id(g), entry)
    if key not in _models:
        _models[key] = formalize_article(entry, article_structure(g, entry))
    return _models[key]


def render_items(models: Sequence[Dict], max_chars: int = 240) -> str:
    blocks = []
    for m in models:
        lines = [f"Điều {m['dieu']}. {m['ten']}", "  Mệnh đề:"]
        order = [m["hanh_vi"]] + [a for a in m["menh_de"] if a != m["hanh_vi"]]
        for aid in order:
            lines.append(f"    [{aid}] {m['menh_de'][aid]['text'][:max_chars]}")
        if m["dai_luong"]:
            lines.append("  Đại lượng:")
            for vid, q in m["dai_luong"].items():
                lines.append(f"    [{vid}] {q['mo_ta'][:140]} (đơn vị: {q['don_vi']})")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


# ----------------------------------------------------------------- numbers in quotes

_UNITS = (r"tỷ|tỉ|triệu|tr|nghìn|ngàn|k|kg|kilôgam|kilogam|ký|lạng|gam|gram|gr|g|"
          r"ml|mililít|lít|l|đồng|đ|vnđ|%")
# "2 tỉ9" = 2,9 tỷ and "53tr300" = 53,3 triệu: digits written right after a
# unit are the decimal part of that unit (common shorthand in questions).
_QNUM = re.compile(r"(\d+(?:[.,]\d+)*)\s*(" + _UNITS + r")?(?:(?<=[a-zà-ỹđ])(\d{1,3}))?(?![0-9a-zà-ỹđ])", re.I)
_MULT = {"tỷ": 1e9, "tỉ": 1e9, "triệu": 1e6, "tr": 1e6, "nghìn": 1e3, "ngàn": 1e3, "k": 1e3, "kg": 1e3,
         "kilôgam": 1e3, "kilogam": 1e3, "ký": 1e3, "lạng": 100.0, "lít": 1e3, "l": 1e3}


def _plain(s: str) -> float:
    if re.fullmatch(r"\d{1,3}(?:[.,]\d{3})+", s):
        return float(re.sub(r"[.,]", "", s))
    return float(s.replace(",", "."))


def _numbers(text: str) -> List[Tuple[float, re.Match]]:
    out = []
    for m in _QNUM.finditer(text or ""):
        try:
            v = _plain(m.group(1))
        except ValueError:
            continue
        if m.group(3):
            v += int(m.group(3)) / 10 ** len(m.group(3))
        out.append((v * _MULT.get((m.group(2) or "").lower(), 1.0), m))
    return out


def quote_numbers(quote: str) -> List[float]:
    return [v for v, _ in _numbers(quote)]


def _close(a: float, b: float) -> bool:
    return abs(a - b) <= 0.005 * max(1.0, abs(b))


def number_supported(value: float, quote: str) -> bool:
    """The value is a number written in the quote (units read: triệu, kg, ...)
    or the sum of the numbers in it."""
    cands = quote_numbers(quote)
    return any(_close(c, value) for c in cands) or (len(cands) > 1 and _close(sum(cands), value))


# Words before a number that make it a bound or an estimate. The written
# number X becomes an interval; "gần"/"khoảng" use a band of 10% of X (our
# convention: the question gives no more), the others are read literally.
INF = float("inf")
_BAND = 0.1
_JUST_BELOW = 1e-9
_APPROX = [
    (r"gần như|gần|ngót|suýt", lambda x: (x * (1 - _BAND), x * (1 - _JUST_BELOW)), "gần"),
    (r"khoảng chừng|khoảng|tầm|chừng|xấp xỉ|cỡ|ước chừng|ước tính|ước", lambda x: (x * (1 - _BAND), x * (1 + _BAND)),
     "khoảng"),
    (r"hơn|trên|ngoài", lambda x: (x * (1 + _JUST_BELOW), INF), "hơn"),
    (r"dưới|chưa tới|chưa đến|chưa đầy|không tới|không đến|không đầy", lambda x: (0.0, x * (1 - _JUST_BELOW)), "dưới"),
    (r"ít nhất|tối thiểu", lambda x: (x, INF), "ít nhất"),
    (r"tối đa|nhiều nhất|không quá", lambda x: (0.0, x), "tối đa"),
]
_APPROX_RE = [(re.compile(r"(?:^|[^a-zà-ỹđ])(?:" + w + r")\s+(?:là\s+|được\s+|tới\s+|đến\s+|có\s+)?$", re.I), f, k)
              for w, f, k in _APPROX]


def _approx_before(text: str, end: int) -> Optional[Tuple]:
    before = text[max(0, end - 25):end]
    for rx, f, kind in _APPROX_RE:
        if rx.search(before):
            return f, kind
    return None


def value_interval(value: float, quote: str, question: str) -> Tuple[float, float, Optional[str]]:
    """(lo, hi, kind): the value as an interval when the number is written with
    "gần", "khoảng", "hơn", "dưới", ... in the quote or, around the same
    number, in the question; otherwise (value, value, None)."""
    for v, m in _numbers(quote):
        if not _close(v, value):
            continue
        hit = _approx_before(quote, m.start())
        if not hit:
            written = re.escape(m.group(0).strip())
            for qm in re.finditer(r"(?<![0-9])" + written + r"(?![0-9])", question or "", re.I):
                hit = _approx_before(question, qm.start())
                if hit:
                    break
        if hit:
            lo, hi = hit[0](value)
            return lo, hi, hit[1]
        return value, value, None
    return value, value, None


# ----------------------------------------------------------------- extraction

def validate_extraction(raw: Optional[Dict], question: str, models: Sequence[Dict]) -> Dict:
    raw = raw or {}
    atom_ids = {a for m in models for a in m["menh_de"]}
    var_ids = {v for m in models for v in m["dai_luong"]}
    general = validate_facts(raw, question, None, [])
    out = {"general": general, "atoms": {}, "nums": {}, "bo_loai": list(general.get("bo_loai") or [])}
    age = general.get("tuoi")
    if age and not number_supported(float(age["gia_tri"]), age.get("trich", "")):
        out["bo_loai"].append(f"tuoi: số {age['gia_tri']} không có trong trích dẫn {age.get('trich', '')[:60]!r}")
        general.pop("tuoi")
    for e in raw.get("menh_de") or []:
        if not isinstance(e, dict):
            continue
        aid, res, quote = str(e.get("ma", "")).strip(), e.get("ket_qua"), str(e.get("trich") or "")
        if aid not in atom_ids or res not in ("dung", "sai"):
            continue
        w = _conf(e.get("do_tin_cay"))
        if w < MIN_CONFIDENCE:
            out["bo_loai"].append(f"{aid}: độ tin cậy {w}")
            continue
        if not quote_in_question(quote, question):
            out["bo_loai"].append(f"{aid}: trích dẫn không có trong câu hỏi {quote[:60]!r}")
            continue
        out["atoms"][aid] = {"val": res == "dung", "trich": quote, "w": w}
    for e in raw.get("dai_luong") or []:
        if not isinstance(e, dict):
            continue
        vid, quote = str(e.get("ma", "")).strip(), str(e.get("trich") or "")
        if vid not in var_ids:
            continue
        try:
            val = float(str(e.get("gia_tri")).replace(",", "."))
        except (TypeError, ValueError):
            continue
        w = _conf(e.get("do_tin_cay"))
        if w < MIN_CONFIDENCE or val < 0:
            continue
        if not quote_in_question(quote, question) or not number_supported(val, quote):
            out["bo_loai"].append(f"{vid}: số {val} không có trong trích dẫn {quote[:60]!r}")
            continue
        lo, hi, kind = value_interval(val, quote, question)
        out["nums"][vid] = {"val": val, "lo": lo, "hi": hi, "uoc_luong": kind, "trich": quote, "w": w}
    return out


def _conf(x) -> float:
    try:
        return max(0.0, min(1.0, float(x)))
    except (TypeError, ValueError):
        return 0.8  # not given: neither trusted nor dropped


def extract(question: str, items: str, ref_label: str, role: str, generate: Callable[..., str],
            max_tokens: int = 1800) -> Tuple[Optional[Dict], str, bool]:
    prompt = L4L_EXTRACT_PROMPT.format(role=ROLES[role], ref_date=ref_label, question=question, items=items)
    raw = generate(prompt, max_tokens=max_tokens, think=None)
    parsed = _parse(raw)
    retried = False
    if parsed is None:
        retried = True
        raw = generate(prompt + "\n\nLần trước bạn trả về nội dung không phải JSON hợp lệ. Chỉ trả về đúng một đối "
                                "tượng JSON theo mẫu trên.", max_tokens=max_tokens, think=None)
        parsed = _parse(raw)
    return parsed, raw, retried


def merge(pro: Dict, dfn: Dict, hv_ids: Sequence[str]) -> Dict:
    """Prosecutor + defence -> one fact set (rules in the module docstring)."""
    atoms: Dict[str, Optional[bool]] = {}
    basis: Dict[str, List[Tuple[str, str]]] = {}
    disputes: List[Dict] = []
    one_sided: List[str] = []
    for aid in dict.fromkeys(list(pro["atoms"]) + list(dfn["atoms"])):
        p, d = pro["atoms"].get(aid), dfn["atoms"].get(aid)
        if p and d and p["val"] == d["val"]:
            atoms[aid] = p["val"]
            basis[aid] = [("kiem_sat", p["trich"]), ("bao_chua", d["trich"])]
        elif p and d:
            atoms[aid] = None
            disputes.append({"ma": aid, "kiem_sat": (p["val"], p["trich"]), "bao_chua": (d["val"], d["trich"])})
        else:
            x, side = (p, "kiem_sat") if p else (d, "bao_chua")
            if x["val"] is False or aid in hv_ids:
                atoms[aid] = x["val"]
                basis[aid] = [(side, x["trich"])]
            else:
                atoms[aid] = None
                one_sided.append(aid)
    nums: Dict[str, Tuple[float, float]] = {}
    nbasis: Dict[str, List[Tuple[str, str]]] = {}
    napprox: Dict[str, str] = {}
    for vid in dict.fromkeys(list(pro["nums"]) + list(dfn["nums"])):
        vals = [(s, x) for s, x in (("kiem_sat", pro["nums"].get(vid)), ("bao_chua", dfn["nums"].get(vid))) if x]
        lo = min(x.get("lo", x["val"]) for _, x in vals)
        hi = max(x.get("hi", x["val"]) for _, x in vals)
        nums[vid] = (lo, hi)
        nbasis[vid] = [(s, x["trich"]) for s, x in vals]
        kinds = [x.get("uoc_luong") for _, x in vals if x.get("uoc_luong")]
        if kinds:
            napprox[vid] = kinds[0]
    general: Dict = {"van_de_hoi": list(dict.fromkeys((pro["general"].get("van_de_hoi") or [])
                                                      + (dfn["general"].get("van_de_hoi") or []))),
                     "bo_loai": []}
    for key in _GENERAL:
        p, d = pro["general"].get(key), dfn["general"].get(key)
        if p and d and p.get("gia_tri") != d.get("gia_tri"):
            disputes.append({"ma": key, "kiem_sat": (p.get("gia_tri"), p.get("trich")),
                             "bao_chua": (d.get("gia_tri"), d.get("trich"))})
            continue
        if p or d:
            general[key] = p or d
    sentences = [pro["general"].get("hinh_phat_da_tuyen") or [], dfn["general"].get("hinh_phat_da_tuyen") or []]
    general["hinh_phat_da_tuyen"] = max(sentences, key=len)
    general["dieu_luat"] = []
    return {"atoms": atoms, "basis": basis, "nums": nums, "nbasis": nbasis, "napprox": napprox, "general": general,
            "disputes": disputes, "one_sided": one_sided}


# ----------------------------------------------------------------- ages computed by code
# An atom such as "người dưới 13 tuổi" asks for an age. When the quote behind
# it gives a birth date, the age at the act is date arithmetic, which is done
# here and not by the LLM (in L4L the solver, not the LLM, does arithmetic).

_AGE_COND = re.compile(r"từ đủ (\d+) tuổi (?:đến|tới) dưới (\d+) tuổi|(?:từ )?đủ (\d+) tuổi trở lên|"
                       r"từ (\d+) tuổi trở lên|dưới (\d+) tuổi", re.I)
_DATE = r"\d{1,2}[/\-._]\d{1,2}[/\-._](?:19|20)\d{2}|\d{1,2}[/\-._](?:19|20)\d{2}|(?:19|20)\d{2}"
_BIRTH = re.compile(r"(?<![a-zà-ỹđ])(?<!phát )(?<!học )(?<!nảy )(?:sinh|sn|ns)(?:\s+(?:vào|ngày|tháng|năm))*\s*:?\s*"
                    r"(" + _DATE + r")(?![0-9])", re.I)
_AGE_SAID = re.compile(r"(?<![0-9])(\d{1,2})\s*(?:tuổi|tuoi)(?![a-zà-ỹđ])", re.I)
_PREGNANT = re.compile(r"(?:có bầu|có thai|mang bầu|mang thai|dính bầu)\s*(?:được\s*|khoảng\s*|gần\s*|hơn\s*)?"
                       r"(\d{1,2})\s*(tháng|tuần)", re.I)


def age_conditions(text: str) -> List[Tuple[int, float]]:
    """Age bounds [a, b) written in an atom ("từ đủ 13 tuổi đến dưới 16 tuổi" -> (13, 16))."""
    out = []
    for m in _AGE_COND.finditer(text or ""):
        if m.group(1):
            out.append((int(m.group(1)), float(m.group(2))))
        elif m.group(3) or m.group(4):
            out.append((int(m.group(3) or m.group(4)), INF))
        else:
            out.append((0, float(m.group(5))))
    return out


def _age_evidence(quotes: Sequence[str]) -> Optional[Tuple[str, object, str]]:
    """The one birth date or stated age in the quotes; None if none or several."""
    found: Dict = {}
    for q in quotes:
        for m in _BIRTH.finditer(q or ""):
            d = parse_date(re.sub(r"[\-._]", "/", m.group(1)))
            if d:
                found.setdefault(("sinh", d), m.group(0).strip())
        for m in _AGE_SAID.finditer(q or ""):
            found.setdefault(("tuoi", int(m.group(1))), m.group(0).strip())
    if len(found) != 1:
        return None
    (kind, val), text = next(iter(found.items()))
    return kind, val, text


def _months_back(ref: Tuple[int, int], n: int) -> Tuple[int, int, None]:
    t = ref[0] * 12 + ref[1] - 1 - n
    return t // 12, t % 12 + 1, None


def act_window(general: Dict, question: str, ref: Tuple[int, int]) -> Tuple[Optional[Tuple], Tuple, str]:
    """(earliest, latest, text) for the time of the act: the extracted date; else
    "có thai N tháng" (the act about N months ago, ±1); else any time up to ref."""
    act = parse_date((general.get("ngay_thuc_hien_hanh_vi") or {}).get("gia_tri"))
    if act:
        return act, act, f"hành vi ngày {_fmt_date(act)}"
    m = _PREGNANT.search(question or "")
    if m:
        n = int(m.group(1))
        n = n if m.group(2).lower() == "tháng" else -(-n // 4)
        lo, hi = _months_back(ref, n + 1), _months_back(ref, max(n - 1, 0))
        return lo, hi, f"\"{m.group(0)}\" → hành vi khoảng {_fmt_date(lo)}–{_fmt_date(hi)}"
    now = (ref[0], ref[1], None)
    return None, now, f"chưa rõ ngày thực hiện hành vi (muộn nhất {_fmt_date(now)})"


def _age_holds(cond: Tuple[int, float], lo: int, hi: int) -> Optional[bool]:
    a, b = cond
    if lo >= a and hi < b:
        return True
    if hi < a or lo >= b:
        return False
    return None


def compute_ages(models: Sequence[Dict], pro: Dict, dfn: Dict, merged: Dict, question: str,
                 ref: Tuple[int, int]) -> List[Dict]:
    """Re-decide atoms with one age bound from the birth date (or stated age) in
    their quotes; the code's value replaces the LLM's, unknown when the date of
    the act leaves both possible. Changes merged in place."""
    notes: List[Dict] = []
    earliest, latest, act_text = act_window(merged["general"], question, ref)
    for m in models:
        for aid, info in m["menh_de"].items():
            conds = age_conditions(info["text"])
            sides = [(r, x) for r, x in (("kiem_sat", pro["atoms"].get(aid)), ("bao_chua", dfn["atoms"].get(aid))) if x]
            if len(conds) != 1 or not sides:
                continue
            ev = _age_evidence([x["trich"] for _, x in sides])
            if not ev:
                continue
            kind, val, said = ev
            if kind == "tuoi":
                lo = hi = int(val)
                why = f"\"{said}\""
            else:
                hi = age_range(val, latest)[1]
                lo = age_range(val, earliest)[0] if earliest else 0
                why = f"\"{said}\", {act_text}"
            lo = max(lo, 0)
            res = _age_holds(conds[0], lo, hi)
            span = f"{lo} tuổi" if lo == hi else f"{lo}–{hi} tuổi"
            notes.append({"ma": aid, "llm": {r: x["val"] for r, x in sides}, "code": res,
                          "can_cu": f"{why} → {span} lúc thực hiện"})
            merged["atoms"][aid] = res
            merged["disputes"] = [d for d in merged["disputes"] if d["ma"] != aid]
            merged["one_sided"] = [a for a in merged["one_sided"] if a != aid]
            if res is None:
                merged["basis"].pop(aid, None)
            else:
                merged["basis"][aid] = [("code", notes[-1]["can_cu"])]
    return notes


# ----------------------------------------------------------------- frames for the engine

def _code_label(code: str) -> str:
    parts = code.split(".")
    return f"điểm {parts[1]} khoản {parts[0]}" if len(parts) == 2 else f"khoản {parts[0]}"


def _snap(x: float) -> Tuple[float, bool]:
    """(nearest round number, whether x is just off it: a strict bound)."""
    r = float(f"{x:.8g}")  # undo the 1e-9 nudge of a strict bound
    d = abs(x - r)
    if d <= abs(x) * 1e-12:
        return r, False
    if d <= abs(x) * 2 * _JUST_BELOW:
        return r, True
    return x, False


def _iv_text(lo: float, hi: float, unit: str) -> str:
    lo_r, lo_strict = _snap(lo)
    if lo == hi:
        return f"{_fmt_num(lo_r)} {unit}"
    parts = []
    if lo:
        parts.append(f"trên {_fmt_num(lo_r)}" if lo_strict else f"từ {_fmt_num(lo_r)}")
    if hi == INF:
        if not lo_strict:
            parts.append("trở lên")
    else:
        hi_r, hi_strict = _snap(hi)
        txt = f"dưới {_fmt_num(hi_r)}" if hi_strict else _fmt_num(hi_r)
        parts.append(f"đến {txt}" if lo else (txt if hi_strict else f"không quá {txt}"))
    return " ".join(parts) + f" {unit}"


def _qty_text(m: Dict, vid: str, iv: Tuple[float, float]) -> str:
    q = m["dai_luong"][vid]
    return f"{q['mo_ta'][:60]}: {_iv_text(iv[0], iv[1], q['don_vi'])}"


def _short(text: str, n: int = 90) -> str:
    t = text.strip().rstrip(";.")
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "…"


def _need_text(m: Dict, aids: Sequence[str], vids: Sequence[str]) -> List[str]:
    out = [f"{m['dai_luong'][v]['mo_ta'][:60]} cụ thể là bao nhiêu ({m['dai_luong'][v]['don_vi']})" for v in vids]
    texts = [_short(m['menh_de'][a]['text'], 80) for a in aids]
    if len(set(texts)) < len(texts):  # two atoms that start alike: show more of each
        texts = [_short(m['menh_de'][a]['text'], 200) for a in aids]
    out += [f"Có tình tiết \"{t}\" (Điều {m['dieu']}) hay không" for t in dict.fromkeys(texts)]
    return out


def build_frame(m: Dict, res: Dict, atoms: Dict[str, Optional[bool]], nums: Dict[str, Tuple[float, float]],
                merged: Dict, asked: Sequence[str], hv_assumed: bool) -> Dict:
    """The khoản step for run_engine(frames=...): conclusion, status, premises
    and the facts still needed."""
    e = m["dieu"]
    kmap = {k["so"]: k for k in m["khoan"]}
    rmap = {k["so"]: k for k in res["khoan"]}
    premises: List[Tuple[str, str]] = []
    for aid, val in atoms.items():
        if val is None or aid not in m["menh_de"]:
            continue
        if aid == m["hanh_vi"] and hv_assumed:
            continue
        sides = merged["basis"].get(aid) or []
        who = " và ".join(ROLE_NAMES[s] for s, _ in sides)
        premises.append((f"{'Có' if val else 'Không có'}: {_short(m['menh_de'][aid]['text'])} ({who})",
                         sides[0][1] if sides else ""))
    for vid, iv in nums.items():
        sides = merged["nbasis"].get(vid) or []
        approx = merged.get("napprox", {}).get(vid)
        note = (f" (câu hỏi chỉ nêu số ước lượng: \"{approx}\")" if approx
                else " (hai bên hiểu khác nhau)" if iv[0] != iv[1] else "")
        premises.append((_qty_text(m, vid, iv) + note,
                         " / ".join(q for _, q in sides)))
    aggr_true = any(v for a, v in atoms.items() if v and a != m["hanh_vi"])
    show_it = bool("khung_hinh_phat" in asked or nums or aggr_true or res["co_ban"] == EXCLUDED
                   or {"thoi_hieu", "tuoi_chiu_trach_nhiem", "giai_doan_pham_toi"} & set(asked))
    need: List[str] = []
    chosen = res["khoan_ap_dung"]
    hv_note = (f" (với điều kiện hành vi đúng là: {_short(m['menh_de'][m['hanh_vi']]['text'], 100)})"
               if hv_assumed else "")
    if res["hanh_vi"] == EXCLUDED:
        concl = f"Theo dữ kiện của hai bên, hành vi không phải hành vi được mô tả tại Điều {e}."
        return {"show": show_it, "khoan": None, "frame": None, "status": CONDITIONAL, "concl": concl,
                "premises": premises, "need": need}
    if chosen is not None:
        k = kmap[chosen]
        why = [f"{_code_label(d['ma'])} ({_short(next(x['text'] for x in k['diem'] if x['ma'] == d['ma']), 70)})"
               for d in rmap[chosen]["diem"] if d["trang_thai"] == PROVEN]
        if not why and nums:
            why = [_qty_text(m, v, iv) for v, iv in nums.items()]
        concl = (f"Áp dụng khoản {chosen} Điều {e}: {frame_text(k['khung'])}"
                 + (f"; căn cứ: {'; '.join(why)}" if why else "") + f"{hv_note}.")
        excluded = [x["so"] for x in res["khoan"] if x["trang_thai"] == EXCLUDED and (x["nang"] or 0) > (k["nang"] or 0)]
        if excluded and nums:
            concl += f" Khoản {', '.join(map(str, excluded))} bị loại theo số liệu."
        heavier = res["khoan_mo_nang_hon"]
        if heavier:
            nxt = min(heavier, key=lambda s: kmap[s]["nang"] or 0)
            opens = [x for x in rmap[nxt]["diem"] if x["trang_thai"] == OPEN][:3]
            ex = "; ".join(_short(next(d["text"] for d in kmap[nxt]["diem"] if d["ma"] == x["ma"]), 60) for x in opens)
            concl += (f" Khung nặng hơn (khoản {', '.join(map(str, sorted(heavier)))}) chỉ áp dụng nếu có tình tiết định "
                      f"khung tăng nặng mà câu hỏi chưa nêu" + (f", ví dụ: {ex}" if ex else "") + ".")
        status = S_PROVEN if not hv_assumed and not heavier else CONDITIONAL
        return {"show": show_it, "khoan": chosen, "frame": k["khung"], "status": status, "concl": concl,
                "premises": premises, "need": need, "open": [(s, "") for s in heavier]}
    if res["co_ban"] == EXCLUDED:
        concl = (f"Theo dữ kiện, chưa đủ yếu tố cấu thành tội tại Điều {e}"
                 + (f" ({'; '.join(_qty_text(m, v, iv) for v, iv in nums.items())} không đạt mức định tội và không "
                    f"có tình tiết nào thay thế)" if nums else "") + f"{hv_note}.")
        return {"show": show_it, "khoan": None, "frame": None, "status": CONDITIONAL if hv_assumed else S_PROVEN,
                "concl": concl, "premises": premises, "need": need}
    target = m["co_ban"] if res["co_ban"] == OPEN else next((k["guard"] for k in m["khoan"]), m["co_ban"])
    aids, vids = open_items(m, target, atoms, nums)
    need = _need_text(m, aids[:2], vids[:1])
    what = "có cấu thành tội" if res["co_ban"] == OPEN else "khoản áp dụng"
    concl = (f"Chưa đủ dữ kiện để xác định {what} tại Điều {e}"
             + (f"; cần biết: {'; '.join(need)}" if need else "") + f"{hv_note}.")
    return {"show": show_it, "khoan": None, "frame": None, "status": MISSING, "concl": concl,
            "premises": premises, "need": need}


# ----------------------------------------------------------------- run

def run_l4l(g, question: str, entries: Sequence[str], ref: Tuple[int, int], ref_label: str,
            generate: Callable[..., str]) -> Optional[Dict]:
    models = [m for m in (formal_model(g, e) for e in entries) if m.get("ok")]
    if not models:
        return None
    items = render_items(models)
    sides = {}
    for role in ("kiem_sat", "bao_chua"):
        parsed, raw, retried = extract(question, items, ref_label, role, generate)
        sides[role] = {"v": validate_extraction(parsed, question, models), "raw": (raw or "")[:3000],
                       "json_loi": parsed is None, "thu_lai": retried}
    merged = merge(sides["kiem_sat"]["v"], sides["bao_chua"]["v"], [m["hanh_vi"] for m in models])
    ages = compute_ages(models, sides["kiem_sat"]["v"], sides["bao_chua"]["v"], merged, question, ref)
    asked = merged["general"].get("van_de_hoi") or []
    frames: Dict[str, Dict] = {}
    per_article: Dict[str, Dict] = {}
    disputed = {d["ma"] for d in merged["disputes"]}
    for m in models:
        atoms = {a: merged["atoms"].get(a) for a in m["menh_de"]}
        nums = {v: merged["nums"][v] for v in m["dai_luong"] if v in merged["nums"]}
        hv_assumed = atoms.get(m["hanh_vi"]) is None and m["hanh_vi"] not in disputed
        if hv_assumed:
            atoms[m["hanh_vi"]] = True  # the article passed the judge_law screening for this act
        res = evaluate_article(m, atoms, nums)
        frames[m["dieu"]] = build_frame(m, res, atoms, nums, merged, asked, hv_assumed)
        per_article[m["dieu"]] = {**res, "hanh_vi_gia_dinh": hv_assumed,
                                  "menh_de": {a: v for a, v in atoms.items() if v is not None},
                                  "dai_luong": {v: list(iv) for v, iv in nums.items()},
                                  "dieu_kien": {str(k["so"]): show(k["guard"], m["menh_de"], m["dai_luong"])
                                                for k in m["khoan"]}}
    result = run_engine(g, merged["general"], [m["dieu"] for m in models], ref, frames=frames)
    for d in merged["disputes"]:
        label = _dispute_label(models, d)
        result["facts"].append({"id": f"F{len(result['facts']) + 1}", "du_kien": label,
                                "trich": f"{d['kiem_sat'][1]} / {d['bao_chua'][1]}"})
    result["l4l"] = {
        "dieu": per_article,
        "tranh_chap": [{"ma": d["ma"], "kiem_sat": list(d["kiem_sat"]), "bao_chua": list(d["bao_chua"])}
                       for d in merged["disputes"]],
        "mot_ben": merged["one_sided"],
        "tuoi_tinh_bang_code": ages,
        "so_uoc_luong": merged.get("napprox", {}),
        "bo_loai": {r: s["v"]["bo_loai"] for r, s in sides.items()},
        "json_loi": {r: s["json_loi"] for r, s in sides.items()},
        "raw": {r: s["raw"] for r, s in sides.items()},
    }
    result["json_loi"] = any(s["json_loi"] for s in sides.values())
    result["du_kien_trich"] = {k: v for k, v in merged["general"].items() if k != "bo_loai"}
    return result


def _dispute_label(models: Sequence[Dict], d: Dict) -> str:
    text = next((m["menh_de"][d["ma"]]["text"] for m in models if d["ma"] in m["menh_de"]), d["ma"])
    fmt = lambda v: ("có" if v else "không") if isinstance(v, bool) else str(v)
    return (f"Hai bên hiểu khác nhau về \"{_short(text, 80)}\": bên buộc tội cho là {fmt(d['kiem_sat'][0])}, "
            f"bên bào chữa cho là {fmt(d['bao_chua'][0])}")


def render_l4l(result: Optional[Dict]) -> str:
    """The proof block put before the answer prompt (L4L judge rendering)."""
    if not result or not result.get("steps"):
        return ""
    lines = ["KẾT QUẢ KIỂM TRA HÌNH THỨC (hai bên — buộc tội và bào chữa — trích dữ kiện từ câu hỏi; bộ giải Z3 đối "
             "chiếu dữ kiện với điều kiện của từng khoản; số liệu do chương trình so với mức trong luật). Dùng đúng các "
             "kết luận [đã chứng minh]; kết luận [có điều kiện] phải nêu rõ điều kiện; mục [thiếu dữ kiện] thì trả lời "
             "theo từng trường hợp và đề nghị người hỏi cung cấp thêm. Nếu một dữ kiện dưới đây không đúng ý câu hỏi thì "
             "không dựa vào nó:"]
    if result.get("facts"):
        lines.append("Dữ kiện:")
        for f in result["facts"]:
            q = f" (\"{f['trich'][:120]}\")" if f.get("trich") else ""
            lines.append(f"  [{f['id']}] {f['du_kien']}{q}")
    lines.append("Suy luận:")
    for s in result["steps"]:
        prem = f" từ {', '.join(s['tien_de'])}" if s.get("tien_de") else ""
        lines.append(f"  [{s['id']}] {s['quy_tac']} — căn cứ {s['can_cu']}{prem}: {s['ket_luan']} [{s['trang_thai']}]")
    if result.get("missing"):
        lines.append("Dữ kiện còn thiếu (cần hỏi thêm người hỏi): " + "; ".join(result["missing"][:3]))
    return "\n".join(lines)
