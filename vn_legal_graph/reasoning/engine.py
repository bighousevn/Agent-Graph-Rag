"""Symbolic inference engine over the general part of the Criminal Code.

Design (no rule is taken from the 106 development questions):
- Logic-LM (Pan et al., Findings of EMNLP 2023) and Jurayj et al. (AAAI 2026,
  "Language Models and Logic Programs for Trustworthy Tax Reasoning"): the LLM
  only turns the question into facts (``facts.py``); a deterministic program
  applies the statutes; missing facts give "cannot decide" instead of a guess.
- The statutes are the ones the thesis proposal lists (Điều 7, 9, 12, 14, 27,
  28, 55, 57, 76 BLHS). Every number (thresholds, periods, article lists,
  caps) is read from the text of those articles in the graph, so a change in
  the law text changes the rule, and nothing is typed in by hand.
- Chain of Logic (Servantez et al., Findings of ACL 2024): the khoản (penalty
  frame) is resolved by answering each điểm as an element and combining the
  answers with the article's logical structure (điểm of one khoản are OR-ed;
  the heaviest khoản with a true element applies).
- SAT-Graph RAG (de Martim, arXiv:2505.00039): amendments are Actions with an
  effective date, so the engine can tell whether the article changed after the
  act (Điều 7).

Each conclusion is a proof step with its legal basis and premises, which gives
the proposal's Proof Roadmap (a tree from facts to conclusions).
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..ontology.penalty import (KIND_INDIVIDUAL, article_frames, frame_text, khoan_list, parse_frame,
                                top_of_frame_months)

CATEGORIES = ("ít nghiêm trọng", "nghiêm trọng", "rất nghiêm trọng", "đặc biệt nghiêm trọng")
_PROCESSED_BLHS = Path(__file__).resolve().parents[2] / "data" / "processed" / "criminal_law_vn.json"

PROVEN, CONDITIONAL, MISSING = "đã chứng minh", "có điều kiện", "thiếu dữ kiện"


# ----------------------------------------------------------------- law text

@lru_cache(maxsize=2)
def _processed_articles(path: str) -> Dict[str, Dict]:
    p = Path(path)
    if not p.exists():
        return {}
    return {f"{a['id']}{a.get('suffix') or ''}": a for a in json.loads(p.read_text(encoding="utf-8"))}


def article_structure(g, entry: str) -> Optional[Dict]:
    """{"title", "chuong", "khoan": [{so, text, diem: [{ky_hieu, text}]}], "sua_doi": [...]}
    for BLHS article ``entry`` ("134", "47a"). Prefers what scripts/build_ontology.py
    stored on the Law node; falls back to the processed JSON."""
    d = node_attrs(g, f"law:{entry}")
    if d.get("cau_truc"):
        st = d["cau_truc"]
        st = json.loads(st) if isinstance(st, str) else st
        return {"title": d.get("title", ""), "chuong": d.get("chuong"), "khoan": st,
                "sua_doi": _maybe_json(d.get("sua_doi")) or []}
    a = _processed_articles(str(_PROCESSED_BLHS)).get(entry)
    if not a:
        return None
    return {"title": a.get("title", ""), "chuong": a.get("chuong"), "khoan": khoan_list(a),
            "sua_doi": _maybe_json(d.get("sua_doi")) or []}


def node_attrs(g, node: str) -> Dict:
    """Attributes of a node, {} when the graph lacks it (works for HierarGraph
    and the Neo4j store)."""
    if g is None:
        return {}
    try:
        return g.node(node) or {}
    except Exception:
        return {}


def _maybe_json(v):
    if isinstance(v, str):
        try:
            return json.loads(v)
        except ValueError:
            return None
    return v


def _khoan(art: Optional[Dict], so: int) -> Optional[Dict]:
    for k in (art or {}).get("khoan") or []:
        if int(k["so"]) == so:
            return k
    return None


def _diem_texts(k: Optional[Dict]) -> Dict[str, str]:
    return {p["ky_hieu"]: p["text"] for p in (k or {}).get("diem") or []}


def _article_numbers(text: str) -> Set[str]:
    """Article numbers in "các điều 123, 134, ... và 304" / "Điều 123, Điều 168"."""
    m = re.search(r"(?:các điều|điều)\s+([\d,\s và]+?\d)(?:\s+của|\s*$|\.)", text, re.I)
    nums = set(re.findall(r"\d+", m.group(1))) if m else set()
    nums |= set(re.findall(r"Điều (\d+)", text))
    return nums


_FRACTIONS = {"một phần hai": 0.5, "hai phần ba": 2 / 3, "ba phần tư": 0.75, "một phần ba": 1 / 3,
              "một phần tư": 0.25}


@dataclass
class GeneralPart:
    """Parameters of the general-part rules, each read from the article text."""
    thresholds: List[Tuple[str, Optional[int]]] = field(default_factory=list)  # (category, max months; None = above all)
    limitation_years: Dict[str, int] = field(default_factory=dict)
    no_limit_chapters: Set[str] = field(default_factory=set)
    no_limit_khoan: Dict[str, Set[int]] = field(default_factory=dict)
    age_14_16_articles: Set[str] = field(default_factory=set)
    age_14_16_categories: Set[str] = field(default_factory=set)
    prep_articles: Set[str] = field(default_factory=set)
    prep_14_16_articles: Set[str] = field(default_factory=set)
    attempt_life_cap_months: Optional[int] = None
    attempt_fraction: Optional[float] = None
    combined_cap_months: Dict[str, int] = field(default_factory=dict)
    entity_articles: Set[str] = field(default_factory=set)
    problems: List[str] = field(default_factory=list)


def _cat_in(text: str) -> Optional[str]:
    t = text.lower()
    for c in sorted(CATEGORIES, key=len, reverse=True):
        if c in t:
            return c
    return None


def load_general_part(g=None) -> GeneralPart:
    gp = GeneralPart()
    a9 = article_structure(g, "9")
    k = _khoan(a9, 1)
    for ky, text in _diem_texts(k).items():
        cat = _cat_in(text.split(" là ")[0]) if " là " in text else _cat_in(text)
        if not cat:
            continue
        nums = re.findall(r"đến (\d{1,2}) năm", text)
        if "chung thân" in text or "tử hình" in text:
            gp.thresholds.append((cat, None))
        elif nums:
            gp.thresholds.append((cat, int(nums[-1]) * 12))
    if len(gp.thresholds) != 4:
        gp.problems.append("Điều 9: không đọc được đủ 4 loại tội phạm")
    k = _khoan(article_structure(g, "27"), 2)
    for ky, text in _diem_texts(k).items():
        m = re.match(r"(\d{1,2}) năm đối với tội phạm (.+?);?$", text.strip())
        cat = _cat_in(text)
        if m and cat:
            gp.limitation_years[cat] = int(m.group(1))
    if len(gp.limitation_years) != 4:
        gp.problems.append("Điều 27: không đọc được thời hiệu của 4 loại tội phạm")
    for k in (article_structure(g, "28") or {}).get("khoan") or []:
        t = k["text"]
        gp.no_limit_chapters |= set(re.findall(r"Chương ([IVXLC]+)", t))
        for khoans, art in re.findall(r"(khoản \d+(?: và khoản \d+)*) Điều (\d+)", t):
            gp.no_limit_khoan.setdefault(art, set()).update(int(x) for x in re.findall(r"\d+", khoans))
    k = _khoan(article_structure(g, "12"), 2)
    if k:
        gp.age_14_16_articles = _article_numbers(k["text"])
        gp.age_14_16_categories = set(re.findall(
            r"tội phạm (ít nghiêm trọng|rất nghiêm trọng|đặc biệt nghiêm trọng|nghiêm trọng)", k["text"].lower()))
    a14 = article_structure(g, "14")
    if _khoan(a14, 2):
        gp.prep_articles = _article_numbers(_khoan(a14, 2)["text"])
    if _khoan(a14, 3):
        gp.prep_14_16_articles = _article_numbers(_khoan(a14, 3)["text"])
    k = _khoan(article_structure(g, "57"), 3)
    if k:
        m = re.search(r"tù chung thân hoặc tử hình thì áp dụng hình phạt tù không quá (\d+) năm", k["text"])
        gp.attempt_life_cap_months = int(m.group(1)) * 12 if m else None
        gp.attempt_fraction = next((v for w, v in _FRACTIONS.items() if f"không quá {w}" in k["text"]), None)
    k = _khoan(article_structure(g, "55"), 1)
    a = _diem_texts(k).get("a", "")
    m1 = re.search(r"không được vượt quá (\d+) năm đối với hình phạt cải tạo không giam giữ", a)
    m2 = re.search(r"(\d+) năm đối với hình phạt tù có thời hạn", a)
    if m1:
        gp.combined_cap_months["cai_tao_khong_giam_giu"] = int(m1.group(1)) * 12
    if m2:
        gp.combined_cap_months["tu_co_thoi_han"] = int(m2.group(1)) * 12
    a76 = article_structure(g, "76") or {}
    text76 = " ".join([k["text"] for k in a76.get("khoan") or []]) or _processed_preamble("76")
    gp.entity_articles = _article_numbers(text76)
    return gp


def _processed_preamble(entry: str) -> str:
    a = _processed_articles(str(_PROCESSED_BLHS)).get(entry) or {}
    return a.get("preamble", "")


def category_of(frame: Optional[Dict], gp: GeneralPart) -> Optional[str]:
    top = top_of_frame_months(frame)
    if top is None:
        return None
    for cat, limit in gp.thresholds:
        if limit is None or top <= limit:
            return cat
    return gp.thresholds[-1][0] if gp.thresholds else None


# ----------------------------------------------------------------- dates

def parse_date(val) -> Optional[Tuple[int, Optional[int], Optional[int]]]:
    """(year, month or None, day or None) from "dd/mm/yyyy", "mm/yyyy", "yyyy"."""
    if val is None:
        return None
    s = str(val).strip()
    m = re.fullmatch(r"(\d{1,2})[/\-.](\d{1,2})[/\-.]((?:19|20)\d{2})", s)
    if m:
        return int(m.group(3)), int(m.group(2)), int(m.group(1))
    m = re.fullmatch(r"(\d{1,2})[/\-.]((?:19|20)\d{2})", s)
    if m:
        return int(m.group(2)), int(m.group(1)), None
    m = re.fullmatch(r"((?:19|20)\d{2})", s)
    if m:
        return int(m.group(1)), None, None
    return None


def _fmt_date(d: Tuple[int, Optional[int], Optional[int]]) -> str:
    y, m, dd = d
    if dd and m:
        return f"{dd:02d}/{m:02d}/{y}"
    if m:
        return f"{m:02d}/{y}"
    return str(y)


def _cmp(a: Tuple, b: Tuple) -> Optional[int]:
    """-1/0/1 comparing two partial dates; None when the known parts are equal
    but one date lacks the part that would decide."""
    for x, y in zip(a, b):
        if x is None or y is None:
            return None
        if x != y:
            return -1 if x < y else 1
    return 0


def age_range(birth, act) -> Optional[Tuple[int, int]]:
    """Possible ages in full years at the act (lo, hi)."""
    if not birth or not act:
        return None
    by, bm, bd = birth
    ay, am, ad = act
    base = ay - by
    c = _cmp((am, ad), (bm, bd)) if am and bm else None
    if c is None:
        return base - 1, base
    return (base, base) if c >= 0 else (base - 1, base - 1)


# ----------------------------------------------------------------- engine

@dataclass
class Step:
    id: str
    rule: str
    basis: str
    premises: List[str]
    conclusion: str
    status: str

    def as_dict(self) -> Dict:
        return {"id": self.id, "quy_tac": self.rule, "can_cu": self.basis, "tien_de": self.premises,
                "ket_luan": self.conclusion, "trang_thai": self.status}


class _Proof:
    def __init__(self):
        self.facts: List[Dict] = []
        self.steps: List[Step] = []
        self.missing: List[str] = []
        self.sources: List[str] = []

    def fact(self, label: str, quote: str) -> str:
        fid = f"F{len(self.facts) + 1}"
        self.facts.append({"id": fid, "du_kien": label, "trich": quote})
        return fid

    def step(self, rule: str, basis: str, premises: Sequence[str], conclusion: str, status: str,
             source_articles: Sequence[str] = ()) -> str:
        sid = f"S{len(self.steps) + 1}"
        self.steps.append(Step(sid, rule, basis, list(premises), conclusion, status))
        for a in source_articles:
            if a not in self.sources:
                self.sources.append(a)
        return sid

    def need(self, what: str):
        if what not in self.missing:
            self.missing.append(what)


def resolve_frame(entry: str, art: Dict, elements: List[Dict]) -> Dict:
    """Chain-of-Logic khoản resolution for one crime article.

    elements: [{"ma": "2.a" | "3", "ket_qua": "dung" | "chua_ro", "trich": ...}]
    Returns {"khoan", "frame", "true": [codes], "open": [(khoan, code, frame)], "base"}."""
    frames = {f["khoan"]: f for f in article_frames(art.get("khoan") or []) if f["kind"] == KIND_INDIVIDUAL and f["frame"]}
    if not frames:
        return {}
    by_khoan: Dict[int, Dict[str, List[str]]] = {}
    for e in elements:
        code = str(e.get("ma", "")).strip()
        kh = int(code.split(".")[0]) if code.split(".")[0].isdigit() else None
        if kh not in frames:
            continue
        res = e.get("ket_qua")
        if res in ("dung", "chua_ro"):
            by_khoan.setdefault(kh, {"dung": [], "chua_ro": []})[res].append(code)
    weight = {kh: top_of_frame_months(f["frame"]) for kh, f in frames.items()}
    true_k = [kh for kh, v in by_khoan.items() if v["dung"]]
    # Base frame: khoản 1, unless khoản 1 is itself an aggravated list and a
    # later khoản is the residual case ("không thuộc các trường hợp ... khoản 1").
    base = 1 if 1 in frames else min(frames)
    for kh in frames:
        k = _khoan(art, kh)
        if k and "không thuộc các trường hợp quy định tại khoản" in k["text"]:
            base = kh
    chosen = max(true_k, key=lambda kh: (weight[kh], kh)) if true_k else base
    open_ = [(kh, code) for kh, v in by_khoan.items() for code in v["chua_ro"]
             if weight[kh] > weight[chosen]]
    return {"khoan": chosen, "frame": frames[chosen]["frame"], "true": by_khoan.get(chosen, {}).get("dung", []),
            "open": sorted(open_), "base": chosen == base and not true_k, "frames": frames}


def _ref_tuple(ref: Tuple[int, int]) -> Tuple[int, Optional[int], Optional[int]]:
    return ref[0], ref[1], None


def run_engine(g, facts: Dict, crime_entries: Sequence[str], ref: Tuple[int, int],
               gp: Optional[GeneralPart] = None, frames: Optional[Dict[str, Dict]] = None) -> Dict:
    """Apply the general-part rules to validated facts (facts.validate_facts).

    crime_entries: BLHS article numbers of the crimes under discussion, most
    relevant first. ref: (year, month) of "today" for the question.
    frames: the khoản of each crime already decided by the L4L solver
    (l4l.build_frame); when given it replaces the Chain-of-Logic resolution."""
    gp = gp or load_general_part(g)
    pr = _Proof()
    asked = set(facts.get("van_de_hoi") or [])
    ref_d = _ref_tuple(ref)

    act = parse_date((facts.get("ngay_thuc_hien_hanh_vi") or {}).get("gia_tri"))
    f_act = pr.fact(f"Thời điểm thực hiện hành vi: {_fmt_date(act)}", facts["ngay_thuc_hien_hanh_vi"]["trich"]) if act else None

    # ---- penalty frame per crime (Chain of Logic) and its category (Điều 9)
    resolved: Dict[str, Dict] = {}
    is_entity = (facts.get("chu_the") or {}).get("gia_tri") == "phap_nhan_thuong_mai"
    for entry in list(crime_entries)[:2]:
        art = article_structure(g, entry)
        if not art or is_entity:
            continue  # a legal entity is punished under the article's own khoản for entities (below)
        if frames is not None:
            fr = frames.get(entry)
            if not fr or not fr.get("show"):
                continue
            prem = [pr.fact(lbl, q) for lbl, q in fr.get("premises") or []]
            basis = f"BLHS Điều {entry}" + (f" khoản {fr['khoan']}" if fr.get("khoan") else "")
            s_frame = pr.step("Kiểm tra điều kiện từng khoản (L4L, bộ giải Z3)", basis, prem, fr["concl"],
                              fr["status"], [f"BLHS Điều {entry}"])
            for n in fr.get("need") or []:
                pr.need(n)
            if fr.get("khoan") is None:
                continue
            all_frames = {f["khoan"]: f for f in article_frames(art.get("khoan") or [])
                          if f["kind"] == KIND_INDIVIDUAL and f["frame"]}
            r = {"khoan": fr["khoan"], "frame": fr["frame"], "true": [], "open": fr.get("open") or [],
                 "base": False, "frames": all_frames, "answered": True}
            cat = category_of(r["frame"], gp)
            s_cat = None
            if cat:
                s_cat = pr.step("Phân loại tội phạm", "BLHS Điều 9 khoản 1", [s_frame],
                                f"Mức cao nhất của khung là {_top_text(r['frame'])} → tội phạm {cat}.", fr["status"],
                                ["BLHS Điều 9"])
            resolved[entry] = {**r, "category": cat, "step_frame": s_frame, "step_cat": s_cat}
            continue
        elems = next((x.get("diem") or [] for x in facts.get("dieu_luat") or [] if str(x.get("dieu")) == entry), [])
        r = resolve_frame(entry, art, elems)
        if not r:
            continue
        wants = asked & {"khung_hinh_phat", "thoi_hieu", "tuoi_chiu_trach_nhiem", "giai_doan_pham_toi"}
        stage_v = (facts.get("giai_doan") or {}).get("gia_tri")
        has_age = bool((facts.get("tuoi") or {}).get("gia_tri") or (facts.get("ngay_sinh") or {}).get("gia_tri"))
        if not elems and not wants and stage_v not in ("chuan_bi", "chua_dat") and not has_age:
            continue
        r["answered"] = bool(elems)
        prem = []
        for e in elems:
            if e.get("ket_qua") == "dung" and str(e.get("ma")) in r["true"]:
                prem.append(pr.fact(f"Tình tiết {_code_text(e['ma'])} Điều {entry}", e.get("trich", "")))
        label = f"BLHS Điều {entry}"
        if r["true"]:
            codes = ", ".join(_code_text(c) for c in r["true"])
            concl = (f"Có tình tiết {codes} → áp dụng khoản {r['khoan']} Điều {entry}: "
                     f"{frame_text(r['frame'])}.")
        else:
            concl = (f"Câu hỏi không nêu tình tiết định khung tăng nặng → khung cơ bản khoản {r['khoan']} "
                     f"Điều {entry}: {frame_text(r['frame'])}.")
        status = PROVEN if r["true"] or (elems and not r["open"]) else CONDITIONAL
        if not elems:
            concl = (f"Câu hỏi chưa nêu tình tiết định khung → khung cơ bản khoản {r['khoan']} Điều {entry}: "
                     f"{frame_text(r['frame'])}; nếu có tình tiết định khung tăng nặng thì áp dụng khoản tương ứng.")
        if r["open"]:
            alt = "; ".join(f"nếu có tình tiết {_code_text(c)} thì khoản {kh} ({frame_text(r['frames'][kh]['frame'])})"
                            for kh, c in r["open"][:4])
            concl += f" Chưa rõ: {alt}."
            for kh, c in r["open"][:4]:
                pr.need(f"Có tình tiết {_code_text(c)} Điều {entry} hay không")
        s_frame = pr.step("Xác định khung hình phạt (Chain of Logic)", f"{label} khoản {r['khoan']}", prem, concl,
                          status, [label])
        cat = category_of(r["frame"], gp)
        s_cat = None
        if cat:
            s_cat = pr.step("Phân loại tội phạm", "BLHS Điều 9 khoản 1", [s_frame],
                            f"Mức cao nhất của khung là {_top_text(r['frame'])} → tội phạm {cat}.", status,
                            ["BLHS Điều 9"])
        resolved[entry] = {**r, "category": cat, "step_frame": s_frame, "step_cat": s_cat}

    main = next(iter(resolved.items()), None)

    # ---- statute of limitations (Điều 27, 28)
    if main and "thoi_hieu" in asked and gp.limitation_years:
        entry, r = main
        art = article_structure(g, entry) or {}
        chapter = art.get("chuong")
        prem = [p for p in (r.get("step_cat"), f_act) if p]
        if chapter in gp.no_limit_chapters or r["khoan"] in gp.no_limit_khoan.get(entry, set()):
            pr.step("Không áp dụng thời hiệu", "BLHS Điều 28", [r["step_frame"]],
                    f"Điều {entry} khoản {r['khoan']} thuộc trường hợp không áp dụng thời hiệu truy cứu trách nhiệm hình sự.",
                    PROVEN, ["BLHS Điều 28"])
        elif r.get("category") and act:
            years = gp.limitation_years.get(r["category"])
            expiry = (act[0] + years, act[1], act[2])
            c = _cmp(expiry, ref_d)
            state = ("đã hết thời hiệu" if c is not None and c <= 0 else
                     "chưa hết thời hiệu" if c is not None else "đang ở mốc hết thời hiệu (cần ngày cụ thể)")
            r_status = PROVEN if (c is not None and not r["open"] and r.get("answered")) else CONDITIONAL
            pr.step("Thời hiệu truy cứu trách nhiệm hình sự", "BLHS Điều 27 khoản 2, khoản 3", prem,
                    f"Tội phạm {r['category']}: thời hiệu {years} năm tính từ {_fmt_date(act)}, hết vào "
                    f"{_fmt_date(expiry)}; đến tháng {ref[1]}/{ref[0]} {state}, với điều kiện trong thời gian đó "
                    "người phạm tội không phạm tội mới có mức cao nhất của khung trên 01 năm tù và không trốn tránh "
                    "đã bị truy nã (nếu có thì thời hiệu tính lại).", r_status, ["BLHS Điều 27"])
        elif "thoi_hieu" in asked:
            if not act:
                pr.need("Thời điểm (ngày/tháng/năm) thực hiện hành vi")
            yrs = ", ".join(f"{y} năm với tội {c}" for c, y in gp.limitation_years.items())
            pr.step("Thời hiệu truy cứu trách nhiệm hình sự", "BLHS Điều 27 khoản 2", prem,
                    f"Chưa đủ dữ kiện để tính; thời hiệu là {yrs}, tính từ ngày thực hiện hành vi.", MISSING,
                    ["BLHS Điều 27"])
    elif "thoi_hieu" in asked and not main:
        pr.need("Tội danh và khoản cụ thể bị xem xét")

    # ---- age of criminal responsibility (Điều 12) and stage (Điều 14, 15, 57)
    age = _age_at_act(facts, act, ref)
    stage = (facts.get("giai_doan") or {}).get("gia_tri")
    if age:
        lo, hi, f_age = age[0], age[1], pr.fact(age[2], age[3])
        entry = main[0] if main else None
        cat = main[1].get("category") if main else None
        prem = [f_age] + ([main[1]["step_cat"]] if main and main[1].get("step_cat") else [])
        if hi < 14:
            pr.step("Tuổi chịu trách nhiệm hình sự", "BLHS Điều 12", prem,
                    f"Lúc thực hiện hành vi chưa đủ 14 tuổi → không phải chịu trách nhiệm hình sự.", PROVEN, ["BLHS Điều 12"])
        elif lo >= 16:
            pr.step("Tuổi chịu trách nhiệm hình sự", "BLHS Điều 12 khoản 1", prem,
                    "Lúc thực hiện hành vi đã đủ 16 tuổi → chịu trách nhiệm hình sự về mọi tội phạm "
                    "(trừ khi Bộ luật quy định khác).", PROVEN, ["BLHS Điều 12"])
        elif lo >= 14 and hi < 16:
            listed = entry in gp.age_14_16_articles if entry else None
            if stage == "chuan_bi" and entry:
                ok = entry in gp.prep_14_16_articles
                pr.step("Tuổi chịu trách nhiệm hình sự (chuẩn bị phạm tội)", "BLHS Điều 14 khoản 3", prem,
                        f"Từ đủ 14 đến dưới 16 tuổi chuẩn bị phạm tội: {'phải' if ok else 'không phải'} chịu trách "
                        f"nhiệm hình sự về Điều {entry}.", PROVEN, ["BLHS Điều 14"])
            elif listed is False:
                pr.step("Tuổi chịu trách nhiệm hình sự", "BLHS Điều 12 khoản 2", prem,
                        f"Từ đủ 14 đến dưới 16 tuổi, Điều {entry} không thuộc danh sách tại khoản 2 Điều 12 → "
                        "không phải chịu trách nhiệm hình sự về tội này.", PROVEN, ["BLHS Điều 12"])
            elif listed and cat:
                ok = cat in gp.age_14_16_categories
                pr.step("Tuổi chịu trách nhiệm hình sự", "BLHS Điều 12 khoản 2", prem,
                        f"Từ đủ 14 đến dưới 16 tuổi, Điều {entry} có trong danh sách nhưng chỉ chịu trách nhiệm với "
                        f"tội phạm {' hoặc '.join(sorted(gp.age_14_16_categories))}; tội ở khung này là {cat} → "
                        f"{'phải' if ok else 'không phải'} chịu trách nhiệm hình sự.",
                        PROVEN if main and not main[1]["open"] else CONDITIONAL, ["BLHS Điều 12"])
            else:
                pr.step("Tuổi chịu trách nhiệm hình sự", "BLHS Điều 12 khoản 2", prem,
                        "Từ đủ 14 đến dưới 16 tuổi chỉ chịu trách nhiệm hình sự về tội phạm rất nghiêm trọng, đặc "
                        "biệt nghiêm trọng tại các điều liệt kê ở khoản 2 Điều 12.", CONDITIONAL, ["BLHS Điều 12"])
        else:
            pr.step("Tuổi chịu trách nhiệm hình sự", "BLHS Điều 12", prem,
                    f"Tuổi lúc thực hiện hành vi là {lo} hoặc {hi}, nằm ở mốc 14/16 tuổi → cần ngày sinh và ngày thực "
                    "hiện hành vi cụ thể để xác định.", CONDITIONAL, ["BLHS Điều 12"])
            pr.need("Ngày sinh và ngày thực hiện hành vi cụ thể")
    elif "tuoi_chiu_trach_nhiem" in asked:
        pr.need("Ngày sinh (hoặc tuổi) của người thực hiện hành vi và thời điểm thực hiện")

    if stage in ("chuan_bi", "chua_dat") and main:
        entry, r = main
        f_stage = pr.fact("Giai đoạn: " + ("chuẩn bị phạm tội" if stage == "chuan_bi" else "phạm tội chưa đạt"),
                          facts["giai_doan"].get("trich", ""))
        if stage == "chuan_bi" and not (age and age[1] < 16):
            ok = entry in gp.prep_articles
            pr.step("Chuẩn bị phạm tội", "BLHS Điều 14 khoản 2", [f_stage],
                    f"Chuẩn bị phạm tội Điều {entry}: {'phải' if ok else 'không phải'} chịu trách nhiệm hình sự"
                    + (" (hình phạt theo khung về chuẩn bị phạm tội của điều luật, Điều 57 khoản 2)." if ok else "."),
                    PROVEN, ["BLHS Điều 14"])
        elif stage == "chua_dat" and gp.attempt_fraction:
            fr = r["frame"]
            if fr.get("chung_than") or fr.get("tu_hinh"):
                cap = f"tù không quá {gp.attempt_life_cap_months // 12} năm" if gp.attempt_life_cap_months else "?"
            elif fr.get("tu_max_thang"):
                cap = f"tù không quá {_months_text(fr['tu_max_thang'] * gp.attempt_fraction)}"
            else:
                cap = None
            if cap:
                pr.step("Phạm tội chưa đạt", "BLHS Điều 57 khoản 3", [f_stage, r["step_frame"]],
                        f"Phạm tội chưa đạt, khung khoản {r['khoan']} Điều {entry} → {cap}.",
                        PROVEN if not r["open"] else CONDITIONAL, ["BLHS Điều 57"])

    # ---- several sentences (Điều 55)
    sentences = facts.get("hinh_phat_da_tuyen") or []
    if len(sentences) >= 2:
        prem = [pr.fact(f"Hình phạt đã tuyên: {_sentence_text(s)}", s.get("trich", "")) for s in sentences]
        kinds = {s.get("loai") for s in sentences}
        if "tu_hinh" in kinds:
            concl, basis = "Hình phạt chung là tử hình.", "BLHS Điều 55 khoản 1 điểm d"
        elif "tu_chung_than" in kinds:
            concl, basis = "Hình phạt chung là tù chung thân.", "BLHS Điều 55 khoản 1 điểm c"
        else:
            months = 0.0
            for s in sentences:
                m = float(s.get("so_thang") or 0)
                months += m / 3 if s.get("loai") == "cai_tao_khong_giam_giu" and "tu_co_thoi_han" in kinds else m
            only_reform = kinds == {"cai_tao_khong_giam_giu"}
            cap = gp.combined_cap_months.get("cai_tao_khong_giam_giu" if only_reform else "tu_co_thoi_han")
            total = min(months, cap) if cap else months
            kind = "cải tạo không giam giữ" if only_reform else "tù"
            concl = (f"Cộng các hình phạt{' (3 ngày cải tạo không giam giữ = 1 ngày tù)' if not only_reform and 'cai_tao_khong_giam_giu' in kinds else ''}"
                     f": {_months_text(months)} {kind}" + (f", vượt mức tối đa nên hình phạt chung là {_months_text(cap)}" if cap and months > cap else "")
                     + ".")
            basis = "BLHS Điều 55 khoản 1 điểm a" + (", b" if not only_reform and "cai_tao_khong_giam_giu" in kinds else "")
        pr.step("Tổng hợp hình phạt nhiều tội", basis, prem, concl, PROVEN, ["BLHS Điều 55"])
    elif "tong_hop_hinh_phat" in asked:
        pr.need("Loại và mức hình phạt đã tuyên cho từng tội")

    # ---- commercial legal entity (Điều 75, 76)
    subj = (facts.get("chu_the") or {}).get("gia_tri")
    if subj == "phap_nhan_thuong_mai" and gp.entity_articles:
        f_s = pr.fact("Chủ thể: pháp nhân thương mại", facts["chu_the"].get("trich", ""))
        for entry in list(crime_entries)[:2]:
            ok = entry in gp.entity_articles
            concl = f"Pháp nhân thương mại {'phải' if ok else 'không phải'} chịu trách nhiệm hình sự về tội tại Điều {entry}"
            ent_k = [f["khoan"] for f in article_frames((article_structure(g, entry) or {}).get("khoan") or [])
                     if f["kind"] == "phap_nhan"]
            if ok and ent_k:
                concl += f"; hình phạt đối với pháp nhân theo khoản {', '.join(map(str, ent_k))} Điều {entry}"
            pr.step("Phạm vi trách nhiệm hình sự của pháp nhân thương mại", "BLHS Điều 76", [f_s], concl + ".",
                    PROVEN, ["BLHS Điều 76"])

    # ---- law in force at the time of the act (Điều 7) — SAT-Graph RAG point-in-time check
    if act:
        for entry, r in resolved.items():
            art = article_structure(g, entry) or {}
            later = []
            for a in art.get("sua_doi") or []:
                eff = parse_date("/".join(reversed(a["effective"].split("-")))) if a.get("effective") else None
                if not eff:
                    continue
                c = _cmp(act, eff)
                relevant = a.get("khoan") in (None, r["khoan"]) or a.get("level") == "dieu"
                if relevant and (c is None or c < 0):
                    later.append((a, c))
            if later:
                laws = sorted({f"{a['source']} (hiệu lực {_fmt_date(parse_date('/'.join(reversed(a['effective'].split('-')))))})"
                               for a, _ in later})
                unsure = any(c is None for _, c in later)
                pr.step("Hiệu lực của điều luật theo thời gian", "BLHS Điều 7", [p for p in (f_act, r["step_frame"]) if p],
                        f"Điều {entry} (khoản {r['khoan']}) đã được sửa đổi theo {', '.join(laws)}"
                        + (", có thể sau" if unsure else ", sau") + " thời điểm thực hiện hành vi; văn bản trong tài liệu là "
                        "bản hiện hành. Theo Điều 7: áp dụng điều luật có hiệu lực lúc thực hiện hành vi; quy định mới "
                        "có lợi cho người phạm tội thì được áp dụng, quy định mới bất lợi thì không áp dụng.",
                        CONDITIONAL, ["BLHS Điều 7"])
    elif "hieu_luc_theo_thoi_gian" in asked:
        pr.need("Thời điểm thực hiện hành vi")

    return {
        "facts": pr.facts,
        "steps": [s.as_dict() for s in pr.steps],
        "missing": pr.missing,
        "sources": pr.sources,
        "general_part_problems": gp.problems,
    }


def _code_text(code: str) -> str:
    parts = str(code).split(".")
    if len(parts) == 2:
        return f"điểm {parts[1]} khoản {parts[0]}"
    return f"khoản {parts[0]}"


def _top_text(frame: Dict) -> str:
    if frame.get("tu_hinh"):
        return "tử hình"
    if frame.get("chung_than"):
        return "tù chung thân"
    if frame.get("tu_max_thang") is not None:
        return f"{_months_text(frame['tu_max_thang'])} tù"
    if frame.get("cai_tao_max_thang"):
        return f"cải tạo không giam giữ {_months_text(frame['cai_tao_max_thang'])}"
    return "phạt tiền"


def _months_text(m: float) -> str:
    m = int(round(m))
    y, r = divmod(m, 12)
    if y and r:
        return f"{y} năm {r} tháng"
    if y:
        return f"{y} năm"
    return f"{r} tháng"


def _sentence_text(s: Dict) -> str:
    names = {"tu_co_thoi_han": "tù", "cai_tao_khong_giam_giu": "cải tạo không giam giữ",
             "tu_chung_than": "tù chung thân", "tu_hinh": "tử hình"}
    kind = names.get(s.get("loai"), str(s.get("loai")))
    return f"{kind} {_months_text(float(s['so_thang']))}" if s.get("so_thang") else kind


def _age_at_act(facts: Dict, act, ref) -> Optional[Tuple[int, int, str, str]]:
    age = facts.get("tuoi") or {}
    birth = parse_date((facts.get("ngay_sinh") or {}).get("gia_tri"))
    if birth and act:
        r = age_range(birth, act)
        if r:
            return r[0], r[1], f"Ngày sinh {_fmt_date(birth)}, thực hiện hành vi {_fmt_date(act)} → {r[0]}" + \
                (f"-{r[1]}" if r[1] != r[0] else "") + " tuổi lúc thực hiện", facts["ngay_sinh"].get("trich", "")
    val = age.get("gia_tri")
    if isinstance(val, (int, float)) and 0 < val < 120:
        n = int(val)
        if age.get("luc") == "khi_pham_toi":
            return n, n, f"{n} tuổi lúc thực hiện hành vi", age.get("trich", "")
        if act:
            diff = ref[0] - act[0]
            return n - diff - 1, n - diff, f"Hiện {n} tuổi, hành vi năm {act[0]}", age.get("trich", "")
    return None


# ----------------------------------------------------------------- rendering

def render_proof(result: Dict) -> str:
    """The block put before the answer prompt (empty when no rule applied)."""
    if not result or not result.get("steps"):
        return ""
    lines = ["KẾT QUẢ SUY LUẬN KÝ HIỆU (bộ máy suy luận áp dụng các điều luật phần chung lên dữ kiện trích từ câu hỏi; "
             "dùng đúng các kết luận này, không tự tính lại; kết luận \"có điều kiện\" phải nêu rõ điều kiện; nếu có "
             "\"dữ kiện còn thiếu\" thì trả lời theo từng trường hợp và đề nghị người hỏi cung cấp thêm):"]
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
        lines.append("Dữ kiện còn thiếu (cần hỏi thêm người hỏi): " + "; ".join(result["missing"]))
    return "\n".join(lines)


def proof_tree(result: Dict) -> Dict:
    """Proof Roadmap as a tree: each conclusion with its premises as children."""
    facts = {f["id"]: {"id": f["id"], "loai": "du_kien", "noi_dung": f["du_kien"], "trich": f.get("trich", ""), "con": []}
             for f in result.get("facts") or []}
    steps = {}
    used = set()
    for s in result.get("steps") or []:
        children = []
        for p in s.get("tien_de") or []:
            used.add(p)
            children.append(steps.get(p) or facts.get(p) or {"id": p, "loai": "?", "noi_dung": p, "con": []})
        steps[s["id"]] = {"id": s["id"], "loai": "suy_luan", "noi_dung": s["ket_luan"], "can_cu": s["can_cu"],
                          "quy_tac": s["quy_tac"], "trang_thai": s["trang_thai"], "con": children}
    roots = [n for sid, n in steps.items() if sid not in used]
    return {"goc": roots, "can_hoi_them": result.get("missing") or []}
