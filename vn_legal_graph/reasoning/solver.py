"""Z3 checks of a formalized article against the facts (L4L §2.3).

L4L checks, per article, Stage I "Φ ∧ art_i is sat" and Stage II "Φ ∧ art_i ∧
cl_ij is sat", from the heaviest clause down. L4L reads full case files; a
consultation question usually leaves facts out, so satisfiable alone would make
every clause possible. Each guard G therefore gets three values:
- chứng minh (proven): Φ ∧ ¬G is unsat — the facts force G;
- loại (excluded):     Φ ∧ G is unsat — the facts rule G out;
- mở (open):           both sat — the answer depends on a fact the question lacks.
The khoản applied is the heaviest proven one; heavier open khoản are the
conditions to state (and, for the crime itself, the facts to ask for).

Before that, Φ must be consistent: an atom whose text states a number (e.g.
"... 02 người trở lên mà tỷ lệ ... từ 11% đến 30%") implies that number, so an
LLM label that contradicts a quoted number gives an unsat core. As in L4L's
feedback loop the core is revised and the check rerun: the atom labels in the
core are dropped first (numbers are quoted verbatim and compared by code), then
any remaining core facts; what was dropped is reported.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import z3

from .formalize import AND, ATOM, TRUE, atoms_in, vars_in

PROVEN, OPEN, EXCLUDED = "chung_minh", "mo", "loai"


class _Ctx:
    def __init__(self):
        self.b: Dict[str, z3.BoolRef] = {}
        self.r: Dict[str, z3.ArithRef] = {}

    def atom(self, a: str):
        if a not in self.b:
            self.b[a] = z3.Bool(f"m_{a}")
        return self.b[a]

    def var(self, v: str):
        if v not in self.r:
            self.r[v] = z3.Real(f"d_{v}")
        return self.r[v]


def _num(x: float):
    return z3.RealVal(repr(float(x))) if not float(x).is_integer() else z3.RealVal(int(x))


def to_z3(e: List, c: _Ctx):
    op = e[0]
    if op == "true":
        return z3.BoolVal(True)
    if op == "false":
        return z3.BoolVal(False)
    if op == "atom":
        return c.atom(e[1])
    if op == "range":
        _, v, lo, lo_inc, hi, hi_inc = e
        x = c.var(v)
        parts = []
        if lo is not None:
            parts.append(x >= _num(lo) if lo_inc else x > _num(lo))
        if hi is not None:
            parts.append(x <= _num(hi) if hi_inc else x < _num(hi))
        return z3.And(*parts) if parts else z3.BoolVal(True)
    if op == "not":
        return z3.Not(to_z3(e[1], c))
    if op == "and":
        return z3.And(*[to_z3(x, c) for x in e[1:]])
    if op == "or":
        return z3.Or(*[to_z3(x, c) for x in e[1:]])
    raise ValueError(f"unknown operator {op!r}")


def _status(s: z3.Solver, g) -> str:
    s.push()
    s.add(z3.Not(g))
    r1 = s.check()
    s.pop()
    if r1 == z3.unsat:
        return PROVEN
    s.push()
    s.add(g)
    r2 = s.check()
    s.pop()
    return EXCLUDED if r2 == z3.unsat else OPEN


def evaluate_article(model: Dict, atoms: Dict[str, Optional[bool]], nums: Dict[str, Tuple[float, float]],
                     max_cycles: int = 3) -> Dict:
    """atoms: id -> True/False (None or missing: unknown); nums: quantity id ->
    (lo, hi) interval (lo == hi for a quoted value)."""
    c = _Ctx()
    base_axioms = [z3.Implies(c.atom(a), to_z3(m["he_qua_so"], c))
                   for a, m in model["menh_de"].items() if m.get("he_qua_so")]
    base_axioms += [c.var(v) >= 0 for v in model["dai_luong"]]
    facts: Dict[str, Tuple[str, object]] = {}
    for a, val in atoms.items():
        if val is None or a not in model["menh_de"]:
            continue
        facts[f"a{len(facts)}"] = (f"menh_de:{a}", c.atom(a) if val else z3.Not(c.atom(a)))
    for v, (lo, hi) in nums.items():
        if v not in model["dai_luong"]:
            continue
        x = c.var(v)
        bound = x >= _num(lo) if hi == float("inf") else z3.And(x >= _num(lo), x <= _num(hi))
        facts[f"a{len(facts)}"] = (f"dai_luong:{v}", bound)
    dropped: List[str] = []
    s = None
    conflict = False
    for _ in range(max_cycles + 1):
        s = z3.Solver()
        s.add(*base_axioms)
        for name, (_, ex) in facts.items():
            s.assert_and_track(ex, name)
        if s.check() == z3.sat:
            break
        core = [str(x) for x in s.unsat_core()]
        labels = [n for n in core if facts[n][0].startswith("menh_de:")]
        for n in labels or core:
            dropped.append(facts.pop(n)[0])
    else:
        conflict = True
    # final solver without tracking, for the guard checks
    s = z3.Solver()
    s.add(*base_axioms, *[ex for _, ex in facts.values()])
    if s.check() != z3.sat:
        conflict = True
        s = z3.Solver()
        s.add(*base_axioms)

    hv = model["hanh_vi"]
    out_k = []
    for k in model["khoan"]:
        st = _status(s, to_z3(k["guard"], c))
        diem_st = []
        if st != EXCLUDED:
            for d in k["diem"]:
                diem_st.append({"ma": d["ma"], "trang_thai": _status(s, to_z3(d["dk"], c))})
        out_k.append({"so": k["so"], "nang": k["nang"], "trang_thai": st, "diem": diem_st})
    proven = [k for k in out_k if k["trang_thai"] == PROVEN]
    chosen = max(proven, key=lambda k: (k["nang"] or 0, k["so"])) if proven else None
    heavier_open = [k for k in out_k if k["trang_thai"] == OPEN
                    and (chosen is None or (k["nang"] or 0) > (chosen["nang"] or 0))]
    return {
        "hanh_vi": _status(s, c.atom(hv)),
        "co_ban": _status(s, to_z3(model["co_ban"], c)),
        "khoan": out_k,
        "khoan_ap_dung": chosen["so"] if chosen else None,
        "khoan_mo_nang_hon": [k["so"] for k in heavier_open],
        "da_bo_vi_mau_thuan": dropped,
        "mau_thuan_chua_giai": conflict,
    }


def open_items(model: Dict, expr: List, atoms: Dict[str, Optional[bool]],
               nums: Dict[str, Tuple[float, float]]) -> Tuple[List[str], List[str]]:
    """Unknown atoms and quantities that expr depends on (for "cần hỏi thêm")."""
    a = [x for x in dict.fromkeys(atoms_in(expr)) if atoms.get(x) is None and x != model["hanh_vi"]]
    # a quantity known only as an interval (an estimate, or the two sides differ)
    # is still asked for when a threshold of expr falls inside the interval
    v = [x for x in dict.fromkeys(vars_in(expr)) if x not in nums or _straddles(expr, x, *nums[x])]
    return a, v


def _straddles(expr: List, var: str, lo: float, hi: float) -> bool:
    if not isinstance(expr, list) or not expr:
        return False
    if expr[0] == "range":
        return expr[1] == var and any(b is not None and lo < b < hi for b in (expr[2], expr[4]))
    return any(_straddles(x, var, lo, hi) for x in expr[1:] if isinstance(x, list))


def smtlib(model: Dict) -> str:
    """The article as SMT-LIB 2 (Z3's own printer), for the thesis appendix."""
    c = _Ctx()
    s = z3.Solver()
    for a, m in model["menh_de"].items():
        if m.get("he_qua_so"):
            s.add(z3.Implies(c.atom(a), to_z3(m["he_qua_so"], c)))
    for k in model["khoan"]:
        g = z3.Bool(f"khoan_{model['dieu']}_{k['so']}")
        s.add(g == to_z3(k["guard"], c))
    return s.sexpr()


__all__ = ["PROVEN", "OPEN", "EXCLUDED", "evaluate_article", "open_items", "smtlib", "to_z3", "AND", "ATOM", "TRUE"]
