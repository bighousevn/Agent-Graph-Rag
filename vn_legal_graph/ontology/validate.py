"""Ontology constraint checks on the graph (SHACL-like, in Python).

Each finding goes to the admin review queue (outputs/ontology/validation_report.json)
with a severity: "loi" (breaks a constraint the engine relies on) or "xem"
(unusual structure a person should look at). Nothing is changed automatically.
"""
from __future__ import annotations

import re
from typing import Dict, List

from .penalty import KIND_INDIVIDUAL, article_frames, top_of_frame_months


def validate_graph(g, gp=None) -> List[Dict]:
    from ..reasoning.engine import article_structure, load_general_part, _maybe_json

    gp = gp or load_general_part(g)
    issues: List[Dict] = []

    def add(sev, rule, node, msg):
        issues.append({"muc_do": sev, "rang_buoc": rule, "nut": node, "mo_ta": msg})

    laws = set(g.nodes_of("Law"))
    numbers: Dict[str, set] = {}
    for n in laws:
        d = g.node(n)
        numbers.setdefault(d.get("bo_luat", "BLHS"), set()).add(f"{d['entry']}{d.get('suffix') or ''}")
    for n in sorted(laws):
        d = g.node(n)
        code = d.get("bo_luat", "BLHS")
        if code in ("BLHS", "BLTTHS", "THAHS", "BLDS") and not d.get("chuong"):
            add("loi", "C1 Điều thuộc một Chương", n, "Điều không có Chương")
        if code == "BLHS" and d.get("phan") == "Phần thứ hai" and str(d.get("title", "")).startswith("Tội"):
            entry = f"{d['entry']}{d.get('suffix') or ''}"
            frames = [f for f in article_frames((article_structure(g, entry) or {}).get("khoan") or [])
                      if f["kind"] == KIND_INDIVIDUAL and f["frame"]]
            if not frames:
                add("loi", "C2 Điều về tội phạm có khung hình phạt", n, "Không đọc được khung hình phạt nào")
            for f in frames:
                fr = f["frame"]
                if fr.get("tu_min_thang") and fr.get("tu_max_thang") and fr["tu_min_thang"] > fr["tu_max_thang"]:
                    add("loi", "C3 Khung: tối thiểu ≤ tối đa", n, f"Khoản {f['khoan']}: {fr}")
            tops = [(f["khoan"], top_of_frame_months(f["frame"])) for f in frames]
            if any(tops[i][1] > tops[i + 1][1] for i in range(len(tops) - 1)):
                add("xem", "C9 Khung tăng dần theo khoản", n,
                    "Các khoản không tăng dần (" + ", ".join(f"k{k}" for k, _ in tops) + "); bộ máy chọn khoản nặng nhất có tình tiết đúng")
        # Textual references to articles of the same code that do not exist.
        text = d.get("description", "")
        for ref in re.findall(r"Điều (\d+[a-zđ]?) (?:của )?(?:Bộ luật này|Luật này)", text):
            if ref not in numbers.get(code, set()):
                add("loi", "C8 Dẫn chiếu tới Điều có thật", n, f"Nhắc tới Điều {ref} nhưng không có Điều đó trong {code}")
        for a in _maybe_json(d.get("sua_doi")) or []:
            if not a.get("effective"):
                add("xem", "C6 Sự kiện sửa đổi có ngày hiệu lực", n, a.get("text", "")[:160])
    for u, v, r in g.edges_of(["REFERS_TO", "LEGAL_DEP"]):
        if v not in laws or u not in laws:
            add("loi", "C4 Cạnh nối hai Điều", f"{u}->{v}", r)
    crimes_with_article = {v for _, v, _ in g.edges_of(["RELATED_CRIME"])}
    for c in g.nodes_of("Crime"):
        if c not in crimes_with_article:
            add("loi", "C5 Tội danh gắn với một Điều", c, "Không có Điều nào quy định tội này")
    for p in gp.problems:
        add("loi", "C7 Tham số quy tắc đọc được từ luật", "general_part", p)
    return issues
