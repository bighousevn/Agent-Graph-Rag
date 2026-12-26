"""The query graph of a question (thesis proposal, step 1: the question becomes
a normalized "Đồ thị truy vấn").

Built by code, without an LLM call, from the element sheet of consult.py
(persons, events, relations, what the asker wants, missing facts) and from the
articles the pipeline kept for the answer. Article nodes carry the id of the
article in the knowledge graph ("law:173"), so the query graph joins the legal
graph there.

    {"nut": [{"id", "loai", "nhan", ...}], "canh": [{"tu", "den", "loai"}]}

A person is tied to an event only when the event's text names the role of that
person (event_edges says who acts and who is acted on); otherwise the event
hangs on the question node.

The graph is an output of the run. It is not read by the retrieval or by any
prompt, so building it changes no answer.
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Tuple

from ..qa.citations import citation_label, label_key

NODE_TYPES = {
    "CauHoi": "Câu hỏi",
    "NhanVat": "Nhân vật",
    "SuKien": "Sự kiện",
    "QuanHe": "Quan hệ",
    "TinhTiet": "Tình tiết then chốt",
    "VanDe": "Vấn đề pháp lý",
    "YeuCau": "Điều người hỏi muốn",
    "DuKienThieu": "Dữ kiện còn thiếu",
    "DieuLuat": "Điều luật",
}
EDGE_TYPES = {
    "co_nhan_vat": "có nhân vật",
    "thuc_hien": "thực hiện",
    "tac_dong": "tác động tới",
    "lien_quan": "liên quan tới",
    "quan_he": "có quan hệ với",
    "co_su_kien": "có sự kiện",
    "co_quan_he": "có quan hệ",
    "co_tinh_tiet": "có tình tiết",
    "dat_ra": "đặt ra vấn đề",
    "muon": "muốn",
    "con_thieu": "còn thiếu",
    "xet": "xét điều luật",
    "ap_dung": "điều luật ứng viên",
    "trich_dan": "trích trong câu trả lời",
}
_SHEET_NODES = (("tinh_tiet_then_chot", "TinhTiet", "co_tinh_tiet"), ("van_de_phap_ly", "VanDe", "dat_ra"),
                ("nguoi_hoi_muon", "YeuCau", "muon"), ("con_thieu", "DuKienThieu", "con_thieu"))
_WORD = r"0-9a-zà-ỹđ"
_PASSIVE = re.compile(r"(?: \([^()]*\))?(?: (?:đã|đang|từng|cũng|vẫn|sẽ|có thể|lại))* (?:bị|được) ")


def _norm(s: str) -> str:
    return " ".join(str(s or "").lower().split())


def role_names(role: str) -> List[str]:
    """Names under which a role can appear in the text of an event: the role
    without its bracket, and the bracket's own text ("Bên kia (người bán)")."""
    role = _norm(role)
    inner = re.findall(r"\(([^()]*)\)", role)
    outer = " ".join(re.sub(r"\([^()]*\)", " ", role).split())
    names = [outer, *(" ".join(x.split()) for x in inner)]
    return [n for i, n in enumerate(names) if len(n) >= 3 and n not in names[:i]]


def find_roles(text: str, people: List[Dict]) -> List[Tuple[int, int]]:
    """[(position, person index)] in reading order. Longer names are matched
    first and masked, so "bố người hỏi" is not also read as "người hỏi"."""
    text = _norm(text)
    names = sorted(((n, i) for i, p in enumerate(people) for n in role_names(p.get("vai"))),
                   key=lambda x: (-len(x[0]), x[1]))
    owners: Dict[str, set] = {}
    for n, i in names:
        owners.setdefault(n, set()).add(i)
    found: Dict[int, int] = {}
    for n, i in names:
        ambiguous = len(owners[n]) > 1  # two people share the name: tie neither
        for m in list(re.finditer(rf"(?<![{_WORD}]){re.escape(n)}(?![{_WORD}])", text)):
            if not ambiguous:
                found[i] = min(found.get(i, m.start()), m.start())
            text = text[:m.start()] + "\0" * (m.end() - m.start()) + text[m.end():]
    return sorted((pos, i) for i, pos in found.items())


def event_edges(text: str, people: List[Dict]) -> List[Tuple[str, int]]:
    """[(edge type, person index)] of an event. The sheet writes events as "who
    does what", so the role that opens the sentence acts, unless it is followed
    by "bị"/"được": then the event acts on it, and the role right after that word acts."""
    text = _norm(text)
    roles = find_roles(text, people)
    kinds = {i: "thuc_hien" if pos == 0 else "lien_quan" for pos, i in roles}
    if roles and roles[0][0] == 0:
        first = roles[0][1]
        name = max((n for n in role_names(people[first].get("vai")) if text.startswith(n)), key=len)
        passive = _PASSIVE.match(text[len(name):])
        if passive:
            kinds[first] = "tac_dong"
            agent = len(name) + passive.end()
            kinds.update({i: "thuc_hien" for pos, i in roles if pos == agent})
    return [(kinds[i], i) for _, i in roles]


def build_query_graph(question: str, sheet: Optional[Dict], laws: Iterable[Dict] = ()) -> Optional[Dict]:
    """laws: [{"id": "law:173", "nhan": "BLHS Điều 173", "ap_dung": bool, "trich_dan": bool}].
    None without a usable sheet."""
    if not sheet or sheet.get("_json_loi"):
        return None
    nodes: List[Dict] = [{"id": "q", "loai": "CauHoi", "nhan": " ".join(str(question or "").split())[:200]}]
    if sheet.get("giai_doan_xu_ly"):
        nodes[0]["giai_doan"] = sheet["giai_doan_xu_ly"]
    edges: List[Dict] = []

    def edge(a: str, b: str, kind: str, **extra) -> None:
        e = {"tu": a, "den": b, "loai": kind, **extra}
        if e not in edges:
            edges.append(e)

    people = sheet.get("nhan_vat") or []
    for i, p in enumerate(people):
        node = {"id": f"nv{i + 1}", "loai": "NhanVat", "nhan": p.get("vai") or p.get("thong_tin") or ""}
        if p.get("thong_tin"):
            node["thong_tin"] = p["thong_tin"]
        nodes.append(node)
        edge("q", node["id"], "co_nhan_vat")
    for i, e in enumerate(sheet.get("su_kien") or []):
        node = {"id": f"sk{i + 1}", "loai": "SuKien", "nhan": e["hanh_vi"]}
        for k in ("thoi_diem", "hau_qua_so_lieu"):
            if e.get(k):
                node[k] = e[k]
        nodes.append(node)
        roles = event_edges(e["hanh_vi"], people)
        for kind, j in roles:
            if kind == "thuc_hien":
                edge(f"nv{j + 1}", node["id"], kind)
            else:
                edge(node["id"], f"nv{j + 1}", kind)
        if not roles:
            edge("q", node["id"], "co_su_kien")
    n_rel = 0
    for text in sheet.get("quan_he") or []:
        roles = [j for _, j in find_roles(text, people)]
        if len(roles) == 2:
            edge(f"nv{roles[0] + 1}", f"nv{roles[1] + 1}", "quan_he", nhan=text)
        else:
            n_rel += 1
            nodes.append({"id": f"qh{n_rel}", "loai": "QuanHe", "nhan": text})
            edge("q", f"qh{n_rel}", "co_quan_he")
            for j in roles:
                edge(f"qh{n_rel}", f"nv{j + 1}", "lien_quan")
    for key, kind, link in _SHEET_NODES:
        for i, text in enumerate(sheet.get(key) or []):
            node_id = f"{kind.lower()}{i + 1}"
            nodes.append({"id": node_id, "loai": kind, "nhan": text})
            edge("q", node_id, link)
    seen = set()
    for law in laws:
        if law["id"] in seen:
            continue
        seen.add(law["id"])
        nodes.append({"id": law["id"], "loai": "DieuLuat", "nhan": law["nhan"]})
        edge("q", law["id"], "ap_dung" if law.get("ap_dung") else "xet")
        if law.get("trich_dan"):
            edge("q", law["id"], "trich_dan")
    return {"nut": nodes, "canh": edges}


def law_rows(shown: Dict[str, str], judge: Dict[str, Dict], citations: Iterable) -> List[Dict]:
    """The `laws` argument of build_query_graph. shown: label -> id in the
    knowledge graph, of the articles the answer prompt had; judge: label ->
    judge_law result; citations: tra_loi.dieu_luat, matched to the labels the
    same way as check_citations does."""
    cited = {label_key(citation_label(c)) for c in citations or () if isinstance(c, dict)}
    return [{"id": node, "nhan": label, "ap_dung": bool((judge.get(label) or {}).get("ap_dung")),
             "trich_dan": label_key(label) in cited} for label, node in shown.items()]


def problems(graph: Dict) -> List[str]:
    """Structural faults: unknown type, repeated id, edge to a missing node, node not reachable from the question."""
    ids = [n["id"] for n in graph["nut"]]
    out = [f"id lặp: {i}" for i in sorted({i for i in ids if ids.count(i) > 1})]
    out += [f"loại nút lạ: {n['loai']}" for n in graph["nut"] if n["loai"] not in NODE_TYPES]
    near: Dict[str, set] = {i: set() for i in ids}
    for e in graph["canh"]:
        if e["loai"] not in EDGE_TYPES:
            out.append(f"loại cạnh lạ: {e['loai']}")
        if e["tu"] not in near or e["den"] not in near:
            out.append(f"cạnh trỏ tới nút không có: {e['tu']} -> {e['den']}")
            continue
        near[e["tu"]].add(e["den"])
        near[e["den"]].add(e["tu"])
    todo, done = ["q"], set()
    while todo:
        x = todo.pop()
        if x not in done:
            done.add(x)
            todo += near.get(x, ())
    return out + [f"nút rời: {i}" for i in ids if i not in done]


def to_mermaid(graph: Dict, max_chars: int = 60) -> str:
    """The graph as Mermaid text, for a figure in the report."""
    def clean(s: str) -> str:
        s = " ".join(str(s).split()).replace('"', "'")
        return s if len(s) <= max_chars else s[: max_chars - 1].rstrip() + "…"

    alias = {n["id"]: f"n{i}" for i, n in enumerate(graph["nut"])}
    lines = ["graph LR"]
    lines += [f'  {alias[n["id"]]}["{NODE_TYPES[n["loai"]]}: {clean(n["nhan"])}"]' for n in graph["nut"]]
    lines += [f'  {alias[e["tu"]]} -->|{EDGE_TYPES[e["loai"]]}| {alias[e["den"]]}' for e in graph["canh"]]
    return "\n".join(lines)
