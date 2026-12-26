"""Ontology of the Vietnamese legal knowledge graph (T-Box) and its export to
Turtle (T-Box + A-Box).

The structural/temporal part follows the LRMoo-style model used by SAT-Graph
RAG (de Martim, arXiv:2505.00039): a Norm and its Components (Part, Chapter,
Article, Clause, Point) are abstract works; a TemporalVersion is one dated
expression of a component; an Action (amendment, replacement, repeal) ends one
version and starts the next. The domain part adds the criminal-law notions the
engine reasons with: Crime, PenaltyFrame, CrimeCategory and InferenceRule.

Namespace: http://example.org/vn-lkg# (a placeholder; no external IRI is
claimed). OWL/RDFS terms are used only for classes, properties, domains,
ranges, labels and comments.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

NS = "http://example.org/vn-lkg#"

# name: (label vi, parent class or None, comment)
CLASSES: Dict[str, Tuple[str, Optional[str], str]] = {
    "Norm": ("Văn bản quy phạm pháp luật", None, "Một văn bản (Bộ luật, Luật, Nghị định, Nghị quyết) như một tác phẩm trừu tượng (LRMoo F1 Work)."),
    "Component": ("Thành phần văn bản", None, "Một đơn vị cấu trúc của văn bản, không gắn với một phiên bản cụ thể."),
    "Part": ("Phần", "Component", ""),
    "Chapter": ("Chương", "Component", ""),
    "Article": ("Điều", "Component", ""),
    "Clause": ("Khoản", "Component", ""),
    "Point": ("Điểm", "Component", ""),
    "TemporalVersion": ("Phiên bản theo thời gian", None, "Nội dung của một thành phần trong một khoảng hiệu lực [validFrom, validTo) (LRMoo F2 Expression)."),
    "Action": ("Sự kiện lập pháp", None, "Sửa đổi, bổ sung, thay thế hoặc bãi bỏ một thành phần; kết thúc một phiên bản và mở phiên bản kế tiếp."),
    "Crime": ("Tội danh", None, "Một tội phạm được quy định tại một Điều thuộc Phần thứ hai BLHS."),
    "PenaltyFrame": ("Khung hình phạt", None, "Hình phạt chính do một Khoản quy định."),
    "CrimeCategory": ("Loại tội phạm", None, "Một trong 4 loại theo Điều 9 BLHS."),
    "Guidance": ("Văn bản hướng dẫn", None, "Một mục của Nghị quyết HĐTP, công văn TANDTC giải thích một Điều."),
    "Case": ("Bản án", None, ""),
    "CaseCluster": ("Cụm bản án", None, ""),
    "InferenceRule": ("Quy tắc suy luận", None, "Quy tắc NẾU … THÌ … của bộ máy suy luận ký hiệu, có căn cứ là một Điều luật."),
}

# name: (label vi, domain, range, comment)
OBJECT_PROPERTIES: Dict[str, Tuple[str, str, str, str]] = {
    "partOf": ("thuộc", "Component", "Component", "Thành phần con thuộc thành phần cha; Phần thuộc Norm."),
    "inNorm": ("thuộc văn bản", "Component", "Norm", ""),
    "hasVersion": ("có phiên bản", "Component", "TemporalVersion", ""),
    "affects": ("tác động tới", "Action", "Component", ""),
    "terminates": ("kết thúc", "Action", "TemporalVersion", ""),
    "creates": ("tạo ra", "Action", "TemporalVersion", ""),
    "refersTo": ("dẫn chiếu", "Article", "Article", "Điều này nhắc tới Điều kia trong lời văn (cạnh REFERS_TO)."),
    "legalDependency": ("phụ thuộc pháp lý", "Article", "Article", "Cạnh LEGAL_DEP viết tay; chỉ dùng khi bật dev_rules."),
    "definesCrime": ("quy định tội", "Article", "Crime", ""),
    "interprets": ("hướng dẫn", "Guidance", "Article", ""),
    "hasPenaltyFrame": ("có khung hình phạt", "Clause", "PenaltyFrame", ""),
    "hasCategory": ("thuộc loại", "PenaltyFrame", "CrimeCategory", "Suy ra bằng quy tắc Điều 9 từ mức cao nhất của khung."),
    "citesCase": ("liên quan điều", "Case", "Article", ""),
    "inCluster": ("thuộc cụm", "Case", "CaseCluster", ""),
    "basedOn": ("căn cứ", "InferenceRule", "Article", ""),
}

# name: (label vi, domain, xsd type)
DATA_PROPERTIES: Dict[str, Tuple[str, str, str]] = {
    "number": ("số", "Component", "string"),
    "title": ("tên", "Component", "string"),
    "text": ("nội dung", "TemporalVersion", "string"),
    "validFrom": ("hiệu lực từ", "TemporalVersion", "date"),
    "validTo": ("hết hiệu lực từ", "TemporalVersion", "date"),
    "actionType": ("loại sự kiện", "Action", "string"),
    "effectiveDate": ("ngày có hiệu lực", "Action", "date"),
    "sourceNorm": ("văn bản sửa đổi", "Action", "string"),
    "frameKind": ("đối tượng của khung", "PenaltyFrame", "string"),
    "minPrisonMonths": ("tù tối thiểu (tháng)", "PenaltyFrame", "integer"),
    "maxPrisonMonths": ("tù tối đa (tháng)", "PenaltyFrame", "integer"),
    "lifeImprisonment": ("có tù chung thân", "PenaltyFrame", "boolean"),
    "deathPenalty": ("có tử hình", "PenaltyFrame", "boolean"),
    "fine": ("có phạt tiền", "PenaltyFrame", "boolean"),
    "nonCustodialMaxMonths": ("cải tạo không giam giữ tối đa (tháng)", "PenaltyFrame", "integer"),
    "ruleIf": ("điều kiện", "InferenceRule", "string"),
    "ruleThen": ("kết luận", "InferenceRule", "string"),
    "ruleParameters": ("tham số đọc từ văn bản luật", "InferenceRule", "string"),
}

# The engine's rules (reasoning/engine.py), stated in the ontology.
RULES: List[Dict] = [
    {"id": "R_D9", "article": "9", "if": "khung hình phạt có mức cao nhất M", "then": "loại tội phạm theo ngưỡng của Điều 9 khoản 1", "param": "thresholds"},
    {"id": "R_KHUNG", "article": None, "if": "có ít nhất một điểm (tình tiết) đúng trong khoản k của điều luật về tội phạm", "then": "áp dụng khoản nặng nhất có tình tiết đúng; không có thì khoản cơ bản (Chain of Logic)", "param": ""},
    {"id": "R_D27", "article": "27", "if": "loại tội phạm L và ngày thực hiện hành vi T", "then": "hết thời hiệu khi T + thời hiệu(L) ≤ thời điểm hiện tại, trừ trường hợp tính lại ở khoản 3", "param": "limitation_years"},
    {"id": "R_D28", "article": "28", "if": "tội thuộc chương hoặc khoản liệt kê tại Điều 28", "then": "không áp dụng thời hiệu", "param": "no_limit_chapters,no_limit_khoan"},
    {"id": "R_D12", "article": "12", "if": "tuổi lúc thực hiện hành vi A", "then": "A < 14: không chịu TNHS; 14 ≤ A < 16: chỉ tội rất/đặc biệt nghiêm trọng tại các điều liệt kê; A ≥ 16: mọi tội", "param": "age_14_16_articles,age_14_16_categories"},
    {"id": "R_D14", "article": "14", "if": "chuẩn bị phạm tội", "then": "chỉ chịu TNHS với các điều liệt kê tại khoản 2 (khoản 3 với người 14-16 tuổi)", "param": "prep_articles,prep_14_16_articles"},
    {"id": "R_D57", "article": "57", "if": "phạm tội chưa đạt", "then": "tù không quá 20 năm nếu khung có chung thân/tử hình; không quá 3/4 mức tù tối đa nếu tù có thời hạn", "param": "attempt_life_cap_months,attempt_fraction"},
    {"id": "R_D55", "article": "55", "if": "có từ 2 hình phạt đã tuyên", "then": "cộng hình phạt trong giới hạn 3 năm (cải tạo) hoặc 30 năm (tù); có chung thân/tử hình thì lấy hình phạt đó", "param": "combined_cap_months"},
    {"id": "R_D76", "article": "76", "if": "chủ thể là pháp nhân thương mại", "then": "chỉ chịu TNHS về các điều liệt kê tại Điều 76", "param": "entity_articles"},
    {"id": "R_D7", "article": "7", "if": "điều luật có Action với ngày hiệu lực sau ngày thực hiện hành vi", "then": "áp dụng phiên bản có hiệu lực lúc thực hiện; phần mới có lợi thì áp dụng hồi tố", "param": ""},
]


def _lit(v) -> str:
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, int):
        return str(v)
    s = str(v).replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n").replace("\r", "")
    return f'"{s}"'


def _iri(local: str) -> str:
    safe = "".join(c if c.isalnum() or c in "_-" else "_" for c in local)
    return f"lkg:{safe}"


def tbox_turtle() -> str:
    lines = [f"@prefix lkg: <{NS}> .", "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
             "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
             "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .", "",
             "lkg: a owl:Ontology ; rdfs:label \"Ontology đồ thị tri thức pháp luật hình sự Việt Nam\"@vi .", ""]
    for name, (label, parent, comment) in CLASSES.items():
        lines.append(f"lkg:{name} a owl:Class ; rdfs:label {_lit(label)}@vi"
                     + (f" ; rdfs:subClassOf lkg:{parent}" if parent else "")
                     + (f" ; rdfs:comment {_lit(comment)}@vi" if comment else "") + " .")
    lines.append("")
    for name, (label, dom, rng, comment) in OBJECT_PROPERTIES.items():
        lines.append(f"lkg:{name} a owl:ObjectProperty ; rdfs:label {_lit(label)}@vi ; rdfs:domain lkg:{dom} ; "
                     f"rdfs:range lkg:{rng}" + (f" ; rdfs:comment {_lit(comment)}@vi" if comment else "") + " .")
    lines.append("")
    for name, (label, dom, xsd) in DATA_PROPERTIES.items():
        lines.append(f"lkg:{name} a owl:DatatypeProperty ; rdfs:label {_lit(label)}@vi ; rdfs:domain lkg:{dom} ; "
                     f"rdfs:range xsd:{xsd} .")
    lines.append("")
    for i, cat in enumerate(("ít nghiêm trọng", "nghiêm trọng", "rất nghiêm trọng", "đặc biệt nghiêm trọng")):
        lines.append(f"lkg:category_{i + 1} a lkg:CrimeCategory ; rdfs:label {_lit('Tội phạm ' + cat)}@vi .")
    return "\n".join(lines) + "\n"


def _typed(v, xsd: str) -> str:
    if xsd == "date":
        return f'"{v}"^^xsd:date'
    if xsd == "integer":
        return f'"{int(v)}"^^xsd:integer'
    if xsd == "boolean":
        return f'"{_lit(bool(v))}"^^xsd:boolean'
    return _lit(v)


def abox_turtle(g, code_start: Dict[str, str], gp=None) -> str:
    """Instances from the graph: norms, parts/chapters/articles, clauses and
    penalty frames of BLHS articles, temporal versions and actions, crimes,
    guidance and the article-level edges. Cases are left out (they are not
    used for question answering)."""
    from ..ontology.penalty import article_frames
    from ..reasoning.engine import CATEGORIES, article_structure, category_of, load_general_part, _maybe_json
    from ..ontology.amendments import versions_from_actions

    gp = gp or load_general_part(g)
    out = [f"@prefix lkg: <{NS}> .", "@prefix rdfs: <http://www.w3.org/2000/01/rdf-schema#> .",
           "@prefix xsd: <http://www.w3.org/2001/XMLSchema#> .", ""]
    norms, parts, chapters = set(), set(), set()
    for n in g.nodes_of("Law"):
        d = g.node(n)
        code = d.get("bo_luat", "BLHS")
        norm = _iri(f"norm_{code}")
        if code not in norms:
            norms.add(code)
            out.append(f"{norm} a lkg:Norm ; rdfs:label {_lit(code)} .")
        art = _iri(n.replace("law:", "art_"))
        parent = norm
        if d.get("phan"):
            p = _iri(f"part_{code}_{d['phan']}")
            if p not in parts:
                parts.add(p)
                out.append(f"{p} a lkg:Part ; lkg:title {_lit(d['phan'])} ; lkg:inNorm {norm} .")
            parent = p
        if d.get("chuong"):
            c = _iri(f"chap_{code}_{d['chuong']}")
            if c not in chapters:
                chapters.add(c)
                out.append(f"{c} a lkg:Chapter ; lkg:number {_lit(d['chuong'])} ; lkg:title {_lit(d.get('chuong_title', ''))} ; "
                           f"lkg:partOf {parent} ; lkg:inNorm {norm} .")
            parent = c
        out.append(f"{art} a lkg:Article ; lkg:number {_lit(str(d['entry']) + (d.get('suffix') or ''))} ; "
                   f"lkg:title {_lit(d.get('title', ''))} ; lkg:partOf {parent} ; lkg:inNorm {norm} .")
        if code != "BLHS":
            continue
        entry = f"{d['entry']}{d.get('suffix') or ''}"
        st = article_structure(g, entry) or {}
        for f in article_frames(st.get("khoan") or []):
            cl = _iri(f"{n.replace('law:', 'art_')}_k{f['khoan']}")
            out.append(f"{cl} a lkg:Clause ; lkg:number {_lit(str(f['khoan']))} ; lkg:partOf {art} .")
            if f["frame"]:
                fr = f["frame"]
                pf = _iri(f"{n.replace('law:', 'art_')}_k{f['khoan']}_frame")
                props = [f"lkg:frameKind {_lit(f['kind'])}"]
                for key, prop in (("tu_min_thang", "minPrisonMonths"), ("tu_max_thang", "maxPrisonMonths"),
                                  ("cai_tao_max_thang", "nonCustodialMaxMonths")):
                    if fr.get(key) is not None:
                        props.append(f"lkg:{prop} {_typed(fr[key], 'integer')}")
                for key, prop in (("chung_than", "lifeImprisonment"), ("tu_hinh", "deathPenalty"), ("phat_tien", "fine")):
                    props.append(f"lkg:{prop} {_typed(fr.get(key), 'boolean')}")
                cat = category_of(fr, gp) if f["kind"] == "ca_nhan" else None
                if cat:
                    props.append(f"lkg:hasCategory lkg:category_{CATEGORIES.index(cat) + 1}")
                out.append(f"{cl} lkg:hasPenaltyFrame {pf} .")
                out.append(f"{pf} a lkg:PenaltyFrame ; " + " ; ".join(props) + " .")
        acts = _maybe_json(d.get("sua_doi")) or []
        start = code_start.get(code)
        if start:
            for i, v in enumerate(versions_from_actions(acts, start)):
                tv = _iri(f"{n.replace('law:', 'art_')}_v{i + 1}")
                props = [f"lkg:validFrom {_typed(v['valid_from'], 'date')}"]
                if v["valid_to"]:
                    props.append(f"lkg:validTo {_typed(v['valid_to'], 'date')}")
                out.append(f"{art} lkg:hasVersion {tv} .")
                out.append(f"{tv} a lkg:TemporalVersion ; " + " ; ".join(props) + " .")
                for j, a in enumerate(v["actions"]):
                    ac = _iri(f"{n.replace('law:', 'art_')}_act{i + 1}_{j + 1}")
                    target = _iri(f"{n.replace('law:', 'art_')}_k{a['khoan']}") if a.get("khoan") else art
                    out.append(f"{ac} a lkg:Action ; lkg:actionType {_lit(a['action'])} ; lkg:effectiveDate "
                               f"{_typed(a['effective'], 'date')} ; lkg:sourceNorm {_lit(a['source'])} ; lkg:affects {target} ; "
                               f"lkg:creates {tv}" + (f" ; lkg:terminates {_iri(n.replace('law:', 'art_') + f'_v{i}')}" if i else "") + " .")
    for n in g.nodes_of("Crime"):
        out.append(f"{_iri(n.replace(':', '_'))} a lkg:Crime ; rdfs:label {_lit(g.node(n).get('description', ''))} .")
    for n in g.nodes_of("Guidance"):
        out.append(f"{_iri(n.replace(':', '_'))} a lkg:Guidance .")
    rel = {"REFERS_TO": "refersTo", "LEGAL_DEP": "legalDependency", "RELATED_CRIME": "definesCrime", "INTERPRETS": "interprets"}
    for u, v, r in g.edges_of(rel.keys()):
        su = _iri(u.replace("law:", "art_") if u.startswith("law:") else u.replace(":", "_"))
        sv = _iri(v.replace("law:", "art_") if v.startswith("law:") else v.replace(":", "_"))
        out.append(f"{su} lkg:{rel[r]} {sv} .")
    for rule in RULES:
        ri = _iri(rule["id"])
        props = [f"lkg:ruleIf {_lit(rule['if'])}@vi", f"lkg:ruleThen {_lit(rule['then'])}@vi"]
        if rule["article"]:
            props.append(f"lkg:basedOn {_iri('art_' + rule['article'])}")
        if rule["param"]:
            vals = {p: _jsonable(getattr(gp, p, None)) for p in rule["param"].split(",")}
            props.append(f"lkg:ruleParameters {_lit(json.dumps(vals, ensure_ascii=False))}")
        out.append(f"{ri} a lkg:InferenceRule ; " + " ; ".join(props) + " .")
    return "\n".join(out) + "\n"


def _jsonable(v):
    if isinstance(v, set):
        return sorted(v, key=lambda x: (len(str(x)), str(x)))
    if isinstance(v, dict):
        return {k: _jsonable(x) for k, x in v.items()}
    return v
