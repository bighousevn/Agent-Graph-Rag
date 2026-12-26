"""Materialize Law->Law edges (REFERS_TO, LEGAL_DEP) and HippoRAG-style
Personalized PageRank expansion over the HierarGraph statute subgraph.

No LLM calls are required:
- ``REFERS_TO`` edges are parsed deterministically from statute cross-references
  in each Law node's ``description`` and ``related_laws`` metadata.
- ``LEGAL_DEP`` edges encode curated, explainable Vietnamese criminal-law
  dependencies (e.g., BLTTHS Điều 155 victim-request crimes, suspended-sentence
  Điều 65 <-> Điều 54/51, expungement Điều 70-73 <-> BLTTHS Điều 369, and
  commonly confused crime pairs for counter-hypothesis verification).
"""
from __future__ import annotations

import re
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import networkx as nx
import numpy as np

from .graph_db import HierarGraph

REFERS_TO = "REFERS_TO"
LEGAL_DEP = "LEGAL_DEP"

# Map Vietnamese statute names in cross-reference clauses to graph bo_luat codes.
_CODE_PATTERNS: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(r"bộ\s+luật\s+tố\s+tụng\s+hình\s+sự|\bbltths\b", re.I), "BLTTHS"),
    (re.compile(r"bộ\s+luật\s+hình\s+sự|\bblhs\b", re.I), "BLHS"),
    (re.compile(r"bộ\s+luật\s+dân\s+sự|\bblds\b", re.I), "BLDS"),
    (re.compile(r"luật\s+thi\s+hành\s+tạm\s+giữ[,\s]+tạm\s+giam|\btgtg\b", re.I), "TGTG"),
    (re.compile(r"luật\s+thi\s+hành\s+án\s+hình\s+sự|\bthahs\b", re.I), "THAHS"),
    (re.compile(r"luật\s+xử\s+lý\s+vi\s+phạm\s+hành\s+chính|\bxlvphc\b", re.I), "XLVPHC"),
    (re.compile(r"nghị\s+định\s+(?:số\s+)?282(?:/2025/nđ-cp)?", re.I), "ND282"),
    (re.compile(r"nghị\s+định\s+(?:số\s+)?250(?:/2025/nđ-cp)?", re.I), "ND250"),
    (re.compile(r"thông\s+tư\s+liên\s+tịch\s+(?:số\s+)?01(?:/2017/ttlt[^\s,;\.]*)?|\bttlt01\b", re.I), "TTLT01"),
)

# Phrases that explicitly refer to another unrelated code (Civil Procedure, Labor Code, etc.)
# so we do not falsely resolve them into own_code.
_OTHER_CODE_RE = re.compile(
    r"bộ\s+luật\s+tố\s+tụng\s+dân\s+sự|bộ\s+luật\s+lao\s+động|"
    r"luật\s+hôn\s+nhân|luật\s+đất\s+đai|luật\s+doanh\s+nghiệp|luật\s+giao\s+thông|"
    r"luật\s+tố\s+cáo|luật\s+khiếu\s+nại|luật\s+trợ\s+giúp|luật\s+công\s+an|"
    r"luật\s+tổ\s+chức|luật\s+quân\s+nhân|hiến\s+pháp",
    re.I,
)

# Match "Điều 70", "các điều 134, 135, 136 và 138"; inspect trailing context via
# lookahead (never consuming subsequent "Điều Y" spans).
_ART_NUM_RE = re.compile(r"\b(\d{1,3}[a-z]?)\b", re.I)
_REF_SPAN_RE = re.compile(
    r"(?:các\s+điều|điều)\s+"
    r"(\d{1,3}[a-z]?(?:\s*(?:,|và|hoặc|đến)\s*\d{1,3}[a-z]?)*)"
    r"(?=(?:\s+(?:của\s+)?([^\.;\n]{0,65}))?)",
    re.I,
)
_OWN_CODE_RE = re.compile(r"^\s*(?:của\s+)?(?:bộ\s+luật\s+này|luật\s+này|nghị\s+định\s+này)", re.I)
_NEXT_DIEU_RE = re.compile(r"\b(?:các\s+)?điều\s+\d", re.I)


# Curated, explainable Vietnamese criminal-law dependency edges:
# (kind, list of (bo_luat, article_str) pairs or cliques/stars)
_STAR_DEPS: Tuple[Tuple[str, Tuple[str, str], Sequence[Tuple[str, str]]], ...] = (
    # BLTTHS Điều 155 khoản 1: exhaustive list of crimes initiated on victim request
    (
        "victim_request",
        ("BLTTHS", "155"),
        # Current wording lists 9 articles; Điều 226 was only in the 2015 wording.
        [("BLHS", str(a)) for a in (134, 135, 136, 138, 139, 141, 143, 155, 156)],
    ),
    # Suspended sentence (Đ65) <-> below-bracket penalty (Đ54), mitigation (Đ51), early reduction (Đ63)
    (
        "penalty_modification",
        ("BLHS", "65"),
        [("BLHS", "54"), ("BLHS", "51"), ("BLHS", "63"), ("THAHS", "68"), ("THAHS", "92")],
    ),
    # Expungement cluster: BLHS 69-73 <-> BLTTHS 369
    (
        "expungement",
        ("BLHS", "70"),
        [("BLHS", "69"), ("BLHS", "71"), ("BLHS", "72"), ("BLHS", "73"), ("BLTTHS", "369")],
    ),
    (
        "expungement",
        ("BLTTHS", "369"),
        [("BLHS", "70"), ("BLHS", "71"), ("BLHS", "72"), ("BLHS", "73")],
    ),
    # Crime report handling & deadlines (BLTTHS 145-148 <-> TTLT 01/2017)
    (
        "report_handling",
        ("BLTTHS", "147"),
        [
            ("BLTTHS", "145"), ("BLTTHS", "146"), ("BLTTHS", "148"), ("BLTTHS", "157"), ("BLTTHS", "158"),
            ("TTLT01", "5"), ("TTLT01", "7"), ("TTLT01", "8"), ("TTLT01", "9"), ("TTLT01", "11"), ("TTLT01", "14"), ("TTLT01", "16"),
        ],
    ),
    # Appeal deadlines & late appeal
    (
        "appeal_procedure",
        ("BLTTHS", "333"),
        [("BLTTHS", "331"), ("BLTTHS", "332"), ("BLTTHS", "335"), ("BLTTHS", "346"), ("BLTTHS", "357")],
    ),
    # Temporary detention notification & family visit / deposit rights
    (
        "detention_rights",
        ("BLTTHS", "119"),
        [("TGTG", "22"), ("TGTG", "24"), ("TGTG", "27"), ("BLTTHS", "120")],
    ),
    # Asset return, confiscation, and non-contractual civil compensation (BLHS 48 <-> BLDS Chương XX)
    (
        "asset_compensation",
        ("BLHS", "48"),
        [
            ("BLHS", "47"), ("BLTTHS", "106"), ("BLTTHS", "30"),
            ("BLDS", "584"), ("BLDS", "585"), ("BLDS", "589"), ("BLDS", "590"), ("BLDS", "591"), ("BLDS", "592"),
        ],
    ),
    # Asset valuation in criminal proceedings (BLTTHS 215 <-> NĐ 250/2025/NĐ-CP)
    (
        "asset_valuation",
        ("BLTTHS", "215"),
        [
            ("BLTTHS", "216"), ("BLTTHS", "217"), ("BLTTHS", "218"),
            ("ND250", "4"), ("ND250", "7"), ("ND250", "18"), ("ND250", "20"), ("ND250", "23"), ("ND250", "26"),
        ],
    ),
    # Core criminal-liability doctrine cluster: accomplice & excess (Đ17) <-> mens rea (Đ10-11) & stages (Đ14-15)
    (
        "criminal_doctrine",
        ("BLHS", "17"),
        [("BLHS", "10"), ("BLHS", "11"), ("BLHS", "14"), ("BLHS", "15")],
    ),
)

_PAIR_DEPS: Tuple[Tuple[str, Tuple[str, str], Tuple[str, str]], ...] = (
    # Investigation suspension & forensic expertise deadline
    ("expertise_deadline", ("BLTTHS", "229"), ("BLTTHS", "208")),
    ("expertise_deadline", ("BLTTHS", "205"), ("BLTTHS", "208")),
    # Below-bracket sentencing <-> mitigating factors
    ("penalty_modification", ("BLHS", "54"), ("BLHS", "51")),
    # Commonly confused crime pairs (for Counter-Hypothesis reasoning & retrieval)
    ("confusable_pair", ("BLHS", "168"), ("BLHS", "171")),  # Cướp vs Cướp giật
    ("confusable_pair", ("BLHS", "168"), ("BLHS", "170")),  # Cướp vs Cưỡng đoạt tài sản
    ("confusable_pair", ("BLHS", "169"), ("BLHS", "170")),  # Bắt cóc nhằm chiếm đoạt vs Cưỡng đoạt tài sản
    ("confusable_pair", ("BLHS", "133"), ("BLHS", "170")),  # Đe dọa giết người vs Cưỡng đoạt tài sản bằng đe dọa
    ("confusable_pair", ("BLHS", "123"), ("BLHS", "132")),  # Giết người vs Không cứu giúp người nguy hiểm tính mạng
    ("confusable_pair", ("BLHS", "174"), ("BLHS", "175")),  # Lừa đảo vs Lạm dụng tín nhiệm
    ("confusable_pair", ("BLHS", "134"), ("BLHS", "138")),  # Cố ý vs Vô ý gây thương tích
    ("confusable_pair", ("BLHS", "134"), ("BLHS", "123")),  # Gây thương tích vs Giết người
    ("confusable_pair", ("BLHS", "141"), ("BLHS", "142")),  # Hiếp dâm vs Hiếp dâm người <16t
    ("confusable_pair", ("BLHS", "141"), ("BLHS", "145")),  # Hiếp dâm vs Giao cấu người 13-<16t
    ("confusable_pair", ("BLHS", "142"), ("BLHS", "145")),  # Hiếp dâm <16t vs Giao cấu 13-<16t
    ("confusable_pair", ("BLHS", "321"), ("BLHS", "322")),  # Đánh bạc vs Tổ chức đánh bạc
    ("confusable_pair", ("BLHS", "341"), ("BLHS", "342")),  # Làm giả tài liệu vs Chiếm đoạt/mua bán tài liệu thật
    ("confusable_pair", ("BLHS", "173"), ("BLHS", "323")),  # Trộm cắp vs Tiêu thụ tài sản phạm tội
    ("confusable_pair", ("BLHS", "155"), ("BLHS", "156")),  # Làm nhục vs Vu khống
    ("confusable_pair", ("BLHS", "22"), ("BLHS", "24")),    # Phòng vệ chính đáng vs Tình thế cấp thiết
)

# Pairs that must be surfaced for counter-hypothesis checking in syllogism/verifier.
CONFUSABLE_PAIRS: Dict[Tuple[str, str], List[Tuple[str, str]]] = {}
for _kind, _a, _b in _PAIR_DEPS:
    if _kind == "confusable_pair":
        CONFUSABLE_PAIRS.setdefault(_a, []).append(_b)
        CONFUSABLE_PAIRS.setdefault(_b, []).append(_a)


def law_node_index(g: HierarGraph) -> Dict[Tuple[str, str], str]:
    """Build (bo_luat, article_key) -> node_id lookup across all Law nodes."""
    idx: Dict[Tuple[str, str], str] = {}
    for n in g.nodes_of("Law"):
        d = g.node(n)
        code = str(d.get("bo_luat", "BLHS")).upper()
        art = f"{d.get('entry', '')}{d.get('suffix', '') or ''}".strip().lower()
        if art:
            idx[(code, art)] = n
    return idx


def _resolve_target_code(tail: str, own_code: str) -> Optional[str]:
    """Identify which statute code a reference clause points to, or None if it
    explicitly names an external code not in our graph."""
    if not tail:
        return own_code
    cut = _NEXT_DIEU_RE.search(tail)
    head = tail[: cut.start()] if cut else tail[:60]
    if _OWN_CODE_RE.search(head):
        return own_code
    for pat, code in _CODE_PATTERNS:
        if pat.search(head):
            return code
    if _OTHER_CODE_RE.search(head):
        return None
    return own_code


def extract_statute_references(
    description: str, own_code: str, own_article: str, related_laws: Optional[Sequence] = None
) -> List[Tuple[str, str]]:
    """Extract (bo_luat, article_key) references from a Law node's text and
    its existing ``related_laws`` metadata (excluding self-references)."""
    own_code = own_code.upper()
    own_art = own_article.strip().lower()
    seen: Set[Tuple[str, str]] = set()
    out: List[Tuple[str, str]] = []

    def _add(code: str, art: str) -> None:
        key = (code.upper(), art.strip().lower())
        if key == (own_code, own_art) or key in seen or not key[1]:
            return
        seen.add(key)
        out.append(key)

    # 1. Existing dan_chieu_dieu_luat metadata (same-code references built in Phase 1)
    for item in related_laws or ():
        if isinstance(item, dict) and item.get("loai") == "dan_chieu_dieu_luat":
            m = re.search(r"điều\s+(\d{1,3}[a-z]?)", str(item.get("id", "")), re.I)
            if m:
                _add(own_code, m.group(1))

    # 2. Deterministic regex scan on full article text (skipping title line "Điều X. ...")
    body = description.split("\n", 1)[1] if "\n" in description else description
    for m in _REF_SPAN_RE.finditer(body):
        nums_span = m.group(1) or ""
        tail = m.group(2) or ""
        target_code = _resolve_target_code(tail, own_code)
        if target_code is None:
            continue
        # Handle range "từ Điều 10 đến Điều 15" conservatively: only explicit numbers
        for art in _ART_NUM_RE.findall(nums_span):
            _add(target_code, art)

    return out


def _has_edge(g: HierarGraph, src: str, dst: str, relation: str) -> bool:
    edge_dict = g.graph.get_edge_data(src, dst) or {}
    return any(d.get("relation") == relation for d in edge_dict.values())


def enrich_legal_links(g: HierarGraph) -> Dict[str, int]:
    """Idempotently add ``REFERS_TO`` and ``LEGAL_DEP`` edges between Law nodes.

    Never modifies nodes, embeddings, or existing Case/Crime/Cluster edges.
    Returns counts of newly added edges by relation type.
    """
    idx = law_node_index(g)
    added = {REFERS_TO: 0, LEGAL_DEP: 0}

    # 1. REFERS_TO from every Law node
    for n in g.nodes_of("Law"):
        d = g.node(n)
        own_code = str(d.get("bo_luat", "BLHS")).upper()
        own_art = f"{d.get('entry', '')}{d.get('suffix', '') or ''}".strip().lower()
        refs = extract_statute_references(
            str(d.get("description", "")), own_code, own_art, d.get("related_laws")
        )
        for target_key in refs:
            target = idx.get(target_key)
            if target and target != n and not _has_edge(g, n, target, REFERS_TO):
                g.add_edge(n, target, REFERS_TO)
                added[REFERS_TO] += 1

    # 2. Curated bidirectional LEGAL_DEP edges
    def _add_bidir(a_key: Tuple[str, str], b_key: Tuple[str, str], kind: str) -> None:
        na = idx.get((a_key[0].upper(), a_key[1].lower()))
        nb = idx.get((b_key[0].upper(), b_key[1].lower()))
        if not na or not nb or na == nb:
            return
        for u, v in ((na, nb), (nb, na)):
            if not _has_edge(g, u, v, LEGAL_DEP):
                g.add_edge(u, v, LEGAL_DEP, kind=kind)
                added[LEGAL_DEP] += 1

    for kind, hub, targets in _STAR_DEPS:
        for tgt in targets:
            _add_bidir(hub, tgt, kind)
    for kind, a, b in _PAIR_DEPS:
        _add_bidir(a, b, kind)

    return added


def _law_subgraph(g: HierarGraph, relations: Tuple[str, ...]) -> nx.Graph:
    """Undirected weighted Law-to-Law projection for PPR traversal.

    ``LEGAL_DEP`` carries higher edge weight (2.0) than raw statutory
    ``REFERS_TO`` (1.0) because curated dependencies encode direct procedural /
    sentencing / confusable-crime links.
    """
    sub = nx.Graph()
    if hasattr(g, "edges_of"):
        edge_iter = g.edges_of(relations)
    elif hasattr(g, "graph"):
        rel_set = set(relations)
        edge_iter = [
            (u, v, data.get("relation"))
            for u, v, data in g.graph.edges(data=True)
            if data.get("relation") in rel_set
        ]
    else:
        edge_iter = [
            (u, v, rel)
            for u in g.nodes_of("Law")
            for rel in relations
            for v in g.neighbors(u, rel)
        ]
    for u, v, rel in edge_iter:
        w = 2.0 if rel == LEGAL_DEP else 1.0
        if sub.has_edge(u, v):
            sub[u][v]["weight"] = max(sub[u][v]["weight"], w)
        else:
            sub.add_edge(u, v, weight=w)
    return sub


def ppr_expand(
    g: HierarGraph,
    seed_laws: Sequence[str],
    *,
    top_k: int = 4,
    alpha: float = 0.55,
    relations: Tuple[str, ...] = (REFERS_TO, LEGAL_DEP),
    query_vec: Optional[np.ndarray] = None,
    min_score: float = 0.01,
) -> List[Tuple[str, float]]:
    """HippoRAG-inspired Personalized PageRank expansion from seed Law nodes.

    Returns up to ``top_k`` *new* Law nodes (not already in ``seed_laws``),
    optionally re-weighted by cosine similarity to ``query_vec`` so structurally
    connected AND semantically relevant statutes rank highest.
    """
    if not seed_laws or top_k <= 0:
        return []
    sub = _law_subgraph(g, relations)
    valid_seeds = [s for s in seed_laws if s in sub]
    if not valid_seeds:
        return []

    pers = {s: 1.0 / len(valid_seeds) for s in valid_seeds}
    try:
        pr = nx.pagerank(sub, alpha=alpha, personalization=pers, weight="weight", max_iter=50)
    except nx.PowerIterationFailedConvergence:
        pr = nx.pagerank(sub, alpha=alpha, personalization=pers, weight="weight", tol=1e-4, max_iter=200)

    seed_set = set(seed_laws)
    q_norm = None
    if query_vec is not None:
        q_arr = np.asarray(query_vec, dtype=np.float32)
        qn = float(np.linalg.norm(q_arr))
        if qn > 0:
            q_norm = q_arr / qn

    scored: List[Tuple[str, float]] = []
    for node, p_score in pr.items():
        if node in seed_set or p_score < min_score:
            continue
        score = float(p_score)
        if q_norm is not None:
            emb = g.embedding(node)
            if emb is not None:
                sim = max(0.0, float(np.dot(emb, q_norm)))
                # Blend structural proximity with query relevance
                score = p_score * (0.4 + 0.6 * sim)
        scored.append((node, score))

    scored.sort(key=lambda x: (-round(x[1], 6), x[0]))
    return scored[:top_k]


def expand_law_deps(
    g: HierarGraph,
    law_ids: Sequence[str],
    *,
    relations: Tuple[str, ...] = (LEGAL_DEP, REFERS_TO),
    max_out: int = 6,
    query_vec: Optional[np.ndarray] = None,
) -> List[str]:
    """Graph tool for Module 2 (Planner/Explorer): retrieve dependent Law nodes
    directly connected via ``LEGAL_DEP`` / ``REFERS_TO`` or via PPR."""
    if not law_ids or max_out <= 0:
        return []
    seed_set = set(law_ids)
    # 1. Prioritize direct LEGAL_DEP neighbors first, then PPR
    direct: List[str] = []
    for src in law_ids:
        try:
            g.node(src)
        except KeyError:
            continue
        for rel in relations:
            for nb in g.neighbors(src, rel):
                if nb not in seed_set and nb not in direct:
                    direct.append(nb)
            for nb in g.predecessors(src, rel):
                if nb not in seed_set and nb not in direct:
                    direct.append(nb)

    if query_vec is not None and direct:
        q_arr = np.asarray(query_vec, dtype=np.float32)
        qn = float(np.linalg.norm(q_arr))
        if qn > 0:
            q_norm = q_arr / qn
            direct.sort(
                key=lambda n: (
                    -round(float(np.dot(g.embedding(n), q_norm)) if g.embedding(n) is not None else 0.0, 5),
                    n,
                )
            )

    ppr_hits = [n for n, _ in ppr_expand(g, law_ids, top_k=max_out, relations=relations, query_vec=query_vec)]
    merged: List[str] = []
    for n in ppr_hits + direct:
        if n not in seed_set and n not in merged:
            merged.append(n)
        if len(merged) >= max_out:
            break
    return merged


def lookup_article(g: HierarGraph, bo_luat: str, article: str) -> Optional[str]:
    """Direct exact lookup tool: (bo_luat, article_number) -> Law node_id."""
    return law_node_index(g).get((bo_luat.strip().upper(), str(article).strip().lower()))


def search_in_code(
    g: HierarGraph,
    bo_luat: str,
    query_vec: np.ndarray,
    *,
    top_k: int = 3,
    only_general: bool = False,
) -> List[str]:
    """Vector search restricted to a single statute code (e.g. 'TGTG', 'THAHS', 'BLTTHS', 'BLHS')."""
    code = bo_luat.strip().upper()
    among = []
    for n in g.nodes_of("Law"):
        d = g.node(n)
        if str(d.get("bo_luat", "BLHS")).upper() != code:
            continue
        if only_general and code == "BLHS" and int(d.get("entry", 999)) > 107:
            continue
        among.append(n)
    if not among:
        return []
    return [n for n, _ in g.search(query_vec, "Law", top_k=top_k, among=among)]
