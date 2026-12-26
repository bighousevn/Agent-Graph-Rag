"""Answer one legal question with the HierarGraph, following the original
pipeline (core/utils/util.py::analyze_case) as far as Q&A allows.

    1. features of the question (query prompt, no crime hint) -> embed
    2. candidate articles from four routes:
       a. direct: nearest Case nodes -> RELATES_TO_LAW          (original)
       b. cluster: nearest Clusters -> their Cases -> laws     (original; clusters by cosine, no LLM rerank)
       c. augment: LLM names <=3 crimes -> nearest Crime -> Law (original retrieve_law)
       d. law text: question vs Law node text                  (added: few cases exist for most
                                                                 crimes in the questions, and the
                                                                 general part has no Crime nodes)
       e. guidance: question vs guidance units (Công văn, Nghị quyết HĐTP items in
          related_laws) -> the articles they are attached to  (added: "Như thế nào là
                                                                 lập công chuộc tội?" is answered by a
                                                                 Nghị quyết item, not by Điều 51's text)
    3. judge every candidate: judge_law with judge_dep when the article has
       it, else one applicability call (original JUDGE_LAW_PROMPT1)
    4. answer from the accepted articles (replaces judge_crime_all, which
       predicts charge and sentence, with a short answer plus the crimes and
       articles as structured fields)

Not done: splitting by defendant (a Q&A situation has no defendant list).
"""
from __future__ import annotations

import ast
from concurrent.futures import ThreadPoolExecutor, as_completed
import datetime
import inspect
import json
import re
import unicodedata
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..cases.features import build_prompt, concat_feature_description, parse_features, sanitize_features
from ..graph.graph_db import HierarGraph
from ..graph.legal_links import lookup_article
from ..judge.judge_law import judge_law, parse_bool
from ..prompts.vi import (
    CONSULT_REVISE_NOTE,
    JUDGE_LAW_SIMPLE_PROMPT,
    QA_JUDGE_ELEMENTS_PROMPT,
    LEGAL_ISSUES_PROMPT,
    LEGAL_ISSUES_PROMPT_PRE_DEV,
    QA_REWRITE_PROMPT,
    QA_REWRITE_PROMPT_PRE_DEV,
    QA_ANSWER_FIX_NOTE,
    QA_ANSWER_NO_DOCS_PROMPT,
    QA_ANSWER_PROMPT,
    QA_ANSWER_PROMPT_PRE_DEV,
    QA_ANSWER_TOO_SHORT_NOTE,
    RERANK_CASES_PROMPT,
    RERANK_CLUSTERS_PROMPT,
    RETRIEVE_LAW_PROMPT,
)
from ..retrieval.search import cluster_cases, direct_cases
from ..reasoning.decompose import decompose_case_actors, format_actor_matrix
from ..reasoning.planner import run_adaptive_hop2
from ..reasoning.syllogism import build_irac_prompt
from ..reasoning.symbolic import build_symbolic_brief
from ..reasoning.engine import proof_tree, render_proof, run_engine
from ..reasoning.facts import crime_entries_from, extract_facts
from ..reasoning.l4l import render_l4l, run_l4l
from ..reasoning.consult import extract_elements, plan_law_search, render_elements
from ..reasoning.query_graph import build_query_graph, law_rows
from ..reasoning.verifier import deterministic_legal_issues, run_factored_cove
from .citations import answer_issues, check_citations, find_cjk, mentioned_not_cited
from .scope import SENTENCING_ARTICLES, asks_sentence, chapter_note, out_of_scope

Generate = Callable[..., str]
Embed = Callable[[str], object]

DEFAULTS = {
    # False (every reported run): nothing written from the errors on the 106
    # graded development questions is used. That is: the symbolic module,
    # verifier checks 1-7, the curated LEGAL_DEP edges and confusable pairs,
    # the CoVe topic triggers and error lists, the critic's article hints, the
    # IRAC example pairs, and the prompt rules added after 2026-11-25 (the
    # *_PRE_DEV prompts are used instead). True brings them all back, for the
    # ablation "with development rules" only. docs/AUDIT_2026-12-21_paper_readiness.md §10-11.
    "dev_rules": False,
    # General fixes (no answer of any question encoded; §13 of the audit):
    # title_search_all: extra route matching question words to the titles of
    # ALL articles (the general-title route covers only Điều 1-107 and
    # procedure); on the 187 luatvietnam questions the lawyer-cited articles
    # among candidates went 51.5% -> 61.4% (a size-matched control: 53.5%).
    "title_search_all": 5,
    # chapter_scope: drop articles of special-subject chapters (pháp nhân, thủ
    # tục rút gọn, bắt buộc chữa bệnh, quân nhân) unless the question is about
    # that subject (qa/scope.py); needs scripts/add_law_chapters.py.
    "chapter_scope": True,
    # show_chapter: name the chapter of each article in the answer prompt.
    "show_chapter": True,
    # crime_name_check: Tier-1 warning when the question names a crime by the
    # exact title of a shown article and the answer cites another crime instead.
    "crime_name_check": True,
    # Symbolic inference engine over the general part of BLHS (reasoning/engine.py):
    # the LLM extracts quoted facts, the engine applies Điều 7, 9, 12, 14, 27, 28,
    # 55, 57, 76 and resolves the khoản (Chain of Logic); its proof goes before the
    # answer prompt only when a rule applied. Off by default (ablation flag).
    "symbolic_engine": False,
    # Consultation-style reasoning after JurisMA (ACL 2026), reasoning/consult.py:
    # a structured element sheet as context for the answer, and after the first
    # draft a search for the legal bases it still needs, then one rewrite.
    "consult_elements": False,
    "draft_law_search": False,
    # Neuro-symbolic step after L4L (arXiv:2511.21033), reasoning/l4l.py: the
    # judge-accepted crime articles are formalized (article + khoản guards), a
    # prosecutor and a defence extractor read the question, Z3 decides which
    # khoản are proven, open or excluded; the proof goes before the answer
    # prompt. Off by default (ablation flag); replaces symbolic_engine when on.
    "l4l_engine": False,
    "top_k_cases": 5,
    "n_clusters": 2,
    "top_k_laws_text": 5,
    "top_k_guidance": 3,
    # 10 (up from 8): llm_doan_toi (<=6) + huong_dan (<=3) no longer crowd out
    # van_ban_luat (full-text search); junk articles are pruned by loc_mem.
    "max_candidates": 10,
    # Route "van_de_phap_ly": the LLM names general legal issues, matched to
    # titles of BLHS general-part (Điều 1-107), BLTTHS, THAHS, and TGTG; up to
    # general_slots of them are added after the max_candidates others, so
    # they are not crowded out by crime articles.
    "general_slots": 6,
    "laws_per_issue": 2,
    "max_issues": 5,
    # Crime route: each crime the LLM names goes to its nearest Crime nodes
    # (the original takes 1; 2 also catches a near crime when the name is
    # off, e.g. "làm nhục" vs "đe dọa").
    "crime_nodes_per_guess": 2,
    # Q&A uses the law/crime graph only: on Kaggle run 3 the similar-case
    # route found 49 right articles, every one also found by another route
    # (0 found only by it), at 3 extra LLM calls per question. True brings
    # the case routes (and the feature extraction they need) back.
    "dung_an": False,
    # Restate the question in legal language first and search with that
    # (people's words rarely match the statute's).
    "dien_dat_lai": True,
    # Order of the articles in the answer prompt. False: accepted by judge
    # first, then retrieval order. True: accepted first, and within each
    # group the articles more routes found first (run 5: right 6% of the
    # time when one route found it, 35% two, 54% three or more).
    "xep_theo_do_chac": False,
    # An answer shorter than this (words) is asked again once.
    "min_answer_words": 40,
    "judge_mode": "gop",
    # Element judging for a question: true / false / null (not stated)
    # with QA_JUDGE_ELEMENTS_PROMPT. False = the case prompt (true/false
    # only), as before 2026-11.
    "judge_chua_ro": True,
    # Show each article's elements found true and false in the answer
    # prompt (not just the final verdict), at most this many of each.
    "yeu_to_trong_prompt": 15,
    # 4000 cut 37 articles (11 BLHS, e.g. 232, 235, 249, 251); the longest
    # (NĐ 282 Điều 15) is 12,586 chars.
    "law_text_chars": 13000,
    "answer_max_tokens": 2048,
    # Opt-in Ollama thinking for Step 4. Left False by default because
    # Qwen3.6-35B-A3B spends >3000 tokens in unbounded thinking; instead,
    # QA_ANSWER_PROMPT uses a bounded Vietnamese "kiem_tra_so_lieu" JSON field.
    "answer_think": False,
    "answer_think_max_tokens": 8192,
    # Retry once if deterministic checks catch hallucinated articles, fake or
    # misplaced quotes, or leaked Chinese characters.
    "tu_sua_loi_trich_dan": True,
    # Reference month/year shown to the model for birth-date age calculation
    # ("" -> current month/year, e.g. "tháng 11/2026").
    "ngay_hien_tai": "",
    "guidance_chars": 4000,
    # Original two-stage case retrieval: LLM reranks the top-5 clusters (keep
    # n_clusters), then the merged direct + cluster cases (keep 3).
    "rerank": False,
    "rerank_clusters_from": 5,
    "rerank_cases_keep": 3,
    # True = the original: answer only from articles judge_law accepted.
    # False (default for Q&A) = keep accepted + soft-filtered rejected ones.
    "loc_theo_judge": False,
    # Soft filter: when accepted is non-empty, drop rejected judge_law articles
    # with 0 matched elements (stops unrelated crimes like "mua bán người" from
    # polluting the answer) and cap remaining rejected articles.
    "loc_mem": True,
    "max_rejected_in_answer": 3,
    # > 0: judge_law still accepts articles, but the rejected ones are ordered by
    # how many retrieval routes found them (an article the user named first) and
    # this many are kept, whatever the judge said; it replaces loc_mem and
    # max_rejected_in_answer. On the 74 luatvietnam questions judge_law rejected
    # 71 of the 117 right candidates. An article rejected only because the
    # question does not state its elements is shown as "chưa đủ dữ kiện".
    # Off by default (ablation flag); docs/NEURO_SYMBOLIC_2026-12-23.md §12.
    "rejected_by_routes": 0,
    # Show BLHS Điều 51 and 52 when the question asks about the punishment
    # (scope.asks_sentence): Điều 50 has the court weigh both.
    "sentencing_articles": False,
    # One note per provided article before the answer (Chain-of-Note, EMNLP 2024)
    # and a 120-300 word answer (reasoning/syllogism.py); an article noted "áp
    # dụng" but not cited is a Tier-1 issue (reasoning/verifier.py:note_issues).
    # Needs use_irac_syllogism, without dev_rules. Off by default.
    "article_notes": False,
    # ---- Legal Reasoning Layer ablation flags (all False = v2 baseline) ----
    # Module 0: Adaptive Actor-Act Decomposition for multi-defendant criminal cases.
    "use_actor_decomposition": False,
    # Module 1: HippoRAG-style PPR over REFERS_TO + LEGAL_DEP Law->Law edges.
    "use_ppr_links": False,
    # Module 2: PoG/Self-RAG Coverage Critic + bounded 2nd-hop Graph Tools.
    "use_adaptive_hop2": False,
    "hop2_llm_critic": True,
    "hop2_max_added": 4,
    # Module 3A: Deterministic symbolic pre-calculator & statutory invariants.
    "use_symbolic": False,
    # Module 3B: Structured IRAC + 4-element + Counter-Hypothesis prompt.
    "use_irac_syllogism": False,
    # Module 4A: Tier-1 deterministic Vietnamese legal rule guard ($0).
    "use_legal_verifier": False,
    # Module 4B: Tier-2 conditional Factored CoVe Critic (ACL 2024).
    "use_cove_verifier": False,
    # Interactive low-latency web controls (all safe defaults for offline batch).
    "parallel_workers": 1,
    "judge_fast": False,
    "cove_only_on_flags": False,
    "allowed_codes": None,
}

# Ready-to-run ablation presets for thesis evaluation & CLI (--reasoning-mode).
REASONING_PRESETS: Dict[str, Dict] = {
    "v2": {},
    "m1_m2": {
        "use_ppr_links": True,
        "use_adaptive_hop2": True,
    },
    "m1_m2_m3": {
        "use_ppr_links": True,
        "use_adaptive_hop2": True,
        "use_symbolic": True,
        "use_irac_syllogism": True,
    },
    "web_fast": {
        "use_ppr_links": True,
        "use_adaptive_hop2": True,
        "hop2_llm_critic": True,
        "hop2_max_added": 2,
        "use_symbolic": True,
        "use_irac_syllogism": True,
        "use_legal_verifier": True,
        "use_cove_verifier": True,
        "cove_only_on_flags": True,
        "judge_fast": True,
        "parallel_workers": 8,
        "max_candidates": 4,
        "general_slots": 3,
        "max_issues": 3,
        "law_text_chars": 2800,
        "answer_max_tokens": 1600,
        "guidance_chars": 1400,
    },
    "full": {
        "use_actor_decomposition": True,
        "use_ppr_links": True,
        "use_adaptive_hop2": True,
        "use_symbolic": True,
        "use_irac_syllogism": True,
        "use_legal_verifier": True,
        "use_cove_verifier": True,
    },
}
# The thesis system: "full" plus the symbolic inference engine (Proof Roadmap).
REASONING_PRESETS["full_ky_hieu"] = {**REASONING_PRESETS["full"], "symbolic_engine": True}
# "full" plus the JurisMA-style element sheet and draft-driven law search.
REASONING_PRESETS["full_tu_van"] = {**REASONING_PRESETS["full"], "consult_elements": True, "draft_law_search": True}
# "full" plus the L4L-style solver step (dual extractors + Z3 over formalized articles).
REASONING_PRESETS["full_l4l"] = {**REASONING_PRESETS["full"], "l4l_engine": True}
# Both additions together, the main system of the thesis.
REASONING_PRESETS["full_l4l_tu_van"] = {**REASONING_PRESETS["full_tu_van"], "l4l_engine": True}
# --route-vote: rejected articles kept, chosen on the 74 luatvietnam questions (docs §12), under evaluation.
ROUTE_VOTE_KEEP = 5


# Display names for codes that are not obvious to the LLM.
LAW_NAMES = {
    "BLDS": "Bộ luật Dân sự",
    "XLVPHC": "Luật Xử lý vi phạm hành chính",
    "ND282": "Nghị định 282/2025/NĐ-CP",
    "ND250": "Nghị định 250/2025/NĐ-CP",
    "TTLT01": "Thông tư liên tịch 01/2017/TTLT",
    "THAHS": "Luật Thi hành án hình sự",
    "TGTG": "Luật Thi hành tạm giữ, tạm giam",
}


class _JsonStringFieldStreamer:
    """Incrementally extract and unescape a single JSON string field (e.g.
    "cau_tra_loi") from raw streaming LLM chunks and forward clean text deltas
    to `emit(delta)` in real time."""

    _KEY_RE = re.compile(r'"cau_tra_loi"\s*:\s*"')

    def __init__(self, emit: Callable[[str], None]):
        self.emit = emit
        self._buf = ""
        self._state = "seek"  # seek -> in_str -> done
        self._esc = False
        self._u_buf: Optional[str] = None

    def feed(self, chunk: str) -> None:
        if self._state == "done" or not chunk:
            return
        if self._state == "seek":
            self._buf += chunk
            m = self._KEY_RE.search(self._buf)
            if not m:
                if len(self._buf) > 4096:
                    self._buf = self._buf[-64:]
                return
            rest = self._buf[m.end() :]
            self._buf = ""
            self._state = "in_str"
            self._process_str(rest)
        else:
            self._process_str(chunk)

    def _process_str(self, s: str) -> None:
        out = []
        for ch in s:
            if self._state == "done":
                break
            if self._u_buf is not None:
                self._u_buf += ch
                if len(self._u_buf) == 4:
                    try:
                        out.append(chr(int(self._u_buf, 16)))
                    except ValueError:
                        out.append("\\u" + self._u_buf)
                    self._u_buf = None
                continue
            if self._esc:
                self._esc = False
                if ch == "n":
                    out.append("\n")
                elif ch == "r":
                    out.append("")
                elif ch == "t":
                    out.append("\t")
                elif ch == "u":
                    self._u_buf = ""
                else:
                    out.append(ch)
                continue
            if ch == "\\":
                self._esc = True
                continue
            if ch == '"':
                self._state = "done"
                break
            out.append(ch)
        if out:
            self.emit("".join(out))


def _call_generate(
    generate: Generate,
    prompt: str,
    max_tokens: Optional[int] = None,
    think: Optional[bool] = None,
    on_chunk: Optional[Callable[[str], None]] = None,
) -> str:
    """Invoke generate(), forwarding `think` and `on_chunk` only when the callable
    accepts them (so lightweight test fakes keep working unchanged)."""
    kwargs: Dict[str, object] = {}
    if max_tokens is not None:
        kwargs["max_tokens"] = max_tokens
    if think is not None or on_chunk is not None:
        try:
            params = inspect.signature(generate).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            if think is not None and ("think" in params or has_var_kw):
                kwargs["think"] = think
            if on_chunk is not None and ("on_chunk" in params or has_var_kw):
                kwargs["on_chunk"] = on_chunk
        except (TypeError, ValueError):
            pass
    return generate(prompt, **kwargs)


def _current_date_note(cfg: Dict) -> str:
    label = str(cfg.get("ngay_hien_tai") or "").strip()
    if not label:
        today = datetime.date.today()
        label = f"tháng {today.month}/{today.year}"
    return f"Thời điểm hiện tại: {label} (dùng mốc này để tính tuổi từ ngày/tháng/năm sinh nếu câu hỏi có nêu)."


def law_label(g: HierarGraph, law_node: str) -> str:
    d = g.node(law_node)
    code = d.get("bo_luat", "BLHS")
    return f"{LAW_NAMES.get(code, code)} Điều {d['entry']}{d.get('suffix', '') or ''}"


def guidance_items(g: HierarGraph, law_node: str) -> List[Dict]:
    """Return guidance units interpreting ``law_node``.

    Reads directly from static first-class Guidance nodes via INTERPRETS edges
    when present; falls back to legacy Law.related_laws attachments otherwise.
    """
    gids = g.predecessors(law_node, "INTERPRETS")
    if gids:
        out = []
        for gid in gids:
            d = g.node(gid)
            out.append({
                "node_id": gid,
                "id": d.get("source_id", gid),
                "text": d.get("description", ""),
                "doc_name": d.get("doc_name", ""),
                "doc_type": d.get("doc_type", ""),
            })
        return out
    return [r for r in g.node(law_node).get("related_laws") or [] if isinstance(r, dict) and r.get("loai") == "van_ban_huong_dan"]


def _unit(v) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n else v


def guidance_index(g: HierarGraph, embed: Optional[Embed] = None) -> List[Tuple[Dict, List[str], np.ndarray]]:
    """Every guidance unit once, with the Law nodes it interprets and its L2 vector.

    When static Guidance nodes exist in the graph, uses their pre-computed
    embeddings and INTERPRETS edges directly (zero runtime embedding calls).
    """
    cached = getattr(g, "_guidance_index", None)
    if cached is not None:
        return cached
    gids = g.nodes_of("Guidance")
    if gids:
        index = []
        for gid in gids:
            d = g.node(gid)
            emb = g.embedding(gid)
            if emb is None:
                if embed is None:
                    continue
                emb = _unit(embed(d.get("description", "")))
            item = {
                "node_id": gid,
                "id": d.get("source_id", gid),
                "text": d.get("description", ""),
                "doc_name": d.get("doc_name", ""),
                "doc_type": d.get("doc_type", ""),
            }
            laws = g.neighbors(gid, "INTERPRETS")
            index.append((item, laws, _unit(emb)))
        g._guidance_index = index
        return index
    by_key: Dict[Tuple[str, str], Tuple[Dict, List[str]]] = {}
    for law in g.nodes_of("Law"):
        for item in guidance_items(g, law):
            key = (item.get("id", ""), item.get("text", ""))
            by_key.setdefault(key, (item, []))[1].append(law)
    index = [(item, laws, _unit(embed(item.get("text", "")))) for item, laws in by_key.values()]
    g._guidance_index = index
    return index


def guidance_laws(g: HierarGraph, query_vec, embed: Optional[Embed], top_k: int) -> List[str]:
    """Route 2: vector search over static Guidance nodes followed by INTERPRETS edges."""
    if g.nodes_of("Guidance"):
        hits = g.search(query_vec, "Guidance", top_k=top_k)
        out: List[str] = []
        for gid, _ in hits:
            for law in g.neighbors(gid, "INTERPRETS"):
                if law not in out:
                    out.append(law)
        return out
    index = guidance_index(g, embed)
    if not index:
        return []
    q = _unit(query_vec)
    ranked = sorted(index, key=lambda x: -float(x[2] @ q))[:top_k]
    out: List[str] = []
    for _, laws, _ in ranked:
        for law in laws:
            if law not in out:
                out.append(law)
    return out


def pick_guidance(
    items: List[Dict],
    query_vec,
    embed: Optional[Embed],
    budget: int,
    g: Optional[HierarGraph] = None,
) -> str:
    """The guidance units closest to the question that fit in budget
    chars, in that order. Uses static Guidance node embeddings when available."""
    if query_vec is None or (embed is None and g is None):
        ranked = items
    else:
        q = _unit(query_vec)

        def _score(it: Dict) -> float:
            nid = it.get("node_id")
            if g is not None and nid:
                emb = g.embedding(nid)
                if emb is not None:
                    return float(_unit(emb) @ q)
            if embed is not None:
                return float(_unit(embed(it.get("text", ""))) @ q)
            return 0.0

        ranked = sorted(items, key=lambda it: -_score(it))
    parts, used = [], 0
    for it in ranked:
        part = f"{it.get('id', '')}: {it.get('text', '')}"
        if used and used + len(part) > budget:
            continue
        parts.append(part[: budget - used])
        used += len(parts[-1]) + 3
        if used >= budget:
            break
    return " | ".join(parts)


def parse_crime_list(text: str) -> List[str]:
    first, last = text.find("["), text.rfind("]")
    if first == -1 or last < first:
        return []
    try:
        data = ast.literal_eval(text[first : last + 1])
    except (SyntaxError, ValueError):
        return []
    return [str(x).strip() for x in data if str(x).strip()] if isinstance(data, list) else []


def laws_of_cases(g: HierarGraph, ranked_cases) -> List[str]:
    out: List[str] = []
    for case, _ in ranked_cases:
        for law in g.neighbors(case, "RELATES_TO_LAW"):
            if law not in out:
                out.append(law)
    return out


def parse_rank(text: str) -> List[int]:
    """[3, 1, 2] or "rank: [3,1,2]" -> [3, 1, 2]; [] if unreadable."""
    first, last = text.find("["), text.rfind("]")
    if first == -1 or last < first:
        return []
    out: List[int] = []
    for tok in text[first + 1 : last].replace(" ", "").split(","):
        if tok.isdigit() and int(tok) not in out:
            out.append(int(tok))
    return out


def _apply_rank(items: List, rank: List[int], keep: int) -> List:
    """Items in the LLM's order (1-based numbers), unknown numbers ignored,
    unranked items after; first ``keep``."""
    picked = [items[i - 1] for i in rank if 1 <= i <= len(items)]
    picked += [x for x in items if x not in picked]
    return picked[:keep]


def is_general_law(d: Dict) -> bool:
    """BLHS general part (Điều 1-107), procedural/execution/administrative/valuation/
    crime-report statutes, and BLDS Chương XX (Điều 584-608: non-contractual damages)."""
    code = d.get("bo_luat", "BLHS")
    if code in ("BLTTHS", "THAHS", "TGTG", "XLVPHC", "ND282", "ND250", "TTLT01"):
        return True
    entry = str(d.get("entry", ""))
    if code == "BLHS":
        return entry.isdigit() and int(entry) <= 107
    if code == "BLDS":
        return entry.isdigit() and 584 <= int(entry) <= 608
    return False


_VI_TONE_FIX = str.maketrans("", "")
_OLD_TONES = (
    ("oá", "óa"), ("oà", "òa"), ("oả", "ỏa"), ("oã", "õa"), ("oạ", "ọa"),
    ("oé", "óe"), ("oè", "òe"), ("oẻ", "ỏe"), ("oẽ", "õe"), ("oẹ", "ọe"),
    ("uý", "úy"), ("uỳ", "ùy"), ("uỷ", "ủy"), ("uỹ", "ũy"), ("uỵ", "ụy"),
)
_GENERAL_STOP = {
    "của", "và", "các", "có", "không", "là", "về", "trong", "cho", "người", "bị",
    "được", "tại", "theo", "với", "đến", "khi", "một", "những", "này", "đó", "hoặc",
    "từ", "vào", "ra", "lên", "để", "phải", "nếu", "thì", "hay", "như", "việc",
    "hành", "vi", "quy", "định", "luật", "bộ", "hình", "sự", "tố", "tụng",
}


def _norm_vi_title(text: str) -> str:
    s = unicodedata.normalize("NFC", (text or "").lower())
    for old, new in _OLD_TONES:
        s = s.replace(old, new)
    return s


def _title_tokens(text: str) -> List[str]:
    return [w for w in re.findall(r"[a-zà-ỹ0-9]+", _norm_vi_title(text)) if len(w) > 1 and w not in _GENERAL_STOP]


def search_general_titles(g: HierarGraph, query: str, query_vec, embed: Embed, top_k: int) -> List[str]:
    """Deterministic fallback for general/procedural/execution articles
    (BLHS Điều 1-107, BLTTHS, THAHS, TGTG): combines embedding similarity with
    lexical overlap on short article titles so exact procedural terms like
    'kháng cáo quá hạn' (Điều 335) or 'xóa án tích' (Điều 70) are found even
    when the LLM outputs [] for LEGAL_ISSUES_PROMPT."""
    index = general_title_index(g, embed)
    if not index or top_k <= 0:
        return []
    q = _unit(query_vec)
    ql = _norm_vi_title(query)
    q_toks = _title_tokens(query)
    q_set = set(q_toks)
    q_bi = {f"{q_toks[i]} {q_toks[i + 1]}" for i in range(len(q_toks) - 1)}
    scored = []
    for n, tv in index:
        emb_s = float(tv @ q)
        tl = _norm_vi_title(g.node(n).get("title", ""))
        tw = _title_tokens(tl)
        t_set = set(tw)
        t_bi = {f"{tw[i]} {tw[i + 1]}" for i in range(len(tw) - 1)}
        cov = len(t_set & q_set) / (len(t_set) + 2.0) if t_set else 0.0
        bi = len(t_bi & q_bi) / (len(t_bi) + 1.0) if t_bi else 0.0
        exact = 0.25 if (len(tl) >= 6 and tl in ql) else 0.0
        scored.append((emb_s + 0.45 * cov + 0.45 * bi + exact, n))
    scored.sort(key=lambda x: -x[0])
    return [n for _, n in scored[:top_k]]


def all_title_index(g: HierarGraph, embed: Embed) -> List[Tuple[str, np.ndarray]]:
    """(Law node, embedding of its title) for every article of every code."""
    cached = getattr(g, "_all_title_index", None)
    if cached is not None:
        return cached
    index = []
    for n in g.nodes_of("Law"):
        d = g.node(n)
        title = d.get("title") or str(d.get("description", ""))[:80]
        index.append((n, _unit(embed(title))))
    g._all_title_index = index
    return index


def search_all_titles(g: HierarGraph, query: str, query_vec, embed: Embed, top_k: int,
                      keep: Optional[Callable[[str], bool]] = None) -> List[str]:
    """Like search_general_titles, over the titles of all articles: title
    embedding similarity + word and word-pair overlap with the query + a bonus
    when the whole title occurs in the query. Finds procedural and penalty
    articles whose title uses the legal term the question paraphrases."""
    if top_k <= 0:
        return []
    q = _unit(query_vec)
    ql = _norm_vi_title(query)
    q_toks = _title_tokens(query)
    q_set = set(q_toks)
    q_bi = {f"{q_toks[i]} {q_toks[i + 1]}" for i in range(len(q_toks) - 1)}
    scored = []
    for n, tv in all_title_index(g, embed):
        if keep is not None and not keep(n):
            continue
        tl = _norm_vi_title(g.node(n).get("title", ""))
        tw = _title_tokens(tl)
        t_set = set(tw)
        t_bi = {f"{tw[i]} {tw[i + 1]}" for i in range(len(tw) - 1)}
        cov = len(t_set & q_set) / (len(t_set) + 2.0) if t_set else 0.0
        bi = len(t_bi & q_bi) / (len(t_bi) + 1.0) if t_bi else 0.0
        exact = 0.25 if (len(tl) >= 6 and tl in ql) else 0.0
        scored.append((float(tv @ q) + 0.45 * cov + 0.45 * bi + exact, n))
    scored.sort(key=lambda x: (-x[0], x[1]))
    return [n for _, n in scored[:top_k]]


def general_title_index(g: HierarGraph, embed: Embed) -> List[Tuple[str, np.ndarray]]:
    """(Law node, embedding of its title) for the general articles; titles
    are short and say what the article is about ("Án treo"), the full text
    is long. Kept on the graph object."""
    cached = getattr(g, "_general_title_index", None)
    if cached is not None:
        return cached
    index = []
    for n in g.nodes_of("Law"):
        d = g.node(n)
        if is_general_law(d) and d.get("title"):
            index.append((n, _unit(embed(d["title"]))))
    g._general_title_index = index
    return index


def _words(text: str) -> List[str]:
    return re.findall(r"\w+", (text or "").lower())


def _grams(text: str, n: int = 3) -> set:
    w = _words(text)
    return {" ".join(w[i : i + n]) for i in range(len(w) - n + 1)}


# Names of the codes and of liability itself are ordinary words in a legal
# issue, not a sign of copying.
LAW_NAME_GRAMS = set().union(*(_grams(t) for t in (
    "bộ luật hình sự", "bộ luật tố tụng hình sự", "trách nhiệm hình sự", "vụ án hình sự", "tố tụng hình sự",
)))


def copied_from_prompt(item: str, template: str, source: str) -> List[str]:
    """3-word phrases of item that occur in the prompt's own text (the
    template, before the question) but not in source (question + rewrite):
    the model repeated the instructions instead of reading the question.
    Qwen3-8B did it in every run (example articles, example issues, then
    the wording of the issue definition)."""
    fixed = template.split("{")[0]
    return sorted((_grams(item) & _grams(fixed)) - _grams(source) - LAW_NAME_GRAMS)


def parse_issues(text: str) -> List[Dict[str, str]]:
    """[{"van_de", "trich"}] from LEGAL_ISSUES_PROMPT; a plain list of
    strings is accepted with an empty "trich"."""
    first, last = text.find("["), text.rfind("]")
    if first == -1 or last < first:
        return []
    try:
        data = json.loads(text[first : last + 1])
    except json.JSONDecodeError:
        return [{"van_de": x, "trich": ""} for x in parse_crime_list(text)]
    out = []
    for x in data if isinstance(data, list) else []:
        if isinstance(x, dict) and str(x.get("van_de", "")).strip():
            out.append({"van_de": str(x["van_de"]).strip(), "trich": str(x.get("trich", "")).strip()})
        elif isinstance(x, str) and x.strip():
            out.append({"van_de": x.strip(), "trich": ""})
    return out


def grounded_issues(issues: List[Dict[str, str]], source: str, template: str, min_overlap: float = 0.7) -> Tuple[List[str], List[Dict]]:
    """Keep an issue only if its quote is (mostly) words of the question and
    its name repeats no phrase of the prompt that the question lacks.
    Returns (kept names, dropped with the reason)."""
    src = set(_words(source))
    kept, dropped = [], []
    for it in issues:
        quote = _words(it["trich"])
        copied = copied_from_prompt(it["van_de"], template, source)
        if not quote or sum(w in src for w in quote) / len(quote) < min_overlap:
            dropped.append({**it, "ly_do": "trích dẫn không có trong câu hỏi"})
        elif copied:
            dropped.append({**it, "ly_do": "chép chữ của prompt: " + ", ".join(copied)})
        else:
            kept.append(it["van_de"])
    return kept, dropped


def prompt_templates(cfg: Dict) -> Dict[str, str]:
    """The answer / rewrite / legal-issue templates for cfg["dev_rules"]."""
    if cfg.get("dev_rules", DEFAULTS["dev_rules"]):
        return {"answer": QA_ANSWER_PROMPT, "rewrite": QA_REWRITE_PROMPT, "issues": LEGAL_ISSUES_PROMPT}
    return {"answer": QA_ANSWER_PROMPT_PRE_DEV, "rewrite": QA_REWRITE_PROMPT_PRE_DEV, "issues": LEGAL_ISSUES_PROMPT_PRE_DEV}


def rewrite_question(question: str, generate: Generate, date_note: str = "",
                     template: Optional[str] = None) -> str:
    """The question in legal language, or "" if empty. template: default
    for DEFAULTS["dev_rules"] (QA_REWRITE_PROMPT_PRE_DEV unless it is on)."""
    prompt = (template or prompt_templates(DEFAULTS)["rewrite"]).format(question=question)
    if date_note:
        prompt = f"{date_note}\n\n{prompt}"
    text = generate(prompt, max_tokens=256).strip()
    return text.strip("`").strip()


def llm_issue_laws(
    g: HierarGraph, question: str, generate: Generate, embed: Embed, per_issue: int, max_issues: int = 5,
    rewrite: str = "", rank_vec=None, template: Optional[str] = None,
) -> Tuple[List[str], List[Dict]]:
    """The LLM names <=max_issues general legal issues; each goes to the general
    articles whose titles are closest. With rank_vec, candidates are ranked by
    combining issue-to-title similarity and question-to-title similarity so
    exact title matches for a legal issue are not drowned out by a long
    rewrite while unrelated habit issues still sink."""
    template = template or prompt_templates(DEFAULTS)["issues"]
    prompt = template.format(question=question, rewrite=rewrite or question)
    issues, dropped = grounded_issues(
        parse_issues(generate(prompt, max_tokens=1024)), f"{question} {rewrite}", template
    )
    index = general_title_index(g, embed)
    laws: List[str] = []
    best_issue_sim: Dict[str, float] = {}
    hits = []
    for issue in issues[:max_issues]:
        if not index or not issue.strip():
            continue
        q = _unit(embed(issue))
        ranked = sorted(index, key=lambda x: -float(x[1] @ q))[:per_issue]
        hits.append({"van_de": issue, "dieu": [law_label(g, n) for n, _ in ranked],
                     "cosine": [round(float(v @ q), 3) for _, v in ranked]})
        for n, v in ranked:
            sim = float(v @ q)
            if n not in best_issue_sim or sim > best_issue_sim[n]:
                best_issue_sim[n] = sim
            if n not in laws:
                laws.append(n)
    if rank_vec is not None and laws:
        title_vec = dict(index)
        r = _unit(rank_vec)
        laws.sort(key=lambda n: -(0.5 * best_issue_sim.get(n, 0.0) + 0.5 * float(title_vec[n] @ r)))
    hits += [{"van_de": d["van_de"], "bo": d["ly_do"], "trich": d["trich"]} for d in dropped]
    return laws, hits


def llm_crime_laws(
    g: HierarGraph, text: str, generate: Generate, embed: Embed, nodes_per_crime: int = 1
) -> Tuple[List[str], List[Dict]]:
    """The original retrieve_law: the LLM names <=3 crimes, each goes to
    its nearest Crime node(s) (1 in the original), then back to their Law
    nodes."""
    crimes = parse_crime_list(generate(RETRIEVE_LAW_PROMPT.format(fact=text), max_tokens=256))
    laws: List[str] = []
    hits = []
    for name in crimes[:3]:
        for crime_node, sim in g.search(embed(name), "Crime", top_k=nodes_per_crime):
            hits.append({"ten_llm": name, "crime_node": g.node(crime_node)["description"], "cosine": round(sim, 3)})
            for law in g.predecessors(crime_node, "RELATED_CRIME"):
                if law not in laws:
                    laws.append(law)
    return laws, hits


def reranked_cases(g: HierarGraph, query_vec, query_text: str, generate: Generate, cfg: Dict) -> Dict:
    """The original top_retrieve + direct_retrieve + rerank."""
    clusters = [c for c, _ in g.search(query_vec, "Cluster", top_k=cfg["rerank_clusters_from"])]
    # Cluster nodes keep their LLM summary in "summary" (graph/build.py); reading
    # "description" gave the reranker an empty list "1. 2. 3. 4. 5." (HANDOFF 11.19,
    # all 34 clusters), which the case pipeline (judge/case_pipeline.py) uses.
    listing = "\n".join(
        f"{i}. {g.node(c).get('summary') or g.node(c).get('description', '')}" for i, c in enumerate(clusters, 1)
    )
    rank = parse_rank(generate(RERANK_CLUSTERS_PROMPT.format(cluster_summaries=listing, query_text=query_text), max_tokens=64))
    kept_clusters = _apply_rank(clusters, rank, cfg["n_clusters"])
    pool: List[str] = []
    for c in kept_clusters:
        for case, _ in g.search(query_vec, "Case", top_k=cfg["top_k_cases"], among=g.predecessors(c, "BELONGS_TO")):
            if case not in pool:
                pool.append(case)
    for case, _ in direct_cases(g, query_vec, cfg["top_k_cases"]):
        if case not in pool:
            pool.append(case)
    listing = "\n".join(f"code{i}: {g.node(c).get('description', '')[:800]}" for i, c in enumerate(pool, 1))
    rank = parse_rank(generate(RERANK_CASES_PROMPT.format(neighbor_summaries=listing, query_text=query_text), max_tokens=64))
    kept = _apply_rank(pool, rank, cfg["rerank_cases_keep"])
    return {"cum": kept_clusters, "an_ung_vien": pool, "an": kept}


_EXPLICIT_ART_RE = re.compile(
    r"\bđiều\s+(\d{1,3}[a-z]?)(?:\s+(?:của\s+)?(BLTTHS|Bộ luật Tố tụng hình sự|BLDS|Bộ luật Dân sự|BLHS|Bộ luật Hình sự|THAHS|TGTG|XLVPHC|NĐ\s*282|NĐ\s*250|TTLT\s*01))?",
    re.I,
)


def _explicit_question_articles(g: HierarGraph, question: str) -> List[str]:
    """Resolve statute articles explicitly named by the user in the question
    (e.g. 'Điều 17 BLHS', 'Điều 155 BLTTHS'). Purely generic, zero crime rules."""
    found: List[str] = []
    for m in _EXPLICIT_ART_RE.finditer(question or ""):
        art = m.group(1).lower()
        raw_code = (m.group(2) or "BLHS").upper()
        if "TỐ TỤNG" in raw_code or "BLTTHS" in raw_code:
            code = "BLTTHS"
        elif "DÂN SỰ" in raw_code or "BLDS" in raw_code:
            code = "BLDS"
        elif "THAHS" in raw_code:
            code = "THAHS"
        elif "TGTG" in raw_code:
            code = "TGTG"
        elif "XLVPHC" in raw_code:
            code = "XLVPHC"
        elif "282" in raw_code:
            code = "ND282"
        elif "250" in raw_code:
            code = "ND250"
        elif "01" in raw_code:
            code = "TTLT01"
        else:
            code = "BLHS"
        nid = lookup_article(g, code, art)
        if nid and nid not in found:
            found.append(nid)
    return found


def _actor_route_laws(
    g: HierarGraph, decomp: Optional[Dict], embed: Embed
) -> Tuple[List[str], List[str], List[Dict]]:
    """Per-actor isolated retrieval to eliminate Cross-Actor Semantic Bleed.

    For each actor in ``decomp["cac_chu_the"]``:
    - Looks up each suspected crime (top_k=1 Crime -> RELATED_CRIME Law),
    - Searches Law nodes with the actor's isolated act query (top_k=1).
    Also matches ``decomp["van_de_phan_chung"]`` against general-part titles
    (e.g. BLHS Đ10, Đ15, Đ17).
    """
    if not decomp or not decomp.get("da_chu_the"):
        return [], [], []
    crime_laws: List[str] = []
    general_laws: List[str] = []
    hits: List[Dict] = []
    seen_crime_names = set()

    for actor in decomp.get("cac_chu_the") or []:
        actor_name = actor.get("chu_the", "")
        actor_found: List[str] = []
        for cname in actor.get("toi_danh_nghi_van") or []:
            key = cname.strip().lower()
            if not key or key in seen_crime_names:
                continue
            seen_crime_names.add(key)
            for crime_node, sim in g.search(embed(cname), "Crime", top_k=1):
                for law in g.predecessors(crime_node, "RELATED_CRIME"):
                    if law not in crime_laws:
                        crime_laws.append(law)
                    if law not in actor_found:
                        actor_found.append(law)
        act_q = str(actor.get("truy_van_hanh_vi") or "").strip()
        if act_q:
            for law, _sim in g.search(embed(act_q), "Law", top_k=1):
                if law not in crime_laws:
                    crime_laws.append(law)
                if law not in actor_found:
                    actor_found.append(law)
        hits.append({"chu_the": actor_name, "dieu": [law_label(g, n) for n in actor_found]})

    gen_issues = decomp.get("van_de_phan_chung") or []
    if gen_issues:
        index = general_title_index(g, embed)
        for issue in gen_issues:
            if not index or not issue.strip():
                continue
            qv = _unit(embed(issue))
            best_n, _best_v = max(index, key=lambda x: float(x[1] @ qv))
            if best_n not in general_laws:
                general_laws.append(best_n)
    return crime_laws, general_laws, hits


def _fused_query_vec(question: str, rewrite: str, embed: Embed) -> Tuple[np.ndarray, np.ndarray]:
    """Return (raw_vec, fused_vec). Anchoring the query embedding to the
    immutable raw question (0.55 raw + 0.45 rewrite) dampens Step-1 lexical
    drift so Step-2 and Step-4 retrieval stay stable across runs."""
    raw_vec = _unit(embed(question))
    rew = (rewrite or "").strip()
    if not rew or rew == (question or "").strip():
        return raw_vec, raw_vec
    rew_vec = _unit(embed(rew))
    return raw_vec, _unit(0.55 * raw_vec + 0.45 * rew_vec)


def _rrf_merge(ranked_lists: List[List[str]], top_k: int, k: int = 60) -> List[str]:
    """Reciprocal Rank Fusion over multiple ranked node lists.
    Ties break by primary-list rank before alphabetical node ID."""
    scores: Dict[str, float] = {}
    primary_rank: Dict[str, int] = {}
    if ranked_lists:
        for r, nid in enumerate(ranked_lists[0], 1):
            primary_rank.setdefault(nid, r)
    for lst in ranked_lists:
        for rank, nid in enumerate(lst, 1):
            scores[nid] = scores.get(nid, 0.0) + 1.0 / (k + rank)
    ordered = sorted(
        scores.items(),
        key=lambda x: (-round(x[1], 8), primary_rank.get(x[0], 10**9), x[0]),
    )
    return [nid for nid, _ in ordered[:top_k]]


def _answer_has_cjk(answer: Optional[Dict]) -> bool:
    """True if any user-facing field of the structured answer contains leaked CJK."""
    if not isinstance(answer, dict):
        return False
    if find_cjk(str(answer.get("cau_tra_loi") or "")):
        return True
    for t in answer.get("toi_danh") or []:
        if find_cjk(str(t)):
            return True
    for c in answer.get("dieu_luat") or []:
        if isinstance(c, dict):
            for v in c.values():
                if find_cjk(str(v or "")):
                    return True
    return False


def _render_cfg_for(cfg: Dict, n_laws: int) -> Dict:
    """Cap per-article text and guidance budgets once >=6 statutes are shown
    so the prompt + 3072/4096-token IRAC completion stays safely inside the
    Ollama context window without silent truncation."""
    if n_laws >= 6:
        return {
            **cfg,
            "law_text_chars": min(int(cfg["law_text_chars"]), 3500),
            "guidance_chars": min(int(cfg["guidance_chars"]), 1200),
        }
    return cfg


def retrieve_candidates(
    g: HierarGraph, question: str, query_vec, generate: Generate, embed: Embed, cfg: Dict, query_text: str = "",
    rewrite: str = "", actor_decomp: Optional[Dict] = None,
) -> Dict:
    """rewrite: the question in legal language; the LLM guesses read both,
    while vector routes fuse the immutable raw question with the rewrite."""
    routes: Dict[str, List[str]] = {}
    rerank = None
    if not cfg["dung_an"]:
        pass
    elif cfg["rerank"]:
        rerank = reranked_cases(g, query_vec, query_text or question, generate, cfg)
        routes["an_tuong_tu"] = laws_of_cases(g, [(c, 0.0) for c in rerank["an"]])
    else:
        routes["truc_tiep"] = laws_of_cases(g, direct_cases(g, query_vec, cfg["top_k_cases"]))
        routes["qua_cum"] = laws_of_cases(g, cluster_cases(g, query_vec, cfg["n_clusters"], cfg["top_k_cases"]))

    guess_text = f"{question}\nDiễn đạt pháp lý: {rewrite}" if rewrite else question
    raw_vec, question_vec = _fused_query_vec(question, rewrite, embed)
    workers = max(1, int(cfg.get("parallel_workers", 1)))
    issue_hits: List[Dict] = []

    def _dual_law_text() -> List[str]:
        k = cfg["top_k_laws_text"]
        r_fused = [n for n, _ in g.search(question_vec, "Law", top_k=k)]
        if raw_vec is question_vec:
            return r_fused
        r_raw = [n for n, _ in g.search(raw_vec, "Law", top_k=k)]
        return _rrf_merge([r_fused, r_raw], top_k=k)

    def _dual_guidance() -> List[str]:
        k = cfg["top_k_guidance"]
        cap = max(k * 2, 6)
        r_fused = guidance_laws(g, question_vec, embed, k)
        if raw_vec is question_vec:
            return r_fused[:cap]
        r_raw = guidance_laws(g, raw_vec, embed, k)
        return _rrf_merge([r_fused, r_raw], top_k=cap)

    if workers > 1 and cfg["general_slots"]:
        with ThreadPoolExecutor(max_workers=2) as pool:
            f_crime = pool.submit(llm_crime_laws, g, guess_text, generate, embed, cfg["crime_nodes_per_guess"])
            f_issue = pool.submit(
                llm_issue_laws, g, question, generate, embed, cfg["laws_per_issue"], cfg["max_issues"], rewrite, question_vec,
                prompt_templates(cfg)["issues"],
            )
            routes["van_ban_luat"] = _dual_law_text()
            routes["huong_dan"] = _dual_guidance()
            routes["llm_doan_toi"], crime_hits = f_crime.result()
            routes["van_de_phap_ly"], issue_hits = f_issue.result()
    else:
        routes["llm_doan_toi"], crime_hits = llm_crime_laws(g, guess_text, generate, embed, cfg["crime_nodes_per_guess"])
        routes["van_ban_luat"] = _dual_law_text()
        routes["huong_dan"] = _dual_guidance()
        if cfg["general_slots"]:
            routes["van_de_phap_ly"], issue_hits = llm_issue_laws(
                g, question, generate, embed, cfg["laws_per_issue"], cfg["max_issues"], rewrite, question_vec,
                prompt_templates(cfg)["issues"],
            )

    is_multi = bool(actor_decomp and actor_decomp.get("da_chu_the"))
    explicit_laws = _explicit_question_articles(g, question)
    if explicit_laws:
        routes["neu_truc_tiep"] = explicit_laws
    actor_hits: List[Dict] = []
    if is_multi:
        actor_crime_laws, actor_gen_laws, actor_hits = _actor_route_laws(g, actor_decomp, embed)
        routes["phan_ra_chu_the"] = actor_crime_laws
        merged_gen: List[str] = []
        for n in actor_gen_laws + routes.get("van_de_phap_ly", []):
            if n not in merged_gen:
                merged_gen.append(n)
        routes["van_de_phap_ly"] = merged_gen

    gen_slots = max(cfg["general_slots"], 8) if is_multi else cfg["general_slots"]
    if gen_slots and len(routes.get("van_de_phap_ly", [])) < gen_slots:
        fallback_gen = search_general_titles(
            g, f"{question} {rewrite}".strip(), question_vec, embed, gen_slots
        )
        routes.setdefault("van_de_phap_ly", [])
        for n in fallback_gen:
            if n not in routes["van_de_phap_ly"]:
                routes["van_de_phap_ly"].append(n)

    scope_text = f"{question} {rewrite}".strip()
    keep = (lambda n: not out_of_scope(g.node(n), scope_text)) if cfg.get("chapter_scope") else None
    if int(cfg.get("title_search_all") or 0) > 0:
        routes["ten_dieu"] = search_all_titles(g, scope_text, question_vec, embed, int(cfg["title_search_all"]), keep)
    if keep is not None:
        # An article the user named ("Điều 17 BLHS") is kept whatever its chapter.
        for r_key in list(routes.keys()):
            if r_key != "neu_truc_tiep":
                routes[r_key] = [n for n in routes[r_key] if keep(n)]

    allowed = {str(c).upper() for c in (cfg.get("allowed_codes") or []) if str(c).strip()}
    if allowed:
        for r_key in list(routes.keys()):
            filtered = [n for n in routes[r_key] if str(g.node(n).get("bo_luat", "BLHS")).upper() in allowed]
            if filtered:
                routes[r_key] = filtered

    order = ["neu_truc_tiep", "phan_ra_chu_the", "llm_doan_toi", "huong_dan", "van_ban_luat", "an_tuong_tu", "truc_tiep", "qua_cum"]
    candidates: List[str] = []
    for r in order:
        for law in routes.get(r, []):
            if law not in candidates:
                candidates.append(law)
    max_cand = max(cfg["max_candidates"], 16) if is_multi else cfg["max_candidates"]
    candidates = candidates[:max_cand]
    extra = [n for n in routes.get("van_de_phap_ly", []) if n not in candidates][:gen_slots]
    # Title matches come after the capped list, like the general slots, so they
    # never push out what the other routes found.
    extra += [n for n in routes.get("ten_dieu", []) if n not in candidates and n not in extra]
    return {
        "tuyen": routes,
        "rerank": rerank,
        "llm_toi_danh": crime_hits,
        "llm_van_de": issue_hits,
        "phan_ra_truy_xuat": actor_hits,
        "ung_vien": candidates + extra,
    }


def batch_screen_candidates(
    g: HierarGraph, law_nodes: List[str], question: str, generate: Generate
) -> Dict[str, Dict]:
    """Screen all candidate articles in ONE fast LLM call (used by web_fast for ~5-7s SLA).
    Comparing candidates side-by-side also improves general-part recall (e.g. BLHS Điều 70 vs 60)."""
    if not law_nodes:
        return {}
    lines = []
    for i, n in enumerate(law_nodes, 1):
        d = g.node(n)
        snippet = str(d.get("description") or "").replace("\n", " ")[:240]
        lines.append(f"{i}. [{law_label(g, n)}] {snippet}")
    prompt = (
        "Bạn là chuyên gia pháp lý Việt Nam. Xem câu hỏi và danh sách điều luật ứng viên bên dưới, "
        "chọn true cho những điều luật TRỰC TIẾP giúp trả lời câu hỏi, false cho điều không liên quan.\n\n"
        f"Câu hỏi: {question}\n\n"
        "Danh sách điều luật:\n" + "\n".join(lines) + "\n\n"
        'Chỉ trả lời đúng 1 JSON dạng {"1": true, "2": false, ...} (không giải thích thêm):'
    )
    raw = generate(prompt, max_tokens=128)
    first, last = raw.find("{"), raw.rfind("}")
    parsed: Dict[str, object] = {}
    if first != -1 and last >= first:
        try:
            obj = json.loads(raw[first : last + 1])
            if isinstance(obj, dict):
                parsed = obj
        except json.JSONDecodeError:
            parsed = {}
    out: Dict[str, Dict] = {}
    for i, n in enumerate(law_nodes, 1):
        val = parsed.get(str(i))
        ap = bool(val) if isinstance(val, bool) else (str(val).strip().lower() == "true")
        out[n] = {"cach": "don_gian", "ap_dung": ap}
    return out


def judge_candidate(g: HierarGraph, law_node: str, question: str, generate: Generate, mode: str,
                    chua_ro: bool = False, fast: bool = False) -> Dict:
    """ap_dung plus, for articles with judge_dep, the elements answered true
    ("dung") and false ("sai") and how many were not stated ("so_chua_ro")."""
    d = g.node(law_node)
    law = {
        "entry": d["entry"],
        "description": d["description"],
        "judge_dep": d.get("judge_dep") or [],
        "related_laws": d.get("related_laws") or [],
    }
    if law["judge_dep"] and not fast:
        out = judge_law(generate, question, law, mode, QA_JUDGE_ELEMENTS_PROMPT) if chua_ro else \
            judge_law(generate, question, law, mode)
        return {"cach": "judge_law", "ap_dung": out["ap_dung"], "so_dung": len(out["dung"]), "so_sai": len(out["sai"]),
                "so_chua_ro": len(out["khong_ro"]), "dung": out["dung"], "sai": out["sai"]}
    desc_slice = d["description"][:1500] if fast else d["description"]
    answer = generate(JUDGE_LAW_SIMPLE_PROMPT.format(law=desc_slice, case=question), max_tokens=16)
    return {"cach": "don_gian", "ap_dung": parse_bool(answer) is True}


def render_laws_for_answer(
    g: HierarGraph, law_nodes: List[str], cfg: Dict, judgments: Optional[Dict[str, Dict]] = None,
    query_vec=None, embed: Optional[Embed] = None,
) -> str:
    parts = []
    for n in law_nodes:
        d = g.node(n)
        text = d["description"][: cfg["law_text_chars"]]
        block = f"[{law_label(g, n)}]"
        note = chapter_note(d) if cfg.get("show_chapter") else ""
        if note:
            block += f" ({note})"
        if judgments and n in judgments:
            shown_judgment = render_judgment(judgments[n], cfg.get("yeu_to_trong_prompt", 15),
                                             open_verdicts=bool(cfg.get("rejected_by_routes")))
            block += f"\n{shown_judgment}" if shown_judgment else ""
        block += f"\n{text}"
        guidance = pick_guidance(guidance_items(g, n), query_vec, embed, cfg["guidance_chars"], g=g)
        if guidance:
            block += f"\nHướng dẫn áp dụng: {guidance}"
        parts.append(block)
    return "\n\n".join(parts)


def render_judgment(j: Dict, max_items: int, open_verdicts: bool = False) -> str:
    """The judge result shown with an article in the answer prompt.

    open_verdicts: "not accepted" is said only when an element was found false.
    With no false element the verdict is "chưa đủ dữ kiện"; an article without
    elements (general part, procedure) that was not accepted gets no verdict ("")."""
    verdict = "thỏa mãn" if j.get("ap_dung") else "không thỏa mãn"
    if open_verdicts and not j.get("ap_dung"):
        if j.get("cach") != "judge_law":
            return ""
        if not j.get("so_sai"):
            verdict = "chưa đủ dữ kiện để kết luận"
    lines = [f"Kiểm tra yếu tố cấu thành (chỉ tham khảo): {verdict}"]

    def listed(items: List[str]) -> str:
        more = len(items) - max_items
        return "; ".join(items[:max_items]) + (f"; và {more} yếu tố khác" if more > 0 else "")

    if j.get("dung"):
        lines.append(f"- Câu hỏi đã nêu, thỏa mãn: {listed(j['dung'])}")
    if j.get("sai"):
        lines.append(f"- Câu hỏi nêu ngược lại: {listed(j['sai'])}")
    if j.get("so_chua_ro"):
        lines.append(f"- Chưa rõ (câu hỏi không nhắc tới): {j['so_chua_ro']} yếu tố")
    return "\n".join(lines)


def escape_inner_quotes(text: str) -> str:
    """Escape the quotation marks a model left bare inside a JSON string value
    ('không được "xin phép" tùy ý'). A mark closes the string only when JSON
    syntax follows it; the words are not changed."""
    out: List[str] = []
    inside = False
    i = 0
    while i < len(text):
        ch = text[i]
        if inside and ch == "\\":
            out.append(text[i : i + 2])
            i += 2
            continue
        if ch == '"':
            if not inside:
                inside = True
            elif re.match(r'\s*(?:[}\]:]|,\s*["{\[}\]]|$)', text[i + 1 :]):
                inside = False
            else:
                out.append("\\")
        out.append(ch)
        i += 1
    return "".join(out)


def parse_answer(text: str) -> Optional[Dict]:
    first, last = text.find("{"), text.rfind("}")
    if first == -1 or last < first:
        return None
    body = text[first : last + 1]
    try:
        data = json.loads(body)
    except json.JSONDecodeError:
        try:
            data = json.loads(escape_inner_quotes(body))
        except json.JSONDecodeError:
            return None
    if not isinstance(data, dict) or "cau_tra_loi" not in data:
        return None
    data.setdefault("toi_danh", [])
    data.setdefault("dieu_luat", [])
    return fix_answer_fields(data)


def fix_answer_fields(data: Dict) -> Dict:
    """Citations the model wrote into "toi_danh" ({"luat", "dieu", ...}, 6 of
    294 answers on the FB run, each with an empty "dieu_luat") are moved to
    "dieu_luat"; any other non-text crime name is turned into text."""
    if not isinstance(data.get("toi_danh"), list):
        data["toi_danh"] = [data["toi_danh"]] if data.get("toi_danh") else []
    if not isinstance(data.get("dieu_luat"), list):
        data["dieu_luat"] = [data["dieu_luat"]] if isinstance(data.get("dieu_luat"), dict) else []
    crimes = []
    for item in data["toi_danh"]:
        if isinstance(item, dict) and item.get("dieu"):
            data["dieu_luat"].append(item)
        elif isinstance(item, str):
            crimes.append(item)
        elif item:
            crimes.append(json.dumps(item, ensure_ascii=False))
    data["toi_danh"] = crimes
    data["dieu_luat"], notes = collapse_point_lists(data["dieu_luat"])
    if notes:
        data["gop_diem"] = notes
    return data


POINT_LIST_MIN = 3
# BLHS Điều 51 / 52 (mitigating / aggravating circumstances): several points
# often apply together, so a list of them is kept
SEVERAL_POINTS_APPLY = {"51", "52"}


def collapse_point_lists(citations: List) -> Tuple[List, List[str]]:
    """Undo point lists the model writes instead of choosing a point. On the
    FB runs a "not a crime" answer listed every point of khoản 1 (up to 16
    points of one khoản), or gave each of several articles point a.
      - POINT_LIST_MIN or more points of the same khoản -> that khoản, no
        point (its quote kept only if one citation quoted the khoản itself);
      - POINT_LIST_MIN or more articles, every one cited with point a and no
        other point -> the point is dropped.
    Returns the new list and one note per change."""
    items = [c for c in citations if isinstance(c, dict)]
    key = lambda c: (str(c.get("luat") or "").strip().lower(), str(c.get("dieu") or "").strip(),
                     str(c.get("khoan") or "").strip())
    point = lambda c: str(c.get("diem") or "").strip().lower()
    groups: Dict[Tuple, List[Dict]] = {}
    for c in items:
        groups.setdefault(key(c), []).append(c)
    notes: List[str] = []
    out: List[Dict] = []
    done = set()
    for c in items:
        k = key(c)
        with_point = [x for x in groups[k] if point(x)]
        if len(with_point) < POINT_LIST_MIN or not k[2] or k[1] in SEVERAL_POINTS_APPLY:
            out.append(c)
            continue
        if k in done:
            continue
        done.add(k)
        plain = next((x for x in groups[k] if not point(x)), None)
        out.append({**c, "diem": "", "trich_dan": (plain or {}).get("trich_dan", "")})
        notes.append(f"Điều {k[1]} khoản {k[2]}: gộp {len(with_point)} điểm "
                     f"({', '.join(point(x) for x in with_point)}) thành cả khoản")
    pointed = [c for c in out if point(c)]
    articles = {(key(c)[0], key(c)[1]) for c in pointed}
    if len(articles) >= POINT_LIST_MIN and all(point(c) == "a" for c in pointed):
        out = [{**c, "diem": ""} if point(c) else c for c in out]
        notes.append(f"bỏ điểm a gán cho cả {len(articles)} điều")
    return out, notes


def select_articles_for_answer(
    candidates: List[str], judgments: Dict[str, Dict], cfg: Dict, routes: Optional[Dict[str, List[str]]] = None
) -> Tuple[List[str], bool]:
    """Choose which judged candidates are shown to QA_ANSWER_PROMPT.

    - loc_theo_judge=True: original hard filter (accepted only, or top-3 fallback).
    - loc_mem=True (default): keep all accepted articles; from rejected ones,
      drop judge_law articles with 0 matched elements when accepted is non-empty
      (removes unrelated crime noise like 'mua bán người'), and cap remaining
      rejected articles to max_rejected_in_answer.
    - loc_mem=False: keep all candidates (accepted first, then rejected).
    - rejected_by_routes=N > 0 (needs routes): keep all accepted articles and the N
      rejected ones that most routes found, the ones named in the question first.
    """
    accepted = [n for n in candidates if judgments[n]["ap_dung"]]
    fallback = not accepted
    if cfg["loc_theo_judge"]:
        return accepted or candidates[:3], fallback
    rejected = [n for n in candidates if n not in accepted]
    keep_n = int(cfg.get("rejected_by_routes") or 0)
    if keep_n > 0 and routes is not None:
        named = routes.get("neu_truc_tiep") or []
        rejected.sort(key=lambda n: (n not in named, -sum(n in found for found in routes.values())))
        return accepted + rejected[: keep_n if accepted else max(5, keep_n)], fallback
    if not cfg.get("loc_mem", True):
        return accepted + rejected, fallback
    useful = [
        n for n in rejected
        if judgments[n].get("cach") != "judge_law" or judgments[n].get("so_dung", 0) > 0
    ]
    zero_match = [n for n in rejected if n not in useful]
    cap = int(cfg.get("max_rejected_in_answer", 3))
    if accepted:
        return accepted + useful[:cap], fallback
    return (useful + zero_match)[: max(5, cap)], fallback


def _parse_ref_year_month(cfg: Dict) -> Tuple[int, int]:
    val = str(cfg.get("ngay_hien_tai") or "").strip()
    m = re.search(r"(\d{1,2})\s*[/\-]\s*((?:19|20)\d{2})", val)
    if m:
        return int(m.group(2)), int(m.group(1))
    today = datetime.date.today()
    return today.year, today.month


def answer_question(
    g: HierarGraph, question: str, generate: Generate, embed: Embed, cfg: Optional[Dict] = None,
    progress: Optional[Callable[[str, Dict], None]] = None,
    on_token: Optional[Callable[[str], None]] = None,
    on_token_reset: Optional[Callable[[], None]] = None,
    rewrite: Optional[str] = None,
) -> Dict:
    """progress(step, info), if given, is told when each step finishes (for
    the UI): "dien_dat_lai", "tim_dieu", "tham_dinh" once per candidate,
    then "tra_loi" before the answer is written. It does not change the
    result.

    rewrite: a stored Step-1 restatement (e.g. "dien_dat_lai" of an earlier
    run, scripts/answer_batch.py --rewrites-from). Step 1 is then not asked:
    every later step searches with the same text, so runs and ablations
    differ only from Step 2 on (run 2026-12-19: Step 1 was word-identical in
    only 13/106 questions between two runs, and every vector route reads it)."""
    cfg = {**DEFAULTS, **(cfg or {})}
    dev_rules = bool(cfg["dev_rules"])
    templates = prompt_templates(cfg)
    report = progress or (lambda step, info: None)
    date_note = _current_date_note(cfg)
    rewrite_source = "co_dinh" if rewrite is not None else ("llm" if cfg["dien_dat_lai"] else "")
    if rewrite is None:
        rewrite = rewrite_question(question, generate, date_note, templates["rewrite"]) if cfg["dien_dat_lai"] else ""
    actor_decomp = decompose_case_actors(question, generate) if cfg.get("use_actor_decomposition") else {
        "da_chu_the": False, "cac_chu_the": [], "van_de_phan_chung": []
    }
    is_multi_actor = bool(actor_decomp.get("da_chu_the"))
    actor_summary = format_actor_matrix(actor_decomp)
    report("dien_dat_lai", {
        "text": rewrite,
        "actors": [a["chu_the"] for a in (actor_decomp.get("cac_chu_the") or [])] if is_multi_actor else [],
    })
    description = ""
    if cfg["dung_an"]:  # features only serve the case routes
        features = parse_features(generate(build_prompt(question)))
        features = sanitize_features(features) if features else None
        description = concat_feature_description(features) if features else ""
    query_vec = embed(description or question)

    retrieval = retrieve_candidates(
        g, question, query_vec, generate, embed, cfg, description, rewrite, actor_decomp=actor_decomp
    )
    report("tim_dieu", {"ung_vien": [law_label(g, n) for n in retrieval["ung_vien"]]})
    judgments = {}
    workers = max(1, int(cfg.get("parallel_workers", 1)))
    judge_fast = bool(cfg.get("judge_fast", False))
    ung_vien = retrieval["ung_vien"]
    if judge_fast and len(ung_vien) > 1:
        judgments.update(batch_screen_candidates(g, ung_vien, question, generate))
        for i, n in enumerate(ung_vien, 1):
            report("tham_dinh", {"xong": i, "tong": len(ung_vien), "dieu": law_label(g, n),
                                 "ap_dung": judgments[n]["ap_dung"]})
    elif workers > 1 and len(ung_vien) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(ung_vien))) as pool:
            fmap = {
                pool.submit(judge_candidate, g, n, question, generate, cfg["judge_mode"], cfg["judge_chua_ro"], judge_fast): n
                for n in ung_vien
            }
            done_n = 0
            for fut in as_completed(fmap):
                n = fmap[fut]
                judgments[n] = fut.result()
                done_n += 1
                report("tham_dinh", {"xong": done_n, "tong": len(ung_vien), "dieu": law_label(g, n),
                                     "ap_dung": judgments[n]["ap_dung"]})
    else:
        for i, n in enumerate(ung_vien, 1):
            judgments[n] = judge_candidate(g, n, question, generate, cfg["judge_mode"], cfg["judge_chua_ro"], judge_fast)
            report("tham_dinh", {"xong": i, "tong": len(ung_vien), "dieu": law_label(g, n),
                                 "ap_dung": judgments[n]["ap_dung"]})
    select_cfg = (
        {**cfg, "max_rejected_in_answer": max(int(cfg.get("max_rejected_in_answer", 3)), 6)}
        if is_multi_actor
        else cfg
    )
    used, fallback = select_articles_for_answer(retrieval["ung_vien"], judgments, select_cfg, retrieval["tuyen"])
    if cfg["xep_theo_do_chac"]:
        used = order_by_confidence(used, judgments, retrieval["tuyen"])

    # ---- Module 1 & 2: PPR + PoG/Self-RAG Adaptive 2nd-Hop Graph Explorer ----
    hop2_trace = None
    if cfg.get("use_adaptive_hop2") or cfg.get("use_ppr_links"):
        _, q_vec_for_hop2 = _fused_query_vec(question, rewrite, embed)
        hop2_max = max(int(cfg.get("hop2_max_added", 4)), 6) if is_multi_actor else int(cfg.get("hop2_max_added", 4))
        hop2_trace = run_adaptive_hop2(
            g,
            question,
            current_laws=used,
            all_candidates=retrieval["ung_vien"],
            generate=generate if (cfg.get("use_adaptive_hop2") and cfg.get("hop2_llm_critic", True)) else None,
            embed=embed,
            query_vec=q_vec_for_hop2,
            use_ppr=bool(cfg.get("use_ppr_links")),
            use_llm_critic=bool(cfg.get("use_adaptive_hop2") and cfg.get("hop2_llm_critic", True)),
            max_added=hop2_max,
            law_label_fn=law_label,
            actor_summary=actor_summary,
            max_tool_calls=4 if is_multi_actor else 2,
            dev_rules=dev_rules,
        )
        if cfg.get("chapter_scope"):
            scope_text = f"{question} {rewrite}".strip()
            kept = [(n, why) for n, why in zip(hop2_trace["added"], hop2_trace.get("reasons") or [""] * len(hop2_trace["added"]))
                    if not out_of_scope(g.node(n), scope_text)]
            hop2_trace = {**hop2_trace, "added": [n for n, _ in kept], "reasons": [w for _, w in kept]}
        to_judge = [nid for nid in hop2_trace["added"] if nid not in judgments]
        if judge_fast and to_judge:
            judgments.update({nid: {"cach": "don_gian", "ap_dung": True} for nid in to_judge})
        elif workers > 1 and len(to_judge) > 1:
            with ThreadPoolExecutor(max_workers=min(workers, len(to_judge))) as pool:
                fmap = {
                    pool.submit(judge_candidate, g, nid, question, generate, cfg["judge_mode"], cfg["judge_chua_ro"], judge_fast): nid
                    for nid in to_judge
                }
                for fut in as_completed(fmap):
                    judgments[fmap[fut]] = fut.result()
        else:
            for nid in to_judge:
                judgments[nid] = judge_candidate(g, nid, question, generate, cfg["judge_mode"], cfg["judge_chua_ro"], judge_fast)
        for nid in hop2_trace["added"]:
            if nid not in used:
                used.append(nid)
        hop2_trace = {
            **hop2_trace,
            "added": [law_label(g, n) for n in hop2_trace["added"]],
        }
        report("hop2", {"added": hop2_trace["added"], "reasons": hop2_trace.get("reasons") or []})

    if cfg.get("sentencing_articles") and asks_sentence(question):
        used += [n for n in (lookup_article(g, "BLHS", a) for a in SENTENCING_ARTICLES) if n and n not in used]

    # ---- Symbolic inference engine (thesis proposal §5, steps 3-4) ----
    engine_out, engine_text = None, ""
    if cfg.get("l4l_engine"):
        # only crime articles the judge_law step accepted (run C ran on any shown article)
        accepted = [n for n in used if (judgments.get(n) or {}).get("ap_dung")]
        entries = crime_entries_from(g, accepted)
        if entries:
            ry, rm = _parse_ref_year_month(cfg)
            engine_out = run_l4l(g, question, entries, (ry, rm), str(cfg.get("ngay_hien_tai") or f"tháng {rm}/{ry}"),
                                 generate)
            if engine_out is not None:
                engine_out["dieu_xet"] = entries
                engine_out["che_do"] = "l4l"
                engine_text = render_l4l(engine_out)
                if engine_text:
                    for label in engine_out.get("sources") or []:
                        m = re.match(r"BLHS Điều (\d+[a-zđ]?)$", label)
                        node = f"law:{m.group(1)}" if m else None
                        if node and node not in used:
                            try:
                                g.node(node)
                            except Exception:
                                continue
                            used.append(node)
                report("symbolic", {"facts": [f["du_kien"] for f in engine_out["facts"]],
                                    "steps": len(engine_out["steps"]), "missing": engine_out["missing"]})
    elif cfg.get("symbolic_engine"):
        entries = crime_entries_from(g, used)
        if entries:
            ry, rm = _parse_ref_year_month(cfg)
            facts = extract_facts(g, question, entries, str(cfg.get("ngay_hien_tai") or f"tháng {rm}/{ry}"), generate)
            engine_out = run_engine(g, facts, entries, (ry, rm))
            engine_out["du_kien_trich"] = {k: v for k, v in facts.items() if not k.startswith("_")}
            engine_out["json_loi"] = facts.get("_json_loi")
            engine_out["dieu_xet"] = entries
            engine_text = render_proof(engine_out)
            if engine_text:
                # The general-part articles the proof rests on are shown with the
                # other laws, so the answer can cite them.
                for label in engine_out.get("sources") or []:
                    m = re.match(r"BLHS Điều (\d+[a-zđ]?)$", label)
                    node = f"law:{m.group(1)}" if m else None
                    if node and node not in used:
                        try:
                            g.node(node)
                        except Exception:
                            continue
                        used.append(node)
            report("symbolic", {"facts": [f["du_kien"] for f in engine_out["facts"]], "steps": len(engine_out["steps"]),
                                "missing": engine_out["missing"]})

    # Keep total rendered prompt comfortably inside Ollama's context window
    # without silent truncation when many statutes reach Step 6.
    render_cfg = _render_cfg_for(cfg, len(used))
    shown = {law_label(g, n): g.node(n)["description"][: render_cfg["law_text_chars"]] for n in used}
    laws_rendered = render_laws_for_answer(g, used, render_cfg, judgments, embed(question), embed)

    # ---- Module 3A: Deterministic Symbolic Pre-Calculator ----
    symbolic_brief = None
    # The whole symbolic module was written from errors on the development
    # questions (each calculator fires on one or two of them), so it only runs
    # with dev_rules.
    use_symbolic = bool(cfg.get("use_symbolic")) and dev_rules
    if use_symbolic:
        ry, rm = _parse_ref_year_month(cfg)
        symbolic_brief = build_symbolic_brief(question, shown, ref_year=ry, ref_month=rm)
        report("symbolic", {"facts": symbolic_brief["facts"]})

    # ---- Consultation element sheet (JurisMA Element Agent) ----
    consult_el, consult_text = None, ""
    if cfg.get("consult_elements"):
        consult_el = extract_elements(question, generate)
        consult_text = render_elements(consult_el)

    # ---- Module 3B: Structured IRAC Syllogism Prompt (or baseline QA_ANSWER_PROMPT) ----
    def _build_answer_prompt(rendered_laws: str) -> str:
        if cfg.get("use_irac_syllogism"):
            return build_irac_prompt(
                question,
                rendered_laws,
                date_note=date_note,
                symbolic_text="\n\n".join(x for x in ((symbolic_brief or {}).get("text", ""), engine_text, consult_text) if x),
                actor_summary=actor_summary,
                base_template=templates["answer"],
                dev_rules=dev_rules,
                article_notes=bool(cfg.get("article_notes")),
            )
        sym_prefix = "".join(f"{x}\n\n" for x in ((symbolic_brief or {}).get("text", ""), engine_text, consult_text) if x)
        act_prefix = f"{actor_summary}\n\n" if actor_summary else ""
        return f"{date_note}\n\n{sym_prefix}{act_prefix}" + templates["answer"].format(
            question=question, laws=rendered_laws
        )

    prompt = _build_answer_prompt(laws_rendered)

    use_think = bool(cfg.get("answer_think", False))
    ans_tokens = cfg["answer_think_max_tokens"] if use_think else cfg["answer_max_tokens"]
    if cfg.get("use_irac_syllogism") and not use_think and not cfg.get("judge_fast"):
        ans_tokens = max(ans_tokens, 4096 if is_multi_actor or cfg.get("article_notes") else 3072)

    # ---- Module 4A: Tier-1 Deterministic Legal Guard ----
    extra_issues_fn = None
    if cfg.get("use_legal_verifier"):
        extra_issues_fn = lambda ans: deterministic_legal_issues(question, ans, shown, symbolic_brief, dev_rules=dev_rules,
                                                               crime_name_check=bool(cfg.get("crime_name_check")))

    report("tra_loi", {"so_dieu": len(used)})
    raw, answer, retried = answer_with_retry(
        prompt,
        generate,
        cfg["min_answer_words"],
        ans_tokens,
        think=True if use_think else None,
        shown_laws=shown,
        verify_citations=bool(cfg.get("tu_sua_loi_trich_dan", False)),
        extra_issues_fn=extra_issues_fn,
        on_token=on_token,
        on_token_reset=on_token_reset,
    )

    # ---- Draft-driven law search + one rewrite (JurisMA Manager/LawSearch, one round) ----
    law_search_trace = None
    if cfg.get("draft_law_search") and answer is not None:
        plan = plan_law_search(question, consult_text, list(shown.keys()), str(answer.get("cau_tra_loi") or ""), generate)
        scope_text_ls = f"{question} {rewrite}".strip()

        def _keep_ls(n: str, code: Optional[str]) -> bool:
            d = g.node(n)
            if code and d.get("bo_luat", "BLHS") != code:
                return False
            return not (cfg.get("chapter_scope") and out_of_scope(d, scope_text_ls))

        added_ls: List[str] = []
        for need in plan["can_them"]:
            cands: List[str] = []
            if need["dieu"]:
                nid = lookup_article(g, need["van_ban"] or "BLHS", need["dieu"])
                if nid and _keep_ls(nid, None):
                    cands.append(nid)
            if need["noi_dung"] and not cands:
                qv = _unit(embed(need["noi_dung"]))
                cands += search_all_titles(g, need["noi_dung"], qv, embed, 1, lambda n, c=need["van_ban"]: _keep_ls(n, c))
                cands += [n for n, _ in g.search(qv, "Law", top_k=10) if _keep_ls(n, need["van_ban"])][:1]
            for nid in cands:
                if nid not in used and nid not in added_ls and len(added_ls) < 4:
                    added_ls.append(nid)
        law_search_trace = {"can_them": plan["can_them"], "json_loi": plan["_json_loi"],
                            "added": [law_label(g, n) for n in added_ls], "revised": False}
        if added_ls:
            draft_text = str(answer.get("cau_tra_loi") or "")
            for nid in added_ls:
                used.append(nid)
                judgments.setdefault(nid, {"cach": "don_gian", "ap_dung": True})
            render_cfg = _render_cfg_for(cfg, len(used))
            shown = {law_label(g, n): g.node(n)["description"][: render_cfg["law_text_chars"]] for n in used}
            laws_rendered = render_laws_for_answer(g, used, render_cfg, judgments, embed(question), embed)
            prompt = _build_answer_prompt(laws_rendered)
            rev_prompt = prompt + CONSULT_REVISE_NOTE.format(
                added=", ".join(law_label(g, n) for n in added_ls), draft=draft_text)
            raw2, ans2, _ = answer_with_retry(
                rev_prompt, generate, cfg["min_answer_words"], ans_tokens,
                think=True if use_think else None, shown_laws=shown,
                verify_citations=bool(cfg.get("tu_sua_loi_trich_dan", False)), extra_issues_fn=extra_issues_fn,
            )
            if ans2 is not None and not _answer_has_cjk(ans2):
                raw, answer = raw2, ans2
                law_search_trace["revised"] = True

    # ---- Module 4B: Tier-2 Conditional Factored CoVe Critic (ACL 2024) ----
    cove_trace = None
    if cfg.get("use_cove_verifier") and answer is not None:
        t1_after = (deterministic_legal_issues(question, answer, shown, symbolic_brief, dev_rules=dev_rules, crime_name_check=bool(cfg.get("crime_name_check")))
                    if cfg.get("use_legal_verifier") else [])
        report("cove", {"status": "running", "tier1_count": len(t1_after)})
        if cfg.get("cove_only_on_flags") and not t1_after and not is_multi_actor:
            cove_trace = {"triggered": False, "revised": False, "reasons": [], "questions": [], "extra_issues": [], "missing_articles": []}
        else:
            cove_trace = run_factored_cove(
                question,
                answer,
                shown,
                generate,
                symbolic_brief=symbolic_brief,
                tier1_issues=t1_after,
                actor_summary=actor_summary,
                dev_rules=dev_rules,
            )
        # Open-Retrieval CoVe Escape Hatch: if CoVe spotted a missing statute
        # (e.g. "BLHS:170" or bare "17"), pull it from HierarGraph before regenerating.
        cove_added_labels: List[str] = []
        for spec in cove_trace.get("missing_articles") or []:
            s_spec = str(spec).strip()
            m_spec = re.match(r"^(?:([A-Za-z0-9]+)\s*[:\s]\s*)?(?:Điều\s*)?(\d+[a-z]?)$", s_spec, re.I)
            if not m_spec:
                continue
            code = (m_spec.group(1) or "BLHS").upper()
            nid = lookup_article(g, code, m_spec.group(2).lower())
            if nid and cfg.get("chapter_scope") and out_of_scope(g.node(nid), f"{question} {rewrite}"):
                continue
            if nid and nid not in used:
                used.append(nid)
                judgments.setdefault(nid, {"cach": "don_gian", "ap_dung": True})
                shown[law_label(g, nid)] = g.node(nid)["description"][: render_cfg["law_text_chars"]]
                cove_added_labels.append(law_label(g, nid))
        if cove_added_labels:
            cove_trace["open_retrieved"] = cove_added_labels
            render_cfg = _render_cfg_for(cfg, len(used))
            shown = {law_label(g, n): g.node(n)["description"][: render_cfg["law_text_chars"]] for n in used}
            if use_symbolic:
                ry, rm = _parse_ref_year_month(cfg)
                symbolic_brief = build_symbolic_brief(question, shown, ref_year=ry, ref_month=rm)
            if cfg.get("use_legal_verifier"):
                t1_after = deterministic_legal_issues(question, answer, shown, symbolic_brief, dev_rules=dev_rules, crime_name_check=bool(cfg.get("crime_name_check")))
            laws_rendered = render_laws_for_answer(g, used, render_cfg, judgments, embed(question), embed)
            prompt = _build_answer_prompt(laws_rendered)

        cove_issues = list(t1_after) + [x for x in cove_trace.get("extra_issues", []) if x not in t1_after]
        if cove_added_labels and not cove_issues:
            cove_issues.append(
                f"Đã bổ sung điều luật còn thiếu ({', '.join(cove_added_labels)}); hãy đối chiếu và cập nhật lại câu trả lời chính xác."
            )
        if cove_issues:
            bullet_list = "\n".join(f"- {it}" for it in cove_issues)
            fix_prompt = prompt + QA_ANSWER_FIX_NOTE.format(issues=bullet_list)
            if on_token_reset is not None:
                on_token_reset()
            rev_streamer = _JsonStringFieldStreamer(on_token) if on_token is not None else None
            raw_rev = _call_generate(
                generate,
                fix_prompt,
                max_tokens=ans_tokens,
                think=True if use_think else None,
                on_chunk=rev_streamer.feed if rev_streamer is not None else None,
            )
            ans_rev = parse_answer(raw_rev)
            accepted_rev = False
            if ans_rev is not None:
                if not _answer_has_cjk(ans_rev):
                    if cfg.get("use_legal_verifier"):
                        t1_rev = deterministic_legal_issues(question, ans_rev, shown, symbolic_brief, dev_rules=dev_rules, crime_name_check=bool(cfg.get("crime_name_check")))
                        accepted_rev = len(t1_rev) <= len(t1_after)
                    else:
                        accepted_rev = True
            if accepted_rev:
                raw, answer, retried = raw_rev, ans_rev, True
                cove_trace["revised"] = True
            else:
                cove_trace["revised"] = False
                if on_token_reset is not None and on_token is not None:
                    on_token_reset()
                    on_token(str((answer or {}).get("cau_tra_loi") or ""))
        report("cove", {
            "status": "done",
            "triggered": bool(cove_trace.get("triggered")),
            "revised": bool(cove_trace.get("revised")),
            "n_questions": len(cove_trace.get("questions") or []),
        })

    judge_by_label = {law_label(g, n): v for n, v in judgments.items()}
    query_graph = build_query_graph(
        question, consult_el,
        law_rows({law_label(g, n): n for n in used}, judge_by_label, (answer or {}).get("dieu_luat")))

    out = {
        "dien_dat_lai": rewrite,
        "dien_dat_lai_nguon": rewrite_source,
        "suy_luan_ky_hieu": ({**engine_out, "lo_trinh": proof_tree(engine_out), "da_dua_vao_prompt": bool(engine_text)}
                             if engine_out is not None else None),
        "dev_rules": dev_rules,
        "phieu_yeu_to": consult_el,
        "do_thi_truy_van": query_graph,
        "tim_luat_theo_nhap": law_search_trace,
        "dac_trung": description,
        "truy_xuat": {**retrieval, "ung_vien": [law_label(g, n) for n in retrieval["ung_vien"]],
                      "tuyen": {k: [law_label(g, n) for n in v] for k, v in retrieval["tuyen"].items()}},
        "judge": judge_by_label,
        "dieu_dung_de_tra_loi": [law_label(g, n) for n in used],
        "khong_dieu_nao_duoc_chap_nhan": fallback,
        "tra_loi": answer or {"cau_tra_loi": "", "toi_danh": [], "dieu_luat": []},
        "tra_loi_loi": answer is None,
        "tra_loi_tho": raw if answer is None else None,
        "hoi_lai_vi_ngan": retried,
        "kiem_tra_trich_dan": check_citations((answer or {}).get("dieu_luat", []), shown),
        "nhac_ma_khong_trich": mentioned_not_cited(answer or {}),
    }
    if is_multi_actor:
        out["phan_ra_chu_the"] = actor_decomp
    if hop2_trace is not None:
        out["hop2"] = hop2_trace
    if symbolic_brief is not None:
        out["kiem_chung_so_lieu"] = symbolic_brief["facts"]
    if cove_trace is not None:
        out["cove_verifier"] = cove_trace
    return out


def order_by_confidence(laws: List[str], judgments: Dict[str, Dict], routes: Dict[str, List[str]]) -> List[str]:
    """Accepted by judge first, then by how many routes found the article;
    ties keep the given order."""
    n_routes = {n: sum(n in found for found in routes.values()) for n in laws}
    rank = {n: i for i, n in enumerate(laws)}
    return sorted(laws, key=lambda n: (not judgments.get(n, {}).get("ap_dung"), -n_routes[n], rank[n]))


def answer_with_retry(
    prompt: str,
    generate: Generate,
    min_words: int,
    max_tokens: int = 1024,
    *,
    think: Optional[bool] = None,
    shown_laws: Optional[Dict[str, str]] = None,
    verify_citations: bool = False,
    extra_issues_fn: Optional[Callable[[Optional[Dict]], List[str]]] = None,
    on_token: Optional[Callable[[str], None]] = None,
    on_token_reset: Optional[Callable[[], None]] = None,
):
    """(raw, parsed answer, retried). Retries once if the answer is too short,
    unparseable, or (when verify_citations=True / extra_issues_fn is set) has
    citation or deterministic legal consistency issues."""
    def _collect_issues(ans: Optional[Dict]) -> List[str]:
        if extra_issues_fn is not None:
            return extra_issues_fn(ans)
        if verify_citations and shown_laws is not None:
            return answer_issues(ans, shown_laws)
        return []

    streamer1 = _JsonStringFieldStreamer(on_token) if on_token is not None else None
    raw = _call_generate(
        generate,
        prompt,
        max_tokens=max_tokens,
        think=think,
        on_chunk=streamer1.feed if streamer1 is not None else None,
    )
    answer = parse_answer(raw)
    n = len((answer or {}).get("cau_tra_loi", "").split())
    too_short = bool(min_words and n < min_words)
    issues = _collect_issues(answer)
    if not too_short and not issues and answer is not None:
        return raw, answer, False

    notes = []
    if too_short:
        notes.append(QA_ANSWER_TOO_SHORT_NOTE.format(n=n))
    if issues:
        bullet_list = "\n".join(f"- {it}" for it in issues)
        notes.append(QA_ANSWER_FIX_NOTE.format(issues=bullet_list))
    if not notes:
        notes.append(QA_ANSWER_FIX_NOTE.format(issues="- Đầu ra không đúng định dạng JSON hợp lệ."))

    if on_token_reset is not None:
        on_token_reset()
    streamer2 = _JsonStringFieldStreamer(on_token) if on_token is not None else None
    raw2 = _call_generate(
        generate,
        prompt + "".join(notes),
        max_tokens=max_tokens,
        think=think,
        on_chunk=streamer2.feed if streamer2 is not None else None,
    )
    answer2 = parse_answer(raw2)
    if answer2 is None:
        return raw, answer, True
    if answer is None:
        return raw2, answer2, True
    issues2 = _collect_issues(answer2)
    n2 = len(answer2.get("cau_tra_loi", "").split())
    if len(issues2) < len(issues) or (len(issues2) == len(issues) and n2 > n):
        return raw2, answer2, True
    return raw, answer, True


def answer_without_graph(question: str, generate: Generate) -> Dict:
    """Baseline: the LLM answers from its own knowledge, same JSON format,
    so the same scoring applies."""
    raw, answer, _ = answer_with_retry(QA_ANSWER_NO_DOCS_PROMPT.format(question=question), generate, DEFAULTS["min_answer_words"])
    return {
        "truy_xuat": {"ung_vien": []},
        "dieu_dung_de_tra_loi": [],
        "tra_loi": answer or {"cau_tra_loi": "", "toi_danh": [], "dieu_luat": []},
        "tra_loi_loi": answer is None,
        "tra_loi_tho": raw if answer is None else None,
    }
