"""Baseline: plain RAG. BM25 over the text of every article, the top articles
go into the same answer prompt as the main system, one answer.

What it leaves out is what the comparison measures: the graph (cases, links,
second hop, guidance attached to articles), the rewrite of the question, the
judge_law filter, L4L, the element sheet and the checks after the answer.

K1, B and TOP_K were set before any score was seen: the usual BM25 defaults,
and TOP_K close to the number of articles the main system shows (median 9-11).
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from ..graph.graph_db import HierarGraph
from .citations import check_citations
from .pipeline import (DEFAULTS, Generate, _current_date_note, _render_cfg_for, answer_with_retry, law_label,
                       prompt_templates)

K1 = 1.5
B = 0.75
TOP_K = 10


def tokens(text: str) -> List[str]:
    return re.findall(r"\w+", unicodedata.normalize("NFC", text or "").lower())


class LawIndex:
    """BM25 (Robertson/Lucene idf, always positive) over the Law nodes."""

    def __init__(self, g: HierarGraph):
        self.g = g
        self.ids = g.nodes_of("Law")
        self.postings: Dict[str, List[Tuple[int, int]]] = defaultdict(list)
        self.length = []
        for i, n in enumerate(self.ids):
            words = tokens(g.node(n)["description"])
            self.length.append(len(words))
            for w, tf in Counter(words).items():
                self.postings[w].append((i, tf))
        self.mean = sum(self.length) / max(1, len(self.length))

    def search(self, query: str, top_k: int = TOP_K) -> List[Tuple[str, float]]:
        score: Dict[int, float] = defaultdict(float)
        for w, qtf in Counter(tokens(query)).items():
            found = self.postings.get(w, ())
            idf = math.log(1 + (len(self.ids) - len(found) + 0.5) / (len(found) + 0.5))
            for i, tf in found:
                score[i] += qtf * idf * tf * (K1 + 1) / (tf + K1 * (1 - B + B * self.length[i] / self.mean))
        best = sorted(score.items(), key=lambda x: (-x[1], self.ids[x[0]]))[:top_k]
        return [(self.ids[i], s) for i, s in best]


def answer_with_bm25(index: LawIndex, question: str, generate: Generate, cfg: Optional[Dict] = None) -> Dict:
    """Same output fields as answer_question, so the same scoring applies."""
    cfg = {**DEFAULTS, **(cfg or {})}
    g = index.g
    hits = index.search(question)
    laws = [n for n, _ in hits]
    chars = _render_cfg_for(cfg, len(laws))["law_text_chars"]
    shown = {law_label(g, n): g.node(n)["description"][:chars] for n in laws}
    prompt = f"{_current_date_note(cfg)}\n\n" + prompt_templates(cfg)["answer"].format(
        question=question, laws="\n\n".join(f"[{label}]\n{text}" for label, text in shown.items()))
    raw, answer, retried = answer_with_retry(prompt, generate, cfg["min_answer_words"], cfg["answer_max_tokens"])
    return {
        "truy_xuat": {"ung_vien": list(shown), "bm25": [[law_label(g, n), round(s, 3)] for n, s in hits]},
        "dieu_dung_de_tra_loi": list(shown),
        "tra_loi": answer or {"cau_tra_loi": "", "toi_danh": [], "dieu_luat": []},
        "tra_loi_loi": answer is None,
        "tra_loi_tho": raw if answer is None else None,
        "hoi_lai_vi_ngan": retried,
        "kiem_tra_trich_dan": check_citations((answer or {}).get("dieu_luat", []), shown),
    }
