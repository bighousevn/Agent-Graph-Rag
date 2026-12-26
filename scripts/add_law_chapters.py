#!/usr/bin/env python3
"""Store the chapter (Chương number + title) and part (Phần) on every Law node
of outputs/hierargraph.pkl. No LLM, no embeddings: only node attributes are
added, edges and vectors are untouched. Idempotent.

    python scripts/add_law_chapters.py --dry-run
    python scripts/add_law_chapters.py            # writes a backup first

Reads data/processed/law_*_vn.json (chapter numbers) and data/raw/law/*.docx
(chapter titles); see vn_legal_graph/law/chapters.py.
"""
import argparse
import collections
import os
import shutil
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.law.chapters import attach_chapters, chapter_index
from vn_legal_graph.qa.scope import SPECIAL_SUBJECTS


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--graph", default=os.path.join(ROOT, "outputs", "hierargraph.pkl"))
    ap.add_argument("--processed-dir", default=os.path.join(ROOT, "data", "processed"))
    ap.add_argument("--raw-law-dir", default=os.path.join(ROOT, "data", "raw", "law"))
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    g = HierarGraph.load(args.graph)
    counts = attach_chapters(g, chapter_index(args.processed_dir, args.raw_law_dir))
    titled = collections.Counter(
        g.node(n).get("bo_luat", "BLHS") for n in g.nodes_of("Law") if g.node(n).get("chuong_title")
    )
    print(counts, "| with chapter title, by code:", dict(titled))
    import re

    special = collections.Counter()
    for n in g.nodes_of("Law"):
        title = str(g.node(n).get("chuong_title") or "").upper()
        for pat, _ in SPECIAL_SUBJECTS:
            if re.search(pat, title):
                special[f"{g.node(n).get('bo_luat')} Chương {g.node(n).get('chuong')}"] += 1
    print("articles in special-subject chapters:", dict(special))
    if args.dry_run:
        return
    backup = os.path.splitext(args.graph)[0] + ".before_chapters.pkl"
    if not os.path.exists(backup):
        shutil.copy(args.graph, backup)
        print("backup:", backup)
    g.save(args.graph)
    print("saved", args.graph)


if __name__ == "__main__":
    main()
