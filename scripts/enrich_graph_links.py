"""Enrich outputs/hierargraph.pkl with Law->Law REFERS_TO and LEGAL_DEP edges.

Zero LLM calls, preserves all existing nodes, embeddings, and 34 case clusters.
"""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.graph.legal_links import enrich_legal_links


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize REFERS_TO and LEGAL_DEP edges on HierarGraph.")
    parser.add_argument("--graph", default=str(ROOT / "outputs" / "hierargraph.pkl"))
    parser.add_argument("--out", default="", help="Output path (defaults to in-place overwrite of --graph)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    g = HierarGraph.load(args.graph)
    before_clusters = len(g.nodes_of("Cluster"))
    before_edges = Counter(d.get("relation") for _, _, d in g.graph.edges(data=True))

    added = enrich_legal_links(g)
    after_clusters = len(g.nodes_of("Cluster"))
    after_edges = Counter(d.get("relation") for _, _, d in g.graph.edges(data=True))

    assert after_clusters == before_clusters, f"Cluster count changed: {before_clusters} -> {after_clusters}"
    print(f"Nodes: Law={len(g.nodes_of('Law'))}, Crime={len(g.nodes_of('Crime'))}, "
          f"Case={len(g.nodes_of('Case'))}, Cluster={after_clusters}")
    print(f"Edges before: {dict(before_edges)}")
    print(f"Edges added : {added}")
    print(f"Edges after : {dict(after_edges)}")

    if not args.dry_run:
        out_path = args.out or args.graph
        g.save(out_path)
        print(f"Saved enriched graph to {out_path}")


if __name__ == "__main__":
    main()
