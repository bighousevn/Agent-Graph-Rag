"""Enrich outputs/hierargraph.pkl with:
- Law->Law REFERS_TO and LEGAL_DEP edges,
- Static first-class Guidance nodes (with pre-computed 768-dim vectors) and INTERPRETS edges.

Zero LLM calls, preserves all existing Law/Crime/Case nodes and 34 case clusters.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vn_legal_graph.config import EmbeddingConfig
from vn_legal_graph.embedding import CachedEmbedder, embedder_from_config
from vn_legal_graph.graph.build import attach_guidance_nodes
from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.graph.legal_links import enrich_legal_links


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize REFERS_TO, LEGAL_DEP, and static Guidance nodes/INTERPRETS edges.")
    parser.add_argument("--graph", default=str(ROOT / "outputs" / "hierargraph.pkl"))
    parser.add_argument("--guidance-links", default=str(ROOT / "data" / "raw" / "guidance" / "guidance_links.json"))
    parser.add_argument("--skip-guidance", action="store_true")
    parser.add_argument("--out", default="", help="Output path (defaults to in-place overwrite of --graph)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    g = HierarGraph.load(args.graph)
    before_clusters = len(g.nodes_of("Cluster"))
    before_edges = Counter(d.get("relation") for _, _, d in g.graph.edges(data=True))

    added = enrich_legal_links(g)
    g_added = {"guidance_nodes": 0, "interprets_edges": 0}
    if not args.skip_guidance:
        gl_path = Path(args.guidance_links)
        gl_data = json.loads(gl_path.read_text(encoding="utf-8")) if gl_path.is_file() else None
        cfg = EmbeddingConfig(device="cpu")
        model_key = cfg.model_name if cfg.backend != "bge-m3" else "bge-m3"
        embedder = CachedEmbedder(embedder_from_config(cfg), model_key)
        g_added = attach_guidance_nodes(g, embedder.encode_long_text, guidance_links=gl_data)
        print(f"Guidance embedding cache: {embedder.hits} hits, {embedder.misses} new")

    after_clusters = len(g.nodes_of("Cluster"))
    after_edges = Counter(d.get("relation") for _, _, d in g.graph.edges(data=True))

    assert after_clusters == before_clusters, f"Cluster count changed: {before_clusters} -> {after_clusters}"
    print(f"Nodes: Law={len(g.nodes_of('Law'))}, Guidance={len(g.nodes_of('Guidance'))}, "
          f"Crime={len(g.nodes_of('Crime'))}, Case={len(g.nodes_of('Case'))}, Cluster={after_clusters}")
    print(f"Edges before: {dict(before_edges)}")
    print(f"Edges added : {added} | Guidance: {g_added}")
    print(f"Edges after : {dict(after_edges)}")

    if not args.dry_run:
        out_path = args.out or args.graph
        g.save(out_path)
        print(f"Saved enriched graph to {out_path}")


if __name__ == "__main__":
    main()
