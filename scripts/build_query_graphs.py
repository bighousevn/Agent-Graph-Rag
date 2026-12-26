"""Build the query graph (reasoning/query_graph.py) of every question in an
answer file, without calling an LLM. Runs made before the pipeline wrote
"do_thi_truy_van" itself get their graphs this way.

    python scripts/build_query_graphs.py outputs/answers_X.json --out outputs/query_graph_X.json [--mermaid ID]

Questions without an element sheet (runs without --consult) have no graph.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from vn_legal_graph.graph.graph_db import HierarGraph  # noqa: E402
from vn_legal_graph.qa.pipeline import law_label  # noqa: E402
from vn_legal_graph.reasoning.query_graph import build_query_graph, law_rows, problems, to_mermaid  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("answers", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--graph", type=Path, default=ROOT / "outputs" / "hierargraph.pkl")
    ap.add_argument("--mermaid", help="also print the graph of this question id as Mermaid text")
    args = ap.parse_args()

    g = HierarGraph.load(args.graph)
    ids = {law_label(g, n): n for n in g.nodes_of("Law")}
    items = json.loads(args.answers.read_text(encoding="utf-8"))
    graphs, faults, unknown = {}, [], Counter()
    for it in items:
        labels = it.get("dieu_dung_de_tra_loi") or []
        unknown.update(x for x in labels if x not in ids)
        shown = {x: ids[x] for x in labels if x in ids}
        laws = law_rows(shown, it.get("judge") or {}, (it.get("tra_loi") or {}).get("dieu_luat"))
        graph = build_query_graph(it.get("cau_hoi", ""), it.get("phieu_yeu_to"), laws)
        if graph is not None:
            graphs[str(it["id"])] = graph
            faults += [f"câu {it['id']}: {p}" for p in problems(graph)]
    args.out.write_text(json.dumps(graphs, ensure_ascii=False, indent=1), encoding="utf-8")

    nodes = Counter(n["loai"] for x in graphs.values() for n in x["nut"])
    edges = Counter(e["loai"] for x in graphs.values() for e in x["canh"])
    print(f"Có đồ thị truy vấn: {len(graphs)}/{len(items)} câu -> {args.out}")
    print("Nút:", ", ".join(f"{k} {v}" for k, v in nodes.most_common()))
    print("Cạnh:", ", ".join(f"{k} {v}" for k, v in edges.most_common()))
    if unknown:
        print("Điều luật không có trong đồ thị luật:", dict(unknown))
    print(f"Lỗi cấu trúc: {len(faults)}")
    for f in faults[:20]:
        print("  -", f)
    if args.mermaid:
        print(to_mermaid(graphs[args.mermaid]))


if __name__ == "__main__":
    main()
