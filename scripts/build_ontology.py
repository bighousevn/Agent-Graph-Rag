"""Attach the ontology layer to the graph and export it.

For every BLHS article: the khoản/điểm structure (``cau_truc``), its penalty
frames (``khung_hinh_phat``) and its amendment history from the VBHN
footnotes (``sua_doi``). Then writes
  outputs/ontology/vn_lkg_tbox.ttl     classes and properties (T-Box)
  outputs/ontology/vn_lkg_abox.ttl     instances from the graph (A-Box)
  outputs/ontology/validation_report.json   constraint findings for review

The graph is backed up before it is overwritten. Attribute values are JSON
strings, like the other list attributes of Law nodes.

    .venv/bin/python scripts/build_ontology.py [--dry-run]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vn_legal_graph.graph.graph_db import HierarGraph  # noqa: E402
from vn_legal_graph.ontology.amendments import footnote_actions, merge_actions  # noqa: E402
from vn_legal_graph.ontology.penalty import article_frames, khoan_list  # noqa: E402
from vn_legal_graph.ontology.schema import abox_turtle, tbox_turtle  # noqa: E402
from vn_legal_graph.ontology.validate import validate_graph  # noqa: E402
from vn_legal_graph.reasoning.engine import load_general_part  # noqa: E402

# Bộ luật Hình sự 100/2015/QH13 (sửa đổi theo Luật 12/2017/QH14) có hiệu lực từ
# 01/01/2018 (Nghị quyết 41/2017/QH14, footnote 2 of the VBHN).
CODE_START = {"BLHS": "2018-01-01"}
BLHS_VBHN = [f"data/raw/law/2025_135_VBHN-VPQH_BLHS_p{i}.docx" for i in range(1, 5)]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--graph", default="outputs/hierargraph.pkl")
    ap.add_argument("--processed", default="data/processed/criminal_law_vn.json")
    ap.add_argument("--out-dir", default="outputs/ontology")
    ap.add_argument("--dry-run", action="store_true", help="Report only; write nothing.")
    args = ap.parse_args()

    graph_path = Path(args.graph)
    g = HierarGraph.load(str(graph_path))
    articles = {f"{a['id']}{a.get('suffix') or ''}": a for a in json.loads(Path(args.processed).read_text(encoding="utf-8"))}
    actions = merge_actions(footnote_actions(Path(p)) for p in BLHS_VBHN if Path(p).exists())

    n_struct = n_frames = n_acts = 0
    for n in g.nodes_of("Law"):
        d = g.node(n)
        if d.get("bo_luat", "BLHS") != "BLHS":
            continue
        entry = f"{d['entry']}{d.get('suffix') or ''}"
        a = articles.get(entry)
        upd = {}
        if a:
            upd["cau_truc"] = json.dumps(khoan_list(a), ensure_ascii=False)
            frames = [f for f in article_frames(khoan_list(a)) if f["frame"]]
            upd["khung_hinh_phat"] = json.dumps(frames, ensure_ascii=False)
            n_struct += 1
            n_frames += len(frames)
        acts = actions.get(entry, [])
        upd["sua_doi"] = json.dumps(acts, ensure_ascii=False)
        n_acts += len(acts)
        if not args.dry_run:
            g.graph.nodes[n].update(upd)  # HierarGraph.node() returns a copy

    gp = load_general_part(g)
    issues = validate_graph(g, gp)
    by = Counter((i["muc_do"], i["rang_buoc"]) for i in issues)
    print(f"BLHS articles with structure: {n_struct}, penalty frames: {n_frames}, amendment actions: {n_acts}")
    print(f"General-part parameters: {len(gp.thresholds)} thresholds, {len(gp.limitation_years)} periods, "
          f"{len(gp.age_14_16_articles)} art. (Đ12), {len(gp.prep_articles)} art. (Đ14), {len(gp.entity_articles)} art. (Đ76); "
          f"problems: {gp.problems or 'none'}")
    for (sev, rule), c in sorted(by.items()):
        print(f"  [{sev}] {rule}: {c}")
    if args.dry_run:
        print("dry run: nothing written")
        return
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    backup = graph_path.with_name(graph_path.stem + ".before_ontology.pkl")
    if not backup.exists():
        shutil.copy2(graph_path, backup)
        print(f"backup: {backup} (sha {sha(backup)})")
    g.save(str(graph_path))
    (out / "vn_lkg_tbox.ttl").write_text(tbox_turtle(), encoding="utf-8")
    (out / "vn_lkg_abox.ttl").write_text(abox_turtle(g, CODE_START, gp), encoding="utf-8")
    (out / "validation_report.json").write_text(json.dumps(issues, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"graph: {graph_path} (sha {sha(graph_path)}); ontology files in {out}/")


if __name__ == "__main__":
    main()
