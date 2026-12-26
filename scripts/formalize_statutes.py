#!/usr/bin/env python3
"""Formalize every crime article of BLHS (L4L §2.1, reasoning/formalize.py) and
check the formulas: lint (every atom text and every number is in the law
text) and the solver self-test (each điểm, made true alone, selects its khoản).

No LLM call, no network. Writes:
    outputs/ontology/statutes_formal.json    the formal model of each article
    outputs/ontology/statutes_formal.smt2    the guards in SMT-LIB 2 (Z3 printer)
    outputs/ontology/statutes_formal_report.json

    .venv/bin/python scripts/formalize_statutes.py
    .venv/bin/python scripts/formalize_statutes.py --dry-run   # counts only, writes nothing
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
from vn_legal_graph.reasoning.engine import _PROCESSED_BLHS, _processed_articles, article_structure  # noqa: E402
from vn_legal_graph.reasoning.formalize import formalize_article, lint, selftest  # noqa: E402
from vn_legal_graph.reasoning.solver import smtlib  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--graph", default=str(ROOT / "outputs" / "hierargraph.pkl"))
    p.add_argument("--out-dir", default=str(ROOT / "outputs" / "ontology"))
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()

    g = HierarGraph.load(args.graph) if Path(args.graph).exists() else None
    entries = [e for e, a in _processed_articles(str(_PROCESSED_BLHS)).items() if a.get("title", "").startswith("Tội")]
    models, smt, report = {}, [], {"so_dieu": len(entries), "hinh_thuc_hoa": 0, "khong_co_khung_ca_nhan": [],
                                   "loi_lint": {}, "loi_tu_kiem": {}, "menh_de": 0, "dai_luong": Counter()}
    for e in entries:
        art = article_structure(g, e)
        m = formalize_article(e, art)
        if not m.get("ok"):
            report["khong_co_khung_ca_nhan"].append(e)
            continue
        report["hinh_thuc_hoa"] += 1
        report["menh_de"] += len(m["menh_de"])
        report["dai_luong"].update(q["loai"] for q in m["dai_luong"].values())
        lp, sp = lint(m, art), selftest(m)
        if lp:
            report["loi_lint"][e] = lp
        if sp:
            report["loi_tu_kiem"][e] = sp
        models[e] = m
        smt.append(f"; Điều {e}. {m['ten']}\n{smtlib(m)}")
    report["dai_luong"] = dict(report["dai_luong"])
    print(f"{report['hinh_thuc_hoa']}/{report['so_dieu']} điều tội phạm được hình thức hóa; "
          f"{report['menh_de']} mệnh đề, đại lượng {report['dai_luong']}; "
          f"lỗi lint {len(report['loi_lint'])} điều, lỗi tự kiểm {len(report['loi_tu_kiem'])} điều; "
          f"không có khung cho cá nhân: {report['khong_co_khung_ca_nhan']}")
    if args.dry_run:
        return
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "statutes_formal.json").write_text(json.dumps(models, ensure_ascii=False, indent=1), encoding="utf-8")
    (out / "statutes_formal.smt2").write_text("\n".join(smt), encoding="utf-8")
    (out / "statutes_formal_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Đã ghi {out}/statutes_formal.json, .smt2, _report.json")


if __name__ == "__main__":
    main()
