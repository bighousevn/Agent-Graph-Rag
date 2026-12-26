"""Weighted IRAC accuracy (the thesis proposal's metric).

Each answer is graded on the four IRAC parts, as in the per-part analysis of
Kang et al. (Findings of EMNLP 2023): Issue (đúng vấn đề pháp lý), Rule (đúng
điều/khoản áp dụng), Application (áp dụng đúng vào tình tiết), Conclusion (kết
luận đúng). A part scores 1 (đúng), 0.5 (đúng một phần) or 0 (sai). The
weighted score of an answer is sum(w_part * score_part); the default weights
(I 0.2, R 0.3, A 0.3, C 0.2) are this project's choice, not taken from a paper.

    # make a grading sheet from an answer file
    .venv/bin/python scripts/irac_score.py template outputs/answers_X.json outputs/cham_irac_X.xlsx
    # score a filled sheet
    .venv/bin/python scripts/irac_score.py score outputs/cham_irac_X.xlsx [--weights 0.2,0.3,0.3,0.2]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

PARTS = ("I", "R", "A", "C")
DEFAULT_WEIGHTS = (0.2, 0.3, 0.3, 0.2)
_WORDS = {"đúng": 1.0, "dung": 1.0, "ok": 1.0, "1": 1.0, "một phần": 0.5, "mot phan": 0.5, "0.5": 0.5,
          "cần hỏi": 0.5, "sai": 0.0, "not": 0.0, "0": 0.0}


def part_score(v) -> Optional[float]:
    if v is None or str(v).strip() == "":
        return None
    if isinstance(v, (int, float)):
        return float(v) if float(v) in (0.0, 0.5, 1.0) else None
    return _WORDS.get(str(v).strip().lower())


def weighted(scores: Sequence[Optional[float]], weights: Sequence[float] = DEFAULT_WEIGHTS) -> Optional[float]:
    if any(s is None for s in scores):
        return None
    return sum(w * s for w, s in zip(weights, scores)) / sum(weights)


def wilson(k: float, n: int, z: float = 1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def summarize(rows: List[Dict], weights: Sequence[float] = DEFAULT_WEIGHTS) -> Dict:
    graded = []
    for r in rows:
        sc = [part_score(r.get(p)) for p in PARTS]
        w = weighted(sc, weights)
        if w is not None:
            graded.append((sc, w))
    n = len(graded)
    if not n:
        return {"n": 0}
    mean = sum(w for _, w in graded) / n
    per_part = {p: sum(sc[i] for sc, _ in graded) / n for i, p in enumerate(PARTS)}
    full = sum(1 for _, w in graded if w >= 0.999)
    return {"n": n, "weighted_irac_accuracy": mean, "per_part": per_part,
            "all_four_correct": full, "all_four_correct_ci95": wilson(full, n), "weights": list(weights)}


def make_template(answers_path: str, out_path: str) -> None:
    import openpyxl
    from vn_legal_graph.qa.batch import _cite

    data = json.load(open(answers_path, encoding="utf-8"))
    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Chấm IRAC"
    ws.append(["STT", "id", "Câu hỏi", "Vấn đề (model)", "Trích dẫn", "Câu trả lời", *PARTS, "Ghi chú"])
    for i, r in enumerate(data, 1):
        ans = r.get("tra_loi") or {}
        irac = ans.get("suy_luan_irac") or {}
        cites = "; ".join(_cite(c) for c in ans.get("dieu_luat") or [] if isinstance(c, dict))
        ws.append([i, r.get("id"), r.get("cau_hoi"), irac.get("van_de", "") if isinstance(irac, dict) else "",
                   cites, ans.get("cau_tra_loi", ""), "", "", "", "", ""])
    wb.save(out_path)
    print(f"{len(data)} câu -> {out_path} (điền 1 / 0.5 / 0 hoặc đúng / một phần / sai vào cột I, R, A, C)")


def read_sheet(path: str) -> List[Dict]:
    import openpyxl

    ws = openpyxl.load_workbook(path, data_only=True).worksheets[0]
    head = [c.value for c in ws[1]]
    return [dict(zip(head, row)) for row in ws.iter_rows(min_row=2, values_only=True) if any(row)]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("template")
    t.add_argument("answers")
    t.add_argument("out")
    s = sub.add_parser("score")
    s.add_argument("sheet")
    s.add_argument("--weights", default=",".join(map(str, DEFAULT_WEIGHTS)))
    args = ap.parse_args()
    if args.cmd == "template":
        make_template(args.answers, args.out)
        return
    weights = tuple(float(x) for x in args.weights.split(","))
    res = summarize(read_sheet(args.sheet), weights)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
