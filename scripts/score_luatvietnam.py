#!/usr/bin/env python3
"""Automatic score of answer files on the luatvietnam questions (lawyer
answers), and the paired comparison of two runs.

The gold of each question is the BLHS/BLTTHS citations of the lawyer's answer
(vn_legal_graph.qa.auto_gold.build_gold, written to
outputs/luatvietnam_187_gold.json when the question file was built). Per
question:
- dieu_recall / dieu_precision: articles (scoring.score);
- khoan_recall: share of the lawyer's (code, article, khoản) citations that
  the answer cites with the same khoản (BLHS/BLTTHS only; the gold articles
  carry no khoản, so this is read from the lawyer's citations);
- khoan_precision: share of the answer's khoản citations, on the lawyer's
  articles, that the lawyer also cites (auto_gold.khoan_precision).

    python scripts/score_luatvietnam.py outputs/answers_..._lv187_fixes.json \
        outputs/answers_..._lv187_l4l.json --xlsx outputs/cham_lv187.xlsx
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from vn_legal_graph.qa.auto_gold import khoan_precision  # noqa: E402
from vn_legal_graph.qa.pipeline import parse_answer  # noqa: E402
from vn_legal_graph.qa.scoring import SCORED_CODES, norm_citation, score  # noqa: E402

METRICS = ("dieu_recall", "dieu_precision", "khoan_recall", "khoan_precision")


def khoan_recall(pred: Dict, gold: Dict) -> Optional[float]:
    lawyer = {(c["luat"], c["dieu"], c["khoan"]) for c in map(norm_citation, gold.get("trich_dan_luat_su", []))
              if c["khoan"] and c["luat"] in SCORED_CODES}
    if not lawyer:
        return None
    got = {(c["luat"], c["dieu"], c["khoan"]) for c in map(norm_citation, pred.get("dieu_luat", []))}
    return len(lawyer & got) / len(lawyer)


def score_answers(answers: Sequence[Dict], gold: Dict[str, Dict]) -> Dict[str, Dict]:
    """id -> metrics (None where a metric does not apply to the question)."""
    out = {}
    for r in answers:
        qid = str(r["id"])
        if qid not in gold:
            continue
        ans = r.get("tra_loi") or {}
        repaired = parse_answer(r["tra_loi_tho"]) if r.get("tra_loi_loi") and r.get("tra_loi_tho") else None
        if repaired is not None:  # a reply an older parser could not read; same rule for every system
            ans = repaired
        pred = {"dieu_luat": [c for c in ans.get("dieu_luat") or [] if isinstance(c, dict)],
                "toi_danh": ans.get("toi_danh") or [], "cau_tra_loi": ans.get("cau_tra_loi") or ""}
        s = score(pred, gold[qid])
        out[qid] = {"dieu_recall": s["dieu_recall"], "dieu_precision": s["dieu_precision"],
                    "khoan_recall": khoan_recall(pred, gold[qid]), "khoan_precision": khoan_precision(pred, gold[qid]),
                    "loi": (bool(r.get("tra_loi_loi")) and repaired is None) or not pred["cau_tra_loi"]}
    return out


def summary(scores: Dict[str, Dict]) -> Dict[str, Dict]:
    res = {}
    for m in METRICS:
        vals = [s[m] for s in scores.values() if s[m] is not None]
        res[m] = {"trung_binh": sum(vals) / len(vals) if vals else None, "so_cau": len(vals)}
    res["loi"] = {"so_cau": sum(s["loi"] for s in scores.values())}
    return res


def sign_test(wins: int, losses: int) -> float:
    """Two-sided exact sign test (ties left out)."""
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a: Dict[str, Dict], b: Dict[str, Dict]) -> Dict[str, Dict]:
    res = {}
    for m in METRICS:
        both = [(a[q][m], b[q][m]) for q in a if q in b and a[q][m] is not None and b[q][m] is not None]
        win = sum(y > x for x, y in both)
        loss = sum(y < x for x, y in both)
        res[m] = {"so_cau": len(both), "b_hon": win, "a_hon": loss, "p": sign_test(win, loss)}
    return res


def _cites(r: Optional[Dict]) -> str:
    out = []
    for c in ((r or {}).get("tra_loi") or {}).get("dieu_luat") or []:
        if isinstance(c, dict):
            out.append(" ".join(x for x in (f"điểm {c['diem']}" if c.get("diem") else "",
                                            f"khoản {c['khoan']}" if c.get("khoan") else "",
                                            f"Điều {c.get('dieu')} {c.get('luat', '')}") if x))
    return "; ".join(out)


def write_xlsx(path: str, files: Sequence[str], runs: Sequence[Dict[str, Dict]], scores: Sequence[Dict[str, Dict]],
               gold: Dict[str, Dict]) -> None:
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Từng câu"
    names = [Path(f).stem.split("_")[-1] for f in files]
    head = ["Mã câu", "Câu hỏi", "Luật sư trích"]
    for n in names:
        head += [f"{n}: trích", f"{n}: câu trả lời"] + [f"{n}: {m}" for m in METRICS]
    head.append("Câu trả lời khác nhau")
    ws.append(head)
    for qid, g in gold.items():
        rows = [run.get(qid) for run in runs]
        line = [qid, (rows[0] or {}).get("cau_hoi", "")[:1500] if rows[0] else "",
                "; ".join(f"{c.get('diem') and 'điểm ' + c['diem'] + ' ' or ''}{c.get('khoan') and 'khoản ' + c['khoan'] + ' ' or ''}"
                          f"Điều {c['dieu']} {c['luat']}" for c in g.get("trich_dan_luat_su", []))]
        for r, s in zip(rows, scores):
            line += [_cites(r), ((r or {}).get("tra_loi") or {}).get("cau_tra_loi", "")[:3000]]
            line += [(s.get(qid) or {}).get(m) for m in METRICS]
        answers = [((r or {}).get("tra_loi") or {}).get("cau_tra_loi") for r in rows]
        line.append(len(set(map(str, answers))) > 1)
        ws.append(line)
    wb.save(path)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("answers", nargs="+", help="answer .json files (first = reference run A)")
    p.add_argument("--gold", default="outputs/luatvietnam_187_gold.json")
    p.add_argument("--xlsx")
    args = p.parse_args()
    gold = json.load(open(args.gold, encoding="utf-8"))
    runs = [{str(r["id"]): r for r in json.load(open(f, encoding="utf-8"))} for f in args.answers]
    scores = [score_answers(list(run.values()), gold) for run in runs]
    for f, s in zip(args.answers, scores):
        print(f"\n{Path(f).name}: {len(s)}/{len(gold)} câu")
        for m, v in summary(s).items():
            if m == "loi":
                print(f"  lỗi/không trả lời: {v['so_cau']}")
            else:
                print(f"  {m}: {v['trung_binh']:.3f} (trên {v['so_cau']} câu)" if v["trung_binh"] is not None
                      else f"  {m}: -")
    for i in range(1, len(scores)):
        print(f"\nSo cặp {Path(args.answers[0]).stem} → {Path(args.answers[i]).stem} (sign test, bỏ câu hòa):")
        for m, v in paired(scores[0], scores[i]).items():
            print(f"  {m}: tốt hơn {v['b_hon']}, kém hơn {v['a_hon']} / {v['so_cau']} câu, p = {v['p']:.3f}")
    if args.xlsx:
        write_xlsx(args.xlsx, args.answers, runs, scores, gold)
        print(f"\nĐã ghi {args.xlsx}")


if __name__ == "__main__":
    main()
