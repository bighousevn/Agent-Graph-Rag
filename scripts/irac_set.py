"""The IRAC scenario set of the thesis proposal (180 scenarios in 4 groups).

Scenarios are JSON lists in data/irac/kich_ban_*.json. Each one has a source
(a lawyer's published answer or a court judgment), the situation, a question,
the expected I / R / A / C, the cited articles, and `can_kiem_tra`: the points
where the draft adds to its source or the source is doubtful. A draft counts
only after a person sets trang_thai to "duyet" in the review sheet.

    .venv/bin/python scripts/irac_set.py check
    .venv/bin/python scripts/irac_set.py export outputs/duyet_kich_ban_irac.xlsx
    .venv/bin/python scripts/irac_set.py import outputs/duyet_kich_ban_irac.xlsx
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

TARGET = {1: 65, 2: 45, 3: 42, 4: 28}
GROUPS = {1: "Cấu thành tội phạm và định tội danh", 2: "Khung hình phạt, tăng nặng, giảm nhẹ",
          3: "Thời hiệu, hiệu lực thời gian, chuyển tiếp", 4: "Đồng phạm, giai đoạn phạm tội, pháp nhân"}
TEXTS = ("tinh_huong", "cau_hoi", "I", "R", "A", "C")
STATES = {"nhap": "nháp", "duyet": "duyệt", "bo": "bỏ"}
HEAD = ["id", "Nhóm", "Nguồn", "Tình huống", "Câu hỏi", "I (vấn đề)", "R (quy định)", "A (áp dụng)", "C (kết luận)",
        "Điểm cần kiểm tra", "Duyệt? (duyệt / bỏ / để trống)", "Người duyệt", "Ghi chú"]
EDITABLE = dict(zip(TEXTS, HEAD[3:9]))  # columns the reviewer may correct


def files(folder: Path) -> List[Path]:
    return sorted(folder.glob("kich_ban_*.json"))


def load(folder: Path) -> List[Dict]:
    return [s for f in files(folder) for s in json.loads(f.read_text(encoding="utf-8"))]


def cite(c: Dict) -> str:
    return " ".join(x for x in (f"điểm {c['diem']}" if c.get("diem") else "", f"khoản {c['khoan']}" if c.get("khoan") else "",
                                f"Điều {c['dieu']} {c['luat']}") if x)


def faults(scenarios: List[Dict], g=None) -> List[str]:
    """g: the knowledge graph; with it, every cited article, khoản and điểm must exist in the current law."""
    out = [f"{i}: id lặp" for i, n in Counter(s["id"] for s in scenarios).items() if n > 1]
    for s in scenarios:
        out += [f"{s['id']}: thiếu {k}" for k in TEXTS if not str(s.get(k) or "").strip()]
        if s.get("nhom") not in TARGET:
            out.append(f"{s['id']}: nhóm {s.get('nhom')!r}")
        if s.get("trang_thai") not in STATES:
            out.append(f"{s['id']}: trạng thái {s.get('trang_thai')!r}")
        if s.get("trang_thai") == "duyet" and not s.get("nguoi_duyet"):
            out.append(f"{s['id']}: đã duyệt mà không ghi người duyệt")
        if not s.get("dieu_luat"):
            out.append(f"{s['id']}: không có điều luật")
        for c in s.get("dieu_luat") or []:
            if g is None:
                continue
            from vn_legal_graph.graph.legal_links import lookup_article
            node = lookup_article(g, c["luat"], c["dieu"])
            if not node:
                out.append(f"{s['id']}: {cite(c)} không có trong luật hiện hành")
                continue
            text = g.node(node)["description"]
            if c.get("khoan"):
                m = re.search(rf"(?m)^{re.escape(c['khoan'])}\. .*?(?=^\d+[a-z]?\. |\Z)", text, re.S)
                text = m.group(0) if m else ""
            if not text or (c.get("diem") and not re.search(rf"(?m)^{re.escape(c['diem'])}\) ", text)):
                out.append(f"{s['id']}: không thấy {cite(c)}")
    return out


def export(scenarios: List[Dict], path: Path) -> None:
    import openpyxl
    from openpyxl.styles import Alignment, Font

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.title = "Duyệt kịch bản"
    ws.append(HEAD)
    for s in scenarios:
        src = s["nguon"]
        ws.append([s["id"], f"{s['nhom']}. {GROUPS[s['nhom']]}",
                   src.get("url") or f"Bản án {src['ma']} (congbobanan.toaan.gov.vn)", *(s[k] for k in TEXTS),
                   "\n".join(f"- {x}" for x in s.get("can_kiem_tra") or []),
                   "" if s["trang_thai"] == "nhap" else STATES[s["trang_thai"]], s.get("nguoi_duyet", ""), s.get("ghi_chu", "")])
    for col, width in zip("ABCDEFGHIJKLM", (13, 20, 26, 55, 32, 36, 46, 60, 44, 44, 16, 16, 30)):
        ws.column_dimensions[col].width = width
    for row in ws.iter_rows():
        for c in row:
            c.alignment = Alignment(wrap_text=True, vertical="top")
    for c in ws[1]:
        c.font = Font(bold=True)
    ws.freeze_panes = "B2"
    wb.save(path)


def import_review(folder: Path, path: Path) -> Counter:
    """Take the reviewer's decision, name, note and text corrections back into the JSON files."""
    import openpyxl

    rows = list(openpyxl.load_workbook(path, data_only=True).worksheets[0].iter_rows(values_only=True))
    sheet = {r[0]: dict(zip(rows[0], r)) for r in rows[1:] if r[0]}
    words = {"duyệt": "duyet", "bỏ": "bo", "": "nhap"}
    done: Counter = Counter()
    known = set()
    pending = []
    for f in files(folder):
        data = json.loads(f.read_text(encoding="utf-8"))
        for s in data:
            known.add(s["id"])
            r = sheet.get(s["id"])
            if r is None:
                continue
            word = str(r[HEAD[10]] or "").strip().lower()
            if word not in words:
                raise SystemExit(f"{s['id']}: cột duyệt ghi {word!r}, chỉ nhận: duyệt, bỏ hoặc để trống")
            s["trang_thai"], s["nguoi_duyet"] = words[word], str(r["Người duyệt"] or "").strip()
            s["ghi_chu"] = str(r["Ghi chú"] or "").strip()
            for k, col in EDITABLE.items():
                if str(r[col] or "").strip() and r[col] != s[k]:
                    s[k] = str(r[col]).strip()
                    done["ô được sửa"] += 1
            done[STATES[s["trang_thai"]]] += 1
        pending.append((f, data))
    if set(sheet) - known:
        raise SystemExit(f"id lạ trong phiếu: {sorted(set(sheet) - known)}")
    bad = faults([s for _, data in pending for s in data])
    if bad:
        raise SystemExit("Chưa ghi gì, phiếu còn lỗi:\n" + "\n".join(bad))
    for f, data in pending:
        f.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return done


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("check", "export", "import"))
    ap.add_argument("sheet", nargs="?", type=Path)
    ap.add_argument("--folder", type=Path, default=ROOT / "data" / "irac")
    ap.add_argument("--graph", default=str(ROOT / "outputs" / "hierargraph.pkl"))
    args = ap.parse_args()
    if args.cmd != "check" and not args.sheet:
        raise SystemExit(f"{args.cmd} cần đường dẫn file .xlsx")
    if args.cmd == "import":
        print(dict(import_review(args.folder, args.sheet)))
        return
    scenarios = load(args.folder)
    if args.cmd == "export":
        export(scenarios, args.sheet)
        print(f"{len(scenarios)} kịch bản -> {args.sheet}")
        return
    from vn_legal_graph.graph.graph_db import HierarGraph

    n, ok = Counter(s["nhom"] for s in scenarios), Counter(s["nhom"] for s in scenarios if s["trang_thai"] == "duyet")
    for k, target in TARGET.items():
        print(f"Nhóm {k} ({GROUPS[k]}): soạn {n[k]}, đã duyệt {ok[k]} / cần {target}")
    bad = faults(scenarios, HierarGraph.load(args.graph))
    print(f"Lỗi: {len(bad)}")
    for b in bad:
        print("  -", b)
    raise SystemExit(1 if bad else 0)


if __name__ == "__main__":
    main()
