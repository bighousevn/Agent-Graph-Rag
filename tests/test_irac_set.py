"""The IRAC scenario set (scripts/irac_set.py)."""
import copy
import importlib.util
import json

import openpyxl
import pytest

from vn_legal_graph.graph.graph_db import HierarGraph

spec = importlib.util.spec_from_file_location("irac_set", "scripts/irac_set.py")
irac = importlib.util.module_from_spec(spec)
spec.loader.exec_module(irac)

ONE = {"id": "IRAC-1-001", "nhom": 1, "nguon": {"loai": "ban_an", "ma": "1"}, "tinh_huong": "A lấy xe của B.",
       "cau_hoi": "A phạm tội gì?", "I": "Tội danh", "R": "Điều 173", "A": "Lấy lén lút", "C": "Trộm cắp",
       "dieu_luat": [{"luat": "BLHS", "dieu": "173", "khoan": "1", "diem": "a"}], "can_kiem_tra": ["Giá trị xe"],
       "trang_thai": "nhap", "nguoi_duyet": ""}


def _graph():
    g = HierarGraph()
    g.add_node("law:173", "Law", entry=173, suffix="", bo_luat="BLHS",
               description="Điều 173. Tội trộm cắp tài sản\n1. Người nào trộm cắp:\na) Đã bị xử phạt;\n2. Phạm tội:\nb) Chuyên nghiệp;")
    return g


def test_faults():
    g = _graph()
    assert irac.faults([ONE], g) == []
    bad = copy.deepcopy(ONE)
    bad.update(nhom=7, C=" ", trang_thai="duyet")
    bad["dieu_luat"] = [{"luat": "BLHS", "dieu": "173", "khoan": "1", "diem": "b"}, {"luat": "BLHS", "dieu": "91"}]
    text = " | ".join(irac.faults([bad, bad], g))
    for part in ("id lặp", "thiếu C", "nhóm 7", "không ghi người duyệt", "không thấy điểm b khoản 1 Điều 173 BLHS",
                 "Điều 91 BLHS không có trong luật hiện hành"):
        assert part in text


def test_review_round_trip(tmp_path):
    f = tmp_path / "kich_ban_x.json"
    f.write_text(json.dumps([ONE, {**ONE, "id": "IRAC-1-002"}], ensure_ascii=False), encoding="utf-8")
    sheet = tmp_path / "duyet.xlsx"
    irac.export(irac.load(tmp_path), sheet)
    wb = openpyxl.load_workbook(sheet)
    ws = wb.active
    assert ws["J2"].value == "- Giá trị xe"
    ws["K2"], ws["L2"], ws["I2"] = "Duyệt", "Người có chuyên môn", "Trộm cắp tài sản, khoản 1"
    wb.save(sheet)
    assert irac.import_review(tmp_path, sheet) == {"duyệt": 1, "nháp": 1, "ô được sửa": 1}
    a, b = irac.load(tmp_path)
    assert a["trang_thai"] == "duyet" and a["C"] == "Trộm cắp tài sản, khoản 1" and b == {**ONE, "id": "IRAC-1-002", "ghi_chu": ""}

    before = f.read_text(encoding="utf-8")
    ws["L2"] = None  # approved by nobody: refused, nothing written
    wb.save(sheet)
    with pytest.raises(SystemExit):
        irac.import_review(tmp_path, sheet)
    ws["K2"] = "chắc được"
    wb.save(sheet)
    with pytest.raises(SystemExit):
        irac.import_review(tmp_path, sheet)
    assert f.read_text(encoding="utf-8") == before


def test_targets_match_the_proposal():
    assert sum(irac.TARGET.values()) == 180
