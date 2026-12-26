"""Query graph of a question (reasoning/query_graph.py). Situations written for the tests."""
import json
import subprocess
import sys

from vn_legal_graph.reasoning.query_graph import (build_query_graph, event_edges, find_roles, problems, role_names,
                                                  to_mermaid)

SHEET = {
    "nhan_vat": [{"vai": "Người hỏi", "thong_tin": "chủ nhà"}, {"vai": "Bố người hỏi", "thong_tin": "60 tuổi"},
                 {"vai": "Bên kia (thợ sửa nhà)", "thong_tin": ""}],
    "su_kien": [{"hanh_vi": "Bên kia lấy chiếc nhẫn của bố người hỏi", "thoi_diem": "tháng 3/2026", "hau_qua_so_lieu": "nhẫn trị giá 9 triệu"},
                {"hanh_vi": "Đồ đạc bị xáo trộn", "thoi_diem": None, "hau_qua_so_lieu": None}],
    "quan_he": ["Người hỏi thuê thợ sửa nhà", "Quan hệ hàng xóm lâu năm"],
    "giai_doan_xu_ly": "đã trình báo", "nguoi_hoi_muon": ["Lấy lại nhẫn"], "tinh_tiet_then_chot": ["Nhẫn trị giá 9 triệu"],
    "van_de_phap_ly": ["Có phạm tội trộm cắp không"], "con_thieu": ["Bên kia đã có tiền án chưa"], "_json_loi": False,
}
LAWS = [{"id": "law:173", "nhan": "BLHS Điều 173", "ap_dung": True, "trich_dan": True},
        {"id": "law:175", "nhan": "BLHS Điều 175", "ap_dung": False, "trich_dan": False}]


def links(g, kind):
    return {(e["tu"], e["den"]) for e in g["canh"] if e["loai"] == kind}


def test_roles_longest_name_first():
    assert role_names("Bên kia (thợ sửa nhà)") == ["bên kia", "thợ sửa nhà"]
    people = SHEET["nhan_vat"]
    assert [i for _, i in find_roles("Bên kia lấy nhẫn của bố người hỏi", people)] == [2, 1]  # not the asker
    assert find_roles("Không ai được nhắc tới", people) == []
    twins = [{"vai": "Người mua"}, {"vai": "Người mua"}]
    assert find_roles("Người mua trả tiền", twins) == []  # cannot tell which one


def test_passive_event_does_not_make_the_victim_the_actor():
    people = SHEET["nhan_vat"]
    assert event_edges("Người hỏi đánh bên kia", people) == [("thuc_hien", 0), ("lien_quan", 2)]
    assert event_edges("Người hỏi bị bên kia đánh", people) == [("tac_dong", 0), ("thuc_hien", 2)]
    assert event_edges("Bố người hỏi đã bị công an tạm giữ", people) == [("tac_dong", 1)]
    # "bị" about something other than the opening role changes nothing
    assert event_edges("Người hỏi trả tiền rồi bị bên kia lừa", people) == [("thuc_hien", 0), ("lien_quan", 2)]
    g = build_query_graph("x", {"nhan_vat": people, "su_kien": [{"hanh_vi": "Người hỏi bị bên kia đánh"}]})
    assert links(g, "tac_dong") == {("sk1", "nv1")} and links(g, "thuc_hien") == {("nv3", "sk1")} and problems(g) == []


def test_graph_links_people_events_and_articles():
    g = build_query_graph("Thợ lấy nhẫn thì sao?", SHEET, LAWS)
    assert problems(g) == []
    assert links(g, "thuc_hien") == {("nv3", "sk1")} and links(g, "lien_quan") == {("sk1", "nv2")}
    assert links(g, "co_su_kien") == {("q", "sk2")}  # names nobody: hangs on the question
    assert links(g, "quan_he") == {("nv1", "nv3")} and links(g, "co_quan_he") == {("q", "qh1")}
    assert links(g, "ap_dung") == {("q", "law:173")} and links(g, "xet") == {("q", "law:175")}
    assert links(g, "trich_dan") == {("q", "law:173")}
    by_id = {n["id"]: n for n in g["nut"]}
    assert by_id["sk1"]["hau_qua_so_lieu"] == "nhẫn trị giá 9 triệu" and "thoi_diem" not in by_id["sk2"]
    assert by_id["q"]["giai_doan"] == "đã trình báo"
    text = to_mermaid(g)
    assert text.startswith("graph LR") and "BLHS Điều 173" in text and text.count("-->") == len(g["canh"])


def test_no_sheet_no_graph_and_faults_are_reported():
    assert build_query_graph("x", None) is None and build_query_graph("x", {"_json_loi": True}) is None
    g = build_query_graph("x", {"nhan_vat": [], "su_kien": []})
    assert [n["id"] for n in g["nut"]] == ["q"] and problems(g) == []
    g["nut"].append({"id": "nv9", "loai": "NhanVat", "nhan": "ai đó"})
    g["canh"].append({"tu": "q", "den": "zz", "loai": "xet"})
    assert any("nút rời: nv9" in p for p in problems(g)) and any("nút không có" in p for p in problems(g))


def test_script_adds_graphs_to_an_answer_file(tmp_path):
    f = tmp_path / "answers.json"
    f.write_text(json.dumps([{"id": "1", "cau_hoi": "Thợ lấy nhẫn thì sao?", "phieu_yeu_to": SHEET,
                              "dieu_dung_de_tra_loi": ["BLHS Điều 173", "BLHS Điều 175"],
                              "judge": {"BLHS Điều 173": {"ap_dung": True}},
                              "tra_loi": {"dieu_luat": [{"luat": "BLHS", "dieu": "173", "khoan": "1"}]}},
                             {"id": "2", "cau_hoi": "x", "phieu_yeu_to": None}], ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "graphs.json"
    res = subprocess.run([sys.executable, "scripts/build_query_graphs.py", str(f), "--out", str(out)],
                         check=True, capture_output=True, text=True)
    graphs = json.loads(out.read_text(encoding="utf-8"))
    assert list(graphs) == ["1"] and "1/2 câu" in res.stdout
    assert links(graphs["1"], "trich_dan") == {("q", "law:173")} and problems(graphs["1"]) == []
