"""Symbolic engine, ontology layer and fact extraction (no LLM, no network).

The situations here are written for the tests from the text of the Criminal
Code; none is taken from the 106 development questions."""
import json
import os

import pytest

from tests.test_no_dev_rules import COPIED, DEV_HINTS
from vn_legal_graph.ontology.amendments import parse_footnote, versions_from_actions
from vn_legal_graph.ontology.penalty import article_frames, khoan_kind, khoan_list, parse_frame
from vn_legal_graph.ontology.schema import CLASSES, OBJECT_PROPERTIES, RULES, tbox_turtle
from vn_legal_graph.prompts.vi import SYMBOLIC_FACTS_PROMPT
from vn_legal_graph.qa.pipeline import DEFAULTS, REASONING_PRESETS
from vn_legal_graph.reasoning import engine as E
from vn_legal_graph.reasoning.facts import extract_facts, quote_in_question, validate_facts

GRAPH = "outputs/hierargraph.pkl"


@pytest.fixture(scope="module")
def g():
    if not os.path.exists(GRAPH):
        pytest.skip("graph pickle not available")
    from vn_legal_graph.graph.graph_db import HierarGraph

    graph = HierarGraph.load(GRAPH)
    if E.article_structure(graph, "134") is None:
        pytest.skip("no BLHS structure (run scripts/build_ontology.py)")
    return graph


@pytest.fixture(scope="module")
def gp(g):
    return E.load_general_part(g)


# ------------------------------------------------------------------ penalty frames

def test_parse_frame_wordings():
    f = parse_frame("Phạm tội thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 02 năm đến 06 năm:")
    assert (f["tu_min_thang"], f["tu_max_thang"], f["chung_than"]) == (24, 72, False)
    f = parse_frame("Người nào ..., thì bị phạt cải tạo không giam giữ đến 03 năm hoặc phạt tù từ 06 tháng đến 03 năm.")
    assert (f["tu_min_thang"], f["tu_max_thang"], f["cai_tao_max_thang"]) == (6, 36, 36)
    f = parse_frame("Phạm tội ..., thì bị phạt tù 20 năm, tù chung thân hoặc tử hình:")
    assert (f["tu_max_thang"], f["chung_than"], f["tu_hinh"]) == (240, True, True)
    f = parse_frame("Người nào ..., thì bị phạt tù đến 01 năm.")
    assert f["tu_max_thang"] == 12
    assert parse_frame("Chuẩn bị phạm tội là tìm kiếm, sửa soạn công cụ") is None


def test_khoan_kinds_and_single_paragraph_article():
    assert khoan_kind("Pháp nhân thương mại phạm tội quy định tại Điều này, thì bị phạt như sau:") == "phap_nhan"
    assert khoan_kind("Người phạm tội còn có thể bị phạt tiền từ 10.000.000 đồng") == "bo_sung"
    assert khoan_kind("Người chuẩn bị phạm tội này, thì bị phạt tù từ 01 năm đến 05 năm.") == "chuan_bi"
    one = khoan_list({"khoan": [], "preamble": "Người nào ..., thì bị phạt tù từ 05 năm đến 15 năm."})
    assert article_frames(one)[0]["frame"]["tu_max_thang"] == 180


# ------------------------------------------------------------------ general part read from the law

def test_general_part_parameters_come_from_the_law_text(gp):
    assert gp.problems == []
    assert gp.thresholds == [("ít nghiêm trọng", 36), ("nghiêm trọng", 84), ("rất nghiêm trọng", 180),
                             ("đặc biệt nghiêm trọng", None)]
    assert gp.limitation_years == {"ít nghiêm trọng": 5, "nghiêm trọng": 10, "rất nghiêm trọng": 15,
                                   "đặc biệt nghiêm trọng": 20}
    assert gp.no_limit_chapters == {"XIII", "XXVI"} and gp.no_limit_khoan["353"] == {3, 4}
    assert {"123", "134", "168", "173"} <= gp.age_14_16_articles and "321" not in gp.age_14_16_articles
    assert gp.age_14_16_categories == {"rất nghiêm trọng", "đặc biệt nghiêm trọng"}
    assert gp.prep_14_16_articles == {"123", "168"} and "134" in gp.prep_articles
    assert (gp.attempt_life_cap_months, gp.attempt_fraction) == (240, 0.75)
    assert gp.combined_cap_months == {"cai_tao_khong_giam_giu": 36, "tu_co_thoi_han": 360}
    assert "200" in gp.entity_articles and "134" not in gp.entity_articles


# ------------------------------------------------------------------ Chain of Logic khoản resolution

def test_resolve_frame_takes_the_heaviest_khoan_with_a_true_element(g):
    art = E.article_structure(g, "134")
    r = E.resolve_frame("134", art, [{"ma": "1.a", "ket_qua": "dung"}, {"ma": "2.a", "ket_qua": "dung"},
                                     {"ma": "3.b", "ket_qua": "chua_ro"}])
    assert r["khoan"] == 2 and r["open"] == [(3, "3.b")]
    assert E.resolve_frame("134", art, [])["khoan"] == 1


def test_resolve_frame_residual_khoan_is_the_base(g):
    # Điều 123: khoản 1 lists aggravated cases, khoản 2 is "không thuộc các trường hợp quy định tại khoản 1".
    art = E.article_structure(g, "123")
    assert E.resolve_frame("123", art, [])["khoan"] == 2
    assert E.resolve_frame("123", art, [{"ma": "1.a", "ket_qua": "dung"}])["khoan"] == 1


# ------------------------------------------------------------------ rules

def _facts(**kw):
    base = {"van_de_hoi": [], "hinh_phat_da_tuyen": [], "dieu_luat": []}
    base.update(kw)
    return base


def test_limitation_expired_and_conditional(g, gp):
    f = _facts(van_de_hoi=["thoi_hieu"], ngay_thuc_hien_hanh_vi={"gia_tri": "03/2015", "trich": "tháng 3/2015"},
               dieu_luat=[{"dieu": "134", "diem": [{"ma": "2.a", "ket_qua": "dung", "trich": "40%"}]}])
    r = E.run_engine(g, f, ["134"], (2026, 12), gp)
    lim = [s for s in r["steps"] if s["quy_tac"].startswith("Thời hiệu")][0]
    assert "nghiêm trọng" in lim["ket_luan"] and "10 năm" in lim["ket_luan"] and "đã hết thời hiệu" in lim["ket_luan"]
    assert "BLHS Điều 27" in r["sources"] and "BLHS Điều 9" in r["sources"]


def test_limitation_asked_without_date_asks_back(g, gp):
    f = _facts(van_de_hoi=["thoi_hieu"], dieu_luat=[{"dieu": "173", "diem": []}])
    r = E.run_engine(g, f, ["173"], (2026, 12), gp)
    assert any("Thời điểm" in m for m in r["missing"])
    assert any(s["trang_thai"] == E.MISSING for s in r["steps"])


def test_no_limitation_for_listed_khoan(g, gp):
    f = _facts(van_de_hoi=["thoi_hieu"], ngay_thuc_hien_hanh_vi={"gia_tri": "2000", "trich": "năm 2000"},
               dieu_luat=[{"dieu": "353", "diem": [{"ma": "3.a", "ket_qua": "dung", "trich": "x"}]}])
    r = E.run_engine(g, f, ["353"], (2026, 12), gp)
    assert any(s["can_cu"] == "BLHS Điều 28" for s in r["steps"])


def test_age_rules(g, gp):
    young = _facts(tuoi={"gia_tri": 13, "luc": "khi_pham_toi", "trich": "13 tuổi"},
                   dieu_luat=[{"dieu": "173", "diem": []}])
    assert "không phải chịu" in E.run_engine(g, young, ["173"], (2026, 12), gp)["steps"][-1]["ket_luan"]
    teen_light = _facts(tuoi={"gia_tri": 15, "luc": "khi_pham_toi", "trich": "15 tuổi"},
                        dieu_luat=[{"dieu": "173", "diem": []}])
    st = [s for s in E.run_engine(g, teen_light, ["173"], (2026, 12), gp)["steps"] if s["quy_tac"].startswith("Tuổi")][0]
    assert "không phải chịu" in st["ket_luan"]  # khoản 1 Điều 173 is ít nghiêm trọng
    teen_heavy = _facts(tuoi={"gia_tri": 15, "luc": "khi_pham_toi", "trich": "15 tuổi"},
                        dieu_luat=[{"dieu": "173", "diem": [{"ma": "3.a", "ket_qua": "dung", "trich": "x"}]}])
    st = [s for s in E.run_engine(g, teen_heavy, ["173"], (2026, 12), gp)["steps"] if s["quy_tac"].startswith("Tuổi")][0]
    assert "→ phải chịu" in st["ket_luan"]
    other = _facts(tuoi={"gia_tri": 15, "luc": "khi_pham_toi", "trich": "15 tuổi"},
                   dieu_luat=[{"dieu": "321", "diem": []}])
    st = [s for s in E.run_engine(g, other, ["321"], (2026, 12), gp)["steps"] if s["quy_tac"].startswith("Tuổi")][0]
    assert "không thuộc danh sách" in st["ket_luan"]


def test_attempt_and_combined_sentences(g, gp):
    f = _facts(giai_doan={"gia_tri": "chua_dat", "trich": "chưa lấy được"},
               dieu_luat=[{"dieu": "134", "diem": [{"ma": "2.a", "ket_qua": "dung", "trich": "x"}]}])
    st = [s for s in E.run_engine(g, f, ["134"], (2026, 12), gp)["steps"] if s["can_cu"] == "BLHS Điều 57 khoản 3"][0]
    assert "4 năm 6 tháng" in st["ket_luan"]  # 3/4 of 06 năm
    f = _facts(hinh_phat_da_tuyen=[{"loai": "tu_co_thoi_han", "so_thang": 240, "trich": "20 năm"},
                                   {"loai": "tu_co_thoi_han", "so_thang": 180, "trich": "15 năm"}])
    st = E.run_engine(g, f, [], (2026, 12), gp)["steps"][-1]
    assert "35 năm" in st["ket_luan"] and "30 năm" in st["ket_luan"]


def test_legal_entity_scope(g, gp):
    f = _facts(chu_the={"gia_tri": "phap_nhan_thuong_mai", "trich": "công ty"})
    steps = E.run_engine(g, f, ["200", "134"], (2026, 12), gp)["steps"]
    assert "phải chịu" in steps[0]["ket_luan"] and "không phải chịu" in steps[1]["ket_luan"]
    assert not any(s["quy_tac"].startswith("Xác định khung") for s in steps)


def test_point_in_time_check_flags_later_amendment(g, gp):
    f = _facts(ngay_thuc_hien_hanh_vi={"gia_tri": "2024", "trich": "năm 2024"},
               dieu_luat=[{"dieu": "353", "diem": [{"ma": "4.a", "ket_qua": "dung", "trich": "x"}]}])
    steps = E.run_engine(g, f, ["353"], (2026, 12), gp)["steps"]
    d7 = [s for s in steps if s["can_cu"] == "BLHS Điều 7"]
    assert d7 and "86/2025/QH15" in d7[0]["ket_luan"]
    f["ngay_thuc_hien_hanh_vi"] = {"gia_tri": "2026", "trich": "năm 2026"}
    assert not [s for s in E.run_engine(g, f, ["353"], (2026, 12), gp)["steps"] if s["can_cu"] == "BLHS Điều 7"]


def test_render_and_tree(g, gp):
    assert E.render_proof({"steps": []}) == ""
    f = _facts(van_de_hoi=["thoi_hieu"], ngay_thuc_hien_hanh_vi={"gia_tri": "03/2015", "trich": "tháng 3/2015"},
               dieu_luat=[{"dieu": "134", "diem": [{"ma": "2.a", "ket_qua": "dung", "trich": "40%"}]}])
    r = E.run_engine(g, f, ["134"], (2026, 12), gp)
    text = E.render_proof(r)
    assert text.startswith("KẾT QUẢ SUY LUẬN KÝ HIỆU") and "[S1]" in text
    tree = E.proof_tree(r)
    root = tree["goc"][0]
    assert root["loai"] == "suy_luan" and root["con"]


# ------------------------------------------------------------------ fact extraction

QUESTION = "Tháng 3/2015 anh A dùng dao đâm anh B, tỷ lệ tổn thương cơ thể 40%. Giờ còn bị truy cứu không?"


def test_quotes_must_be_in_the_question(g):
    assert quote_in_question("tỷ lệ tổn thương cơ thể 40%", QUESTION)
    assert not quote_in_question("anh B sinh năm 2001", QUESTION)
    raw = {"van_de_hoi": ["thoi_hieu", "bịa"],
           "ngay_thuc_hien_hanh_vi": {"gia_tri": "03/2015", "trich": "Tháng 3/2015"},
           "ngay_sinh": {"gia_tri": "2001", "trich": "sinh năm 2001"},
           "dieu_luat": [{"dieu": "134", "diem": [{"ma": "2.a", "ket_qua": "dung", "trich": "tổn thương cơ thể 40%"},
                                                   {"ma": "3.b", "ket_qua": "dung", "trich": "chết người"},
                                                   {"ma": "9.z", "ket_qua": "dung", "trich": "dao"}]},
                         {"dieu": "999", "diem": []}]}
    f = validate_facts(raw, QUESTION, g, ["134"])
    assert f["van_de_hoi"] == ["thoi_hieu"]
    assert "ngay_thuc_hien_hanh_vi" in f and "ngay_sinh" not in f
    assert f["dieu_luat"] == [{"dieu": "134", "diem": [
        {"ma": "2.a", "ket_qua": "dung", "trich": "tổn thương cơ thể 40%"},
        {"ma": "3.b", "ket_qua": "chua_ro", "trich": "chết người"}]}]


def test_extract_facts_retries_once_on_bad_json(g):
    calls = []
    good = json.dumps({"van_de_hoi": ["thoi_hieu"],
                       "ngay_thuc_hien_hanh_vi": {"gia_tri": "03/2015", "trich": "Tháng 3/2015"}})

    def fake(prompt, max_tokens=None, think=None):
        calls.append(prompt)
        return "xin lỗi" if len(calls) == 1 else good

    f = extract_facts(g, QUESTION, ["134"], "tháng 12/2026", fake)
    assert len(calls) == 2 and f["_thu_lai"] and not f["_json_loi"]
    assert "2.a)" in calls[0] and "tháng 12/2026" in calls[0]


def test_prompt_and_presets_have_no_development_hints():
    text = SYMBOLIC_FACTS_PROMPT.lower()
    assert not [h for h in DEV_HINTS + COPIED if h.lower() in text]
    assert DEFAULTS["symbolic_engine"] is False
    assert REASONING_PRESETS["full_ky_hieu"]["symbolic_engine"] is True
    assert not REASONING_PRESETS["full_ky_hieu"].get("dev_rules")


# ------------------------------------------------------------------ ontology

def test_footnote_parsing_and_versions():
    a = parse_footnote("Khoản này được sửa đổi, bổ sung theo quy định tại khoản 22 Điều 1 của Luật số 86/2025/QH15 "
                       "sửa đổi, bổ sung một số điều của Bộ luật Hình sự, có hiệu lực kể từ ngày 01 tháng 7 năm 2025.")
    assert (a["level"], a["action"], a["source"], a["effective"]) == ("khoan", "sua_doi", "Luật số 86/2025/QH15", "2025-07-01")
    v = versions_from_actions([a], "2018-01-01")
    assert [(x["valid_from"], x["valid_to"]) for x in v] == [("2018-01-01", "2025-07-01"), ("2025-07-01", None)]


def test_tbox_lists_every_class_property_and_rule():
    ttl = tbox_turtle()
    assert all(f"lkg:{c} a owl:Class" in ttl for c in CLASSES)
    assert all(f"lkg:{p} a owl:ObjectProperty" in ttl for p in OBJECT_PROPERTIES)
    assert {r["article"] for r in RULES if r["article"]} == {"7", "9", "12", "14", "27", "28", "55", "57", "76"}


def test_turtle_parses_when_rdflib_is_installed(g):
    rdflib = pytest.importorskip("rdflib")
    from vn_legal_graph.ontology.schema import abox_turtle

    graph = rdflib.Graph()
    graph.parse(data=tbox_turtle(), format="turtle")
    graph.parse(data=abox_turtle(g, {"BLHS": "2018-01-01"}), format="turtle")
    assert len(graph) > 10000


# ------------------------------------------------------------------ Weighted IRAC metric

def test_weighted_irac_scoring():
    import importlib.util

    spec = importlib.util.spec_from_file_location("irac_score", "scripts/irac_score.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    assert m.part_score("đúng") == 1.0 and m.part_score("một phần") == 0.5 and m.part_score(0) == 0.0
    assert m.part_score("") is None and m.part_score(0.7) is None
    assert m.weighted([1, 1, 0.5, 0]) == pytest.approx(0.2 + 0.3 + 0.15)
    res = m.summarize([{"I": 1, "R": 1, "A": 1, "C": 1}, {"I": 1, "R": 0, "A": 0, "C": 0}, {"I": "", "R": 1, "A": 1, "C": 1}])
    assert res["n"] == 2 and res["all_four_correct"] == 1
    assert res["weighted_irac_accuracy"] == pytest.approx((1 + 0.2) / 2)
