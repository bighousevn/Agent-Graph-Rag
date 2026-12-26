"""L4L-style step: statute formalization, Z3 checks, dual extractors (no LLM,
no network). Articles are written for the tests in the wording of BLHS; the
questions are made up for the tests and none comes from the 106 development
questions."""
import json
import os

import pytest

pytest.importorskip("z3")

from tests.test_no_dev_rules import COPIED, DEV_HINTS
from vn_legal_graph.prompts.vi import L4L_EXTRACT_PROMPT, L4L_ROLE_DEFENSE, L4L_ROLE_PROSECUTOR
from vn_legal_graph.qa.pipeline import DEFAULTS, REASONING_PRESETS
from vn_legal_graph.reasoning import l4l as L
from vn_legal_graph.reasoning.formalize import formalize_article, lint, relax, selftest, show
from vn_legal_graph.reasoning.solver import EXCLUDED, OPEN, PROVEN, evaluate_article, smtlib

THEFT = {"title": "Tội trộm cắp tài sản", "khoan": [
    {"so": 1, "text": "Người nào trộm cắp tài sản của người khác trị giá từ 2.000.000 đồng đến dưới 50.000.000 đồng "
                      "hoặc dưới 2.000.000 đồng nhưng thuộc một trong các trường hợp sau đây, thì bị phạt cải tạo "
                      "không giam giữ đến 03 năm hoặc phạt tù từ 06 tháng đến 03 năm:",
     "diem": [{"ky_hieu": "a", "text": "Đã bị xử phạt vi phạm hành chính về hành vi chiếm đoạt tài sản mà còn vi phạm;"},
              {"ky_hieu": "b", "text": "Tài sản là di vật, cổ vật."}]},
    {"so": 2, "text": "Phạm tội thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 02 năm đến 07 năm:",
     "diem": [{"ky_hieu": "a", "text": "Có tổ chức;"},
              {"ky_hieu": "b", "text": "Chiếm đoạt tài sản trị giá từ 50.000.000 đồng đến dưới 200.000.000 đồng;"}]},
    {"so": 3, "text": "Phạm tội chiếm đoạt tài sản trị giá 200.000.000 đồng trở lên, thì bị phạt tù từ 07 năm đến 15 năm."},
    {"so": 4, "text": "Người phạm tội còn có thể bị phạt tiền từ 5.000.000 đồng đến 50.000.000 đồng."}]}

INJURY = {"title": "Tội cố ý gây thương tích", "khoan": [
    {"so": 1, "text": "Người nào cố ý gây thương tích cho người khác mà tỷ lệ tổn thương cơ thể từ 11% đến 30% hoặc "
                      "dưới 11% nhưng thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 06 tháng đến 03 năm:",
     "diem": [{"ky_hieu": "a", "text": "Dùng hung khí nguy hiểm;"}, {"ky_hieu": "b", "text": "Có tính chất côn đồ."}]},
    {"so": 2, "text": "Phạm tội thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 02 năm đến 06 năm:",
     "diem": [{"ky_hieu": "a", "text": "Gây thương tích cho người khác mà tỷ lệ tổn thương cơ thể từ 31% đến 60%;"},
              {"ky_hieu": "b", "text": "Gây thương tích cho 02 người trở lên mà tỷ lệ tổn thương cơ thể của mỗi người "
                                       "từ 11% đến 30%;"},
              {"ky_hieu": "c", "text": "Gây thương tích mà tỷ lệ tổn thương cơ thể từ 11% đến 30% nhưng thuộc một trong "
                                       "các trường hợp quy định tại các điểm từ a đến b khoản 1 Điều này."}]}]}

MURDER = {"title": "Tội giết người", "khoan": [
    {"so": 1, "text": "Người nào giết người thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 12 năm đến 20 năm, "
                      "tù chung thân hoặc tử hình:",
     "diem": [{"ky_hieu": "a", "text": "Giết 02 người trở lên;"}, {"ky_hieu": "b", "text": "Có tính chất côn đồ."}]},
    {"so": 2, "text": "Phạm tội không thuộc các trường hợp quy định tại khoản 1 Điều này, thì bị phạt tù từ 07 năm đến "
                      "15 năm."},
    {"so": 3, "text": "Người chuẩn bị phạm tội này, thì bị phạt tù từ 01 năm đến 05 năm."}]}

LOAN = {"title": "Tội cho vay lãi nặng", "khoan": [
    {"so": 1, "text": "Người nào cho vay với lãi suất gấp 05 lần mức cao nhất, thu lợi bất chính từ 30.000.000 đồng đến "
                      "dưới 100.000.000 đồng hoặc đã bị xử phạt vi phạm hành chính về hành vi này mà còn vi phạm, thì bị "
                      "phạt tiền từ 50.000.000 đồng đến 200.000.000 đồng hoặc cải tạo không giam giữ đến 03 năm."},
    {"so": 2, "text": "Phạm tội mà thu lợi bất chính 100.000.000 đồng trở lên, thì bị phạt tù từ 06 tháng đến 03 năm."}]}


BREACH = {"title": "Tội lạm dụng tín nhiệm chiếm đoạt tài sản", "khoan": [
    {"so": 1, "text": "Người nào thực hiện một trong các hành vi sau đây chiếm đoạt tài sản của người khác trị giá từ "
                      "4.000.000 đồng đến dưới 50.000.000 đồng, thì bị phạt tù từ 06 tháng đến 03 năm:",
     "diem": [{"ky_hieu": "a", "text": "Vay, mượn tài sản của người khác rồi bỏ trốn để chiếm đoạt tài sản đó;"},
              {"ky_hieu": "b", "text": "Vay, mượn tài sản của người khác rồi sử dụng vào mục đích bất hợp pháp."}]},
    {"so": 2, "text": "Phạm tội chiếm đoạt tài sản trị giá 50.000.000 đồng trở lên, thì bị phạt tù từ 02 năm đến 07 năm."}]}


def _model(entry, art):
    m = formalize_article(entry, art)
    assert m["ok"] and not lint(m, art) and not selftest(m)
    return m


# ------------------------------------------------------------------ formalization

def test_theft_guards_follow_the_article_structure():
    m = _model("9001", THEFT)
    assert m["menh_de"]["9001.hv"]["text"] == "Người nào trộm cắp tài sản của người khác"
    assert list(m["dai_luong"]) == ["9001.q1"] and m["dai_luong"]["9001.q1"]["don_vi"] == "đồng"
    # khoản 4 (additional penalty) has no guard
    assert [k["so"] for k in m["khoan"]] == [1, 2, 3]
    base = show(m["co_ban"], m["menh_de"], m["dai_luong"])
    assert "≥ 2.000.000" in base and "50.000.000" not in base  # constitutive minimum: no upper bound
    k1 = show(m["khoan"][0]["guard"], m["menh_de"], m["dai_luong"])
    assert "< 50.000.000" in k1 and "< 2.000.000" in k1


def test_relax_drops_upper_bounds_and_chapeau_words():
    assert relax(["range", "q", 2.0, True, 5.0, False]) == ["range", "q", 2.0, True, None, False]
    assert relax(["range", "q", None, False, 5.0, False]) == ["true"]
    assert relax(["atom", "1.1.ct1"]) == ["atom", "1.1.ct1"]


def test_injury_references_and_per_person_quantity():
    m = _model("9002", INJURY)
    kinds = {q["mo_ta"] for q in m["dai_luong"].values()}
    assert kinds == {"tỷ lệ tổn thương cơ thể", "tỷ lệ tổn thương cơ thể của mỗi người"}
    k2 = show(m["khoan"][1]["guard"], m["menh_de"], m["dai_luong"])
    assert "[9002.1.a] ∨ [9002.1.b]" in k2  # "các điểm từ a đến b khoản 1" resolved
    assert m["menh_de"]["9002.2.b"].get("he_qua_so")  # the atom states a number, so it implies it


def test_residual_khoan_is_the_negation():
    m = _model("9003", MURDER)
    k2 = show(m["khoan"][1]["guard"], m["menh_de"], m["dai_luong"])
    assert k2.startswith("([9003.hv] ∧ ¬(")
    assert [k["so"] for k in m["khoan"]] == [1, 2]  # khoản 3 is preparation


def test_inline_alternatives_in_khoan_1_do_not_cap_later_khoan():
    m = _model("9004", LOAN)
    assert set(a for a in m["menh_de"] if ".ct" in a) == {"9004.1.ct1"}
    r = evaluate_article(m, {"9004.hv": True}, {"9004.q1": (150e6, 150e6)})
    assert r["khoan_ap_dung"] == 2
    # khoản 2 needs the crime constituted: an amount, or the prior violation of khoản 1
    base = show(m["co_ban"], m["menh_de"], m["dai_luong"])
    assert "9004.q1 ≥ 30.000.000" in base and "[9004.1.ct1]" in base


def test_act_list_of_khoan_1_is_part_of_every_guard():
    m = _model("9005", BREACH)
    assert m["menh_de"]["9005.hv"]["text"] == "Người nào … chiếm đoạt tài sản của người khác"
    for k in m["khoan"]:
        assert "([9005.1.a] ∨ [9005.1.b])" in show(k["guard"], m["menh_de"], m["dai_luong"])
    # a loan not repaid, with neither act stated, is not yet the crime
    r = evaluate_article(m, {"9005.hv": True}, {"9005.q1": (80e6, 80e6)})
    assert r["khoan_ap_dung"] is None and r["co_ban"] == OPEN
    r = evaluate_article(m, {"9005.hv": True, "9005.1.a": True}, {"9005.q1": (80e6, 80e6)})
    assert r["khoan_ap_dung"] == 2


def test_smtlib_export():
    text = smtlib(_model("9001", THEFT))
    assert "(declare-fun m_9001.hv () Bool)" in text and "khoan_9001_2" in text


# ------------------------------------------------------------------ solver

def test_three_valued_khoan_status():
    m = _model("9001", THEFT)
    r = evaluate_article(m, {"9001.hv": True}, {"9001.q1": (60e6, 60e6)})
    assert r["khoan_ap_dung"] == 2 and r["khoan_mo_nang_hon"] == []
    assert [k["trang_thai"] for k in r["khoan"]] == [EXCLUDED, PROVEN, EXCLUDED]
    r = evaluate_article(m, {"9001.hv": True}, {"9001.q1": (3e6, 3e6)})
    assert r["khoan_ap_dung"] == 1 and r["khoan_mo_nang_hon"] == [2]  # "Có tổ chức" not said
    # below the threshold, prior violation unknown: the crime itself is open
    r = evaluate_article(m, {"9001.hv": True}, {"9001.q1": (1.5e6, 1.5e6)})
    assert r["khoan_ap_dung"] is None and r["co_ban"] == OPEN
    # ... and excluded when the question says there is none
    r = evaluate_article(m, {"9001.hv": True, "9001.1.a": False, "9001.1.b": False}, {"9001.q1": (1.5e6, 1.5e6)})
    assert r["co_ban"] == EXCLUDED
    # aggravating circumstance without the crime being constituted proves nothing
    r = evaluate_article(m, {"9001.hv": True, "9001.2.a": True}, {"9001.q1": (1e6, 1e6)})
    assert r["khoan_ap_dung"] is None


def test_interval_from_two_readings_leaves_the_khoan_open():
    m = _model("9001", THEFT)
    r = evaluate_article(m, {"9001.hv": True}, {"9001.q1": (30e6, 90e6)})
    assert r["khoan_ap_dung"] is None
    assert {k["so"]: k["trang_thai"] for k in r["khoan"]} == {1: OPEN, 2: OPEN, 3: EXCLUDED}


def test_unsat_core_drops_the_label_that_contradicts_a_quoted_number():
    m = _model("9002", INJURY)
    # extractor says "02 người, mỗi người 11-30%" but the quoted figure is 45%
    r = evaluate_article(m, {"9002.hv": True, "9002.2.b": True}, {"9002.q2": (45.0, 45.0)})
    assert r["da_bo_vi_mau_thuan"] == ["menh_de:9002.2.b"] and not r["mau_thuan_chua_giai"]


# ------------------------------------------------------------------ extractors

QUESTION = "Anh tôi lấy trộm chiếc xe máy trị giá 60 triệu của hàng xóm, đây là lần đầu. Anh bị phạt mấy năm tù?"


def test_number_must_be_written_in_the_quote():
    assert L.number_supported(60e6, "trị giá 60 triệu")
    assert L.number_supported(3.5e6, "3 triệu 500 nghìn")
    assert L.number_supported(1500, "khoảng 1,5 kg")
    assert not L.number_supported(70e6, "trị giá 60 triệu")


def _fake(by_role, calls=None):
    def gen(prompt, max_tokens=None, think=None):
        role = "kiem_sat" if "KIỂM SÁT VIÊN" in prompt else "bao_chua"
        if calls is not None:
            calls.append(role)
        out = by_role[role]
        return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
    return gen


def _use_theft(monkeypatch):
    from vn_legal_graph.reasoning import engine as E

    monkeypatch.setattr(L, "article_structure", lambda g, e: THEFT if e == "9001" else None)
    monkeypatch.setattr(E, "article_structure", lambda g, e: THEFT if e == "9001" else None)
    L._models.clear()


def test_merge_needs_both_sides_against_the_accused(monkeypatch):
    _use_theft(monkeypatch)
    pro = {"van_de_hoi": ["khung_hinh_phat"],
           "menh_de": [{"ma": "9001.hv", "ket_qua": "dung", "trich": "lấy trộm chiếc xe máy", "do_tin_cay": 0.9},
                       {"ma": "9001.2.a", "ket_qua": "dung", "trich": "lấy trộm", "do_tin_cay": 0.6}],
           "dai_luong": [{"ma": "9001.q1", "gia_tri": 60000000, "trich": "trị giá 60 triệu", "do_tin_cay": 0.9}]}
    dfn = {"van_de_hoi": ["khung_hinh_phat"],
           "menh_de": [{"ma": "9001.hv", "ket_qua": "dung", "trich": "lấy trộm chiếc xe máy", "do_tin_cay": 0.9},
                       {"ma": "9001.1.a", "ket_qua": "sai", "trich": "đây là lần đầu", "do_tin_cay": 0.8}],
           "dai_luong": [{"ma": "9001.q1", "gia_tri": 70000000, "trich": "trị giá 70 triệu", "do_tin_cay": 0.9}]}
    calls = []
    r = L.run_l4l(None, QUESTION, ["9001"], (2026, 12), "tháng 12/2026", _fake({"kiem_sat": pro, "bao_chua": dfn}, calls))
    assert calls == ["kiem_sat", "bao_chua"]
    d = r["l4l"]["dieu"]["9001"]
    assert d["menh_de"] == {"9001.hv": True, "9001.1.a": False}  # 2.a one-sided -> unknown; 1.a favourable -> kept
    assert r["l4l"]["mot_ben"] == ["9001.2.a"]
    assert any("70000000" in x for x in r["l4l"]["bo_loai"]["bao_chua"])  # 70 triệu is not in the question
    assert d["khoan_ap_dung"] == 2
    text = L.render_l4l(r)
    assert "Áp dụng khoản 2 Điều 9001: tù từ 02 năm đến 07 năm" in text and "bộ giải Z3" in text


def test_dispute_and_retry_on_bad_json(monkeypatch):
    _use_theft(monkeypatch)
    good = {"menh_de": [{"ma": "9001.hv", "ket_qua": "dung", "trich": "lấy trộm chiếc xe máy", "do_tin_cay": 0.9},
                        {"ma": "9001.2.a", "ket_qua": "dung", "trich": "lấy trộm chiếc xe máy", "do_tin_cay": 0.9}]}
    dfn = {"menh_de": [{"ma": "9001.2.a", "ket_qua": "sai", "trich": "đây là lần đầu", "do_tin_cay": 0.9}]}
    seq = iter(["không phải json", json.dumps(dfn, ensure_ascii=False)])
    gen = lambda p, max_tokens=None, think=None: (json.dumps(good, ensure_ascii=False) if "KIỂM SÁT VIÊN" in p
                                                 else next(seq))
    r = L.run_l4l(None, QUESTION, ["9001"], (2026, 12), "tháng 12/2026", gen)
    assert not r["json_loi"]
    assert [d["ma"] for d in r["l4l"]["tranh_chap"]] == ["9001.2.a"]
    assert any("Hai bên hiểu khác nhau" in f["du_kien"] for f in r["facts"])


def test_missing_facts_are_asked(monkeypatch):
    _use_theft(monkeypatch)
    side = {"van_de_hoi": ["khung_hinh_phat"],
            "menh_de": [{"ma": "9001.hv", "ket_qua": "dung", "trich": "lấy trộm chiếc xe máy", "do_tin_cay": 0.9}]}
    r = L.run_l4l(None, QUESTION, ["9001"], (2026, 12), "tháng 12/2026", _fake({"kiem_sat": side, "bao_chua": side}))
    assert r["missing"] and "trị giá" in r["missing"][0]
    assert r["steps"][0]["trang_thai"] == "thiếu dữ kiện"


def test_prompts_flags_and_presets():
    for text in (L4L_EXTRACT_PROMPT, L4L_ROLE_PROSECUTOR, L4L_ROLE_DEFENSE):
        assert not [h for h in DEV_HINTS + COPIED if h.lower() in text.lower()]
    assert DEFAULTS["l4l_engine"] is False
    assert REASONING_PRESETS["full_l4l"]["l4l_engine"] is True and not REASONING_PRESETS["full_l4l"].get("dev_rules")


@pytest.mark.skipif(not os.path.exists("outputs/hierargraph.pkl"), reason="graph pickle not available")
def test_every_crime_article_of_the_graph_passes_lint_and_selftest():
    from vn_legal_graph.graph.graph_db import HierarGraph
    from vn_legal_graph.reasoning.engine import _PROCESSED_BLHS, _processed_articles, article_structure

    g = HierarGraph.load("outputs/hierargraph.pkl")
    bad = {}
    for e, a in _processed_articles(str(_PROCESSED_BLHS)).items():
        if not a.get("title", "").startswith("Tội"):
            continue
        art = article_structure(g, e)
        m = formalize_article(e, art)
        if m.get("ok") and (lint(m, art) or selftest(m)):
            bad[e] = lint(m, art) + selftest(m)
    assert not bad


# ------------------------------------------------------------------ numbers written loosely, ages by code

def test_shorthand_amounts():
    assert L.quote_numbers("lô đất bán 3 tỉ5") == [3.5e9]
    assert L.quote_numbers("hết 41tr200 tiền hàng") == [41.2e6]
    assert L.quote_numbers("15tr5, trả trước") == [15.5e6]
    assert L.quote_numbers("2 tuần trước") == [2.0]  # "tr" of "trước" is not a unit
    assert L.number_supported(3.5e9, "gần 3 tỉ5") and L.number_supported(41.2e6, "41tr200")


def test_estimates_become_intervals():
    near = L.value_interval(2e8, "gần 200tr", "gần 200tr")
    assert near[2] == "gần" and near[0] == pytest.approx(1.8e8) and 1.99e8 < near[1] < 2e8
    assert L.value_interval(5e7, "khoảng 50 triệu", "")[:2] == pytest.approx((4.5e7, 5.5e7))
    over = L.value_interval(2e8, "hơn 200 triệu", "")
    assert over[0] > 2e8 and over[1] == L.INF
    assert L.value_interval(6e7, "trị giá 60 triệu", QUESTION) == (6e7, 6e7, None)
    # the quote holds only the number; the word before it is in the question
    assert L.value_interval(2e8, "200tr qua 5 lần", "Tôi đã chuyển cho nó gần 200tr qua 5 lần")[2] == "gần"
    assert L._iv_text(*near[:2], "đồng") == "từ 180.000.000 đến dưới 200.000.000 đồng"
    assert L._iv_text(*over[:2], "đồng") == "trên 200.000.000 đồng"


def test_estimate_decides_the_khoan_only_when_it_does_not_cross_a_threshold():
    from vn_legal_graph.reasoning.solver import open_items

    m = _model("9001", THEFT)
    near = L.value_interval(2e8, "gần 200 triệu", "")[:2]
    assert evaluate_article(m, {"9001.hv": True}, {"9001.q1": near})["khoan_ap_dung"] == 2
    over = L.value_interval(2e8, "hơn 200 triệu", "")[:2]
    assert evaluate_article(m, {"9001.hv": True}, {"9001.q1": over})["khoan_ap_dung"] == 3
    about = L.value_interval(5e7, "khoảng 50 triệu", "")[:2]
    assert evaluate_article(m, {"9001.hv": True}, {"9001.q1": about})["khoan_ap_dung"] is None
    guard2 = next(k["guard"] for k in m["khoan"] if k["so"] == 2)
    assert open_items(m, guard2, {}, {"9001.q1": about})[1] == ["9001.q1"]  # 50 triệu lies inside: ask
    assert open_items(m, guard2, {}, {"9001.q1": near})[1] == []


RAPE = {"title": "Tội hiếp dâm", "khoan": [
    {"so": 1, "text": "Người nào dùng vũ lực giao cấu trái với ý muốn của nạn nhân, thì bị phạt tù từ 02 năm đến 07 năm."},
    {"so": 2, "text": "Phạm tội thuộc một trong các trường hợp sau đây, thì bị phạt tù từ 07 năm đến 15 năm:",
     "diem": [{"ky_hieu": "a", "text": "Có tổ chức;"},
              {"ky_hieu": "b", "text": "Đối với người từ đủ 13 tuổi đến dưới 16 tuổi."}]}]}


def test_age_words_and_dates():
    assert L.age_conditions("Đối với người từ đủ 13 tuổi đến dưới 16 tuổi.") == [(13, 16.0)]
    assert L.age_conditions("Người nào đủ 18 tuổi trở lên mà giao cấu với người dưới 16 tuổi") == [(18, L.INF), (0, 16.0)]
    assert L._age_evidence(["em sinh ngày 03-02-2011"])[:2] == ("sinh", (2011, 2, 3))
    assert L._age_evidence(["bé (sinh vào tháng 1/2009)"])[:2] == ("sinh", (2009, 1, None))
    assert L._age_evidence(["con 14 tuổi", "bạn trai 18tuoi"]) is None  # two people: not decided by code
    assert L._age_evidence(["phát sinh năm 2024"]) is None
    lo, hi, _ = L.act_window({}, "nay đã có thai 2 tháng", (2026, 12))
    assert (lo, hi) == ((2026, 9, None), (2026, 11, None))


def _use(monkeypatch, entry, art):
    from vn_legal_graph.reasoning import engine as E

    monkeypatch.setattr(L, "article_structure", lambda g, e: art if e == entry else None)
    monkeypatch.setattr(E, "article_structure", lambda g, e: art if e == entry else None)
    L._models.clear()


def test_victim_age_is_computed_from_the_birth_date(monkeypatch):
    _use(monkeypatch, "9006", RAPE)
    q = ("Em gái tôi sinh ngày 03/02/2011, bị một người dùng vũ lực ép quan hệ, nay em đã có thai 2 tháng. "
         "Người đó bị phạt bao nhiêu năm?")
    side = {"van_de_hoi": ["khung_hinh_phat"],
            "menh_de": [{"ma": "9006.hv", "ket_qua": "dung", "trich": "dùng vũ lực ép quan hệ", "do_tin_cay": 0.9},
                        {"ma": "9006.2.b", "ket_qua": "sai", "trich": "sinh ngày 03/02/2011", "do_tin_cay": 0.9}]}
    r = L.run_l4l(None, q, ["9006"], (2026, 12), "tháng 12/2026", _fake({"kiem_sat": side, "bao_chua": side}))
    note = r["l4l"]["tuoi_tinh_bang_code"][0]
    assert note["ma"] == "9006.2.b" and note["code"] is True and "15 tuổi" in note["can_cu"]
    assert r["l4l"]["dieu"]["9006"]["khoan_ap_dung"] == 2  # both LLM sides said "sai"; 15 is in [13, 16)
    # without the time of the act the age then is only known to be at most 15-16: left open
    q2 = "Em gái tôi sinh năm 2010, bị một người dùng vũ lực ép quan hệ. Người đó bị phạt bao nhiêu năm?"
    side2 = {**side, "menh_de": [side["menh_de"][0], {**side["menh_de"][1], "ket_qua": "dung", "trich": "sinh năm 2010"}]}
    r2 = L.run_l4l(None, q2, ["9006"], (2026, 12), "tháng 12/2026", _fake({"kiem_sat": side2, "bao_chua": side2}))
    assert r2["l4l"]["tuoi_tinh_bang_code"][0]["code"] is None
    assert r2["l4l"]["dieu"]["9006"]["khoan_ap_dung"] == 1


def test_stated_age_of_the_accused_must_be_in_its_quote():
    raw = {"tuoi": {"gia_tri": 16, "luc": "hien_tai", "trich": "bé trai 17 tuổi"}}
    v = L.validate_extraction(raw, "Cháu có bầu, bé trai 17 tuổi giờ phải làm sao?", [])
    assert "tuoi" not in v["general"] and any(x.startswith("tuoi:") for x in v["bo_loai"])


def test_fact_in_the_wrong_shape_is_dropped_not_fatal():
    raw = {"tuoi": [{"gia_tri": 17, "trich": "17 tuổi"}, {"gia_tri": 15, "trich": "15 tuổi"}],
           "chu_the": "ca_nhan"}
    v = L.validate_extraction(raw, "bạn trai 17 tuổi, bạn gái 15 tuổi", [])
    assert "tuoi" not in v["general"] and any(x.startswith("tuoi: không đúng dạng") for x in v["bo_loai"])
