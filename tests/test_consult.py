"""JurisMA-style consultation reasoning (reasoning/consult.py) and its wiring
into the pipeline. No LLM, no network; situations written for the tests."""
import json

from tests.test_no_dev_rules import COPIED, DEV_HINTS
from tests.test_reasoning_pipeline import _fake_embed, _graph_for_reasoning
from vn_legal_graph.prompts.vi import CONSULT_ELEMENTS_PROMPT, CONSULT_LAW_SEARCH_PROMPT, CONSULT_REVISE_NOTE
from vn_legal_graph.qa.pipeline import DEFAULTS, REASONING_PRESETS, answer_question
from vn_legal_graph.reasoning.query_graph import problems
from vn_legal_graph.reasoning.consult import clean_elements, extract_elements, plan_law_search, render_elements

SHEET = {
    "nhan_vat": [{"vai": "người hỏi", "thong_tin": "bị kết án 15 tháng tù"}, {"vai": None, "thong_tin": None}],
    "su_kien": [{"hanh_vi": "đã chấp hành 5 tháng", "thoi_diem": None, "hau_qua_so_lieu": "5/15 tháng"}],
    "quan_he": [],
    "giai_doan_xu_ly": "đang thi hành án",
    "nguoi_hoi_muon": ["biết có được xét giảm án không"],
    "tinh_tiet_then_chot": ["thời gian đã chấp hành", "thời gian đã chấp hành"],
    "van_de_phap_ly": ["điều kiện xét giảm thời hạn chấp hành án"],
    "con_thieu": ["kết quả cải tạo", "có bồi thường xong chưa", "x", "y"],
}


def test_sheet_is_cleaned_and_rendered_as_context_only():
    el = clean_elements(SHEET)
    assert len(el["nhan_vat"]) == 1 and el["tinh_tiet_then_chot"] == ["thời gian đã chấp hành"]
    assert len(el["con_thieu"]) == 3
    text = render_elements(el)
    assert text.startswith("PHIẾU YẾU TỐ TÌNH HUỐNG") and "không phải kết luận pháp lý" in text
    assert "Tình tiết còn thiếu: kết quả cải tạo" in text and "trả lời theo từng trường hợp" in text
    assert render_elements(clean_elements({})) == ""
    assert render_elements({**el, "_json_loi": True}) == ""


def test_extract_elements_and_bad_json():
    el = extract_elements("q", lambda p, max_tokens=None, think=None: json.dumps(SHEET, ensure_ascii=False))
    assert el["_json_loi"] is False and el["giai_doan_xu_ly"] == "đang thi hành án"
    assert extract_elements("q", lambda p, max_tokens=None, think=None: "không")["_json_loi"] is True


def test_law_search_plan_is_parsed_and_bounded():
    reply = json.dumps({"can_them": [
        {"van_ban": "bltths", "dieu": "369", "noi_dung": "thủ tục"},
        {"van_ban": "Luật lạ", "dieu": "abc", "noi_dung": "điều kiện giảm thời hạn chấp hành án"},
        {"van_ban": "BLHS", "dieu": None, "noi_dung": ""},
        {"van_ban": "BLHS", "dieu": 63, "noi_dung": "a"}, {"van_ban": "BLHS", "dieu": 64, "noi_dung": "b"}]})
    plan = plan_law_search("q", "", ["BLHS Điều 63"], "nháp", lambda p, max_tokens=None, think=None: reply)
    assert plan["can_them"][0] == {"van_ban": "BLTTHS", "dieu": "369", "noi_dung": "thủ tục"}
    assert plan["can_them"][1]["van_ban"] is None and plan["can_them"][1]["dieu"] is None
    assert len(plan["can_them"]) == 3 and plan["_json_loi"] is False


def test_prompts_carry_no_development_hints_and_flags_default_off():
    text = (CONSULT_ELEMENTS_PROMPT + CONSULT_LAW_SEARCH_PROMPT + CONSULT_REVISE_NOTE).lower()
    assert not [h for h in DEV_HINTS + COPIED if h.lower() in text]
    assert DEFAULTS["consult_elements"] is False and DEFAULTS["draft_law_search"] is False
    preset = REASONING_PRESETS["full_tu_van"]
    assert REASONING_PRESETS["full_l4l_tu_van"] == {**preset, "l4l_engine": True}
    assert preset["consult_elements"] and preset["draft_law_search"] and not preset.get("dev_rules")


QUESTION = "Người bị kết án 15 tháng tù đã chấp hành 5 tháng thì có được xét giảm án không?"


def test_pipeline_puts_the_sheet_in_the_answer_prompt_and_rewrites_after_law_search():
    import numpy as np

    g = _graph_for_reasoning()

    def add_late_article():
        # The tiny graph is retrieved whole, so the article only the draft-driven
        # search can bring is added when that search runs.
        g.add_node("law:thahs:999", "Law", embedding=np.array([0.0, 0.0, -1.0], dtype=np.float32), entry=999,
                   suffix="", bo_luat="THAHS", description="Điều 999. Quy định thử nghiệm\nNội dung thử.",
                   title="Quy định thử nghiệm")
    prompts = []

    def fake(prompt, max_tokens=None, think=None):
        prompts.append(prompt)
        if "lập PHIẾU YẾU TỐ của tình huống" in prompt:
            return json.dumps(SHEET, ensure_ascii=False)
        if "Bạn kiểm tra căn cứ pháp lý của một bản nháp" in prompt:
            add_late_article()
            return json.dumps({"can_them": [{"van_ban": "THAHS", "dieu": 999, "noi_dung": "quy định thử"},
                                            {"van_ban": "BLHS", "dieu": 70, "noi_dung": "x"}]})
        if "diễn đạt lại câu hỏi" in prompt:
            return "Người bị kết án phạt tù đã chấp hành một phần hình phạt hỏi điều kiện giảm án."
        if "tối đa ba tội danh" in prompt:
            return "[]"
        if "KHÔNG gắn riêng với một tội" in prompt:
            return '[{"van_de": "giảm mức hình phạt đã tuyên", "trich": "xét giảm án"}]'
        if "Đánh giá tình huống" in prompt:
            return "true"
        if "Coverage Critic" in prompt:
            return '{"du_can_cu": true, "van_de_thieu": [], "tool_calls": []}'
        if "Verification Planner" in prompt:
            return '{"cau_hoi_kiem_chung": []}'
        if "đối chiếu văn bản luật ĐỘC LẬP" in prompt:
            return '{"ket_qua": []}'
        if "So sánh CÂU TRẢ LỜI NHÁP" in prompt:
            return '{"co_mau_thuan": false, "loi_can_sua": []}'
        if "suy_luan_irac" in prompt:
            return json.dumps({
                "suy_luan_irac": {"van_de": "Giảm án", "yeu_to_cau_thanh": "-", "gia_thuyet_doi_lap": "-"},
                "cau_tra_loi": " ".join(["Người bị kết án đã chấp hành một phần ba thời hạn có thể được xét giảm theo Điều 63 BLHS."] * 4),
                "toi_danh": [],
                "dieu_luat": [{"luat": "BLHS", "dieu": "63", "khoan": "1", "diem": "", "trich_dan": ""}],
            }, ensure_ascii=False)
        raise AssertionError(f"Unexpected prompt: {prompt[:90]}")

    out = answer_question(g, QUESTION, fake, _fake_embed, cfg=REASONING_PRESETS["full_tu_van"])
    answer_prompts = [p for p in prompts if "suy_luan_irac" in p]
    assert answer_prompts and all("PHIẾU YẾU TỐ TÌNH HUỐNG" in p for p in answer_prompts)
    assert out["phieu_yeu_to"]["giai_doan_xu_ly"] == "đang thi hành án"
    ls = out["tim_luat_theo_nhap"]
    assert [n["dieu"] for n in ls["can_them"]] == ["999", "70"]
    assert len(ls["added"]) == 1 and ls["added"][0].endswith("Điều 999")  # Điều 70 was already shown
    assert ls["revised"] is True
    revise = [p for p in answer_prompts if "BẢN NHÁP TRƯỚC" in p]
    assert len(revise) == 1 and "Điều 999. Quy định thử nghiệm" in revise[0]
    assert ls["added"][0] in out["dieu_dung_de_tra_loi"] and len(out["dieu_dung_de_tra_loi"]) > 1
    qg = out["do_thi_truy_van"]  # built from the sheet and the articles of the final prompt
    assert problems(qg) == []
    assert [n["nhan"] for n in qg["nut"] if n["loai"] == "DieuLuat"] == out["dieu_dung_de_tra_loi"]
    assert all(g.node(n["id"]) for n in qg["nut"] if n["loai"] == "DieuLuat")
    assert [e["den"] for e in qg["canh"] if e["loai"] == "trich_dan"] == ["law:63"]


def test_full_preset_unchanged_by_the_new_flags():
    g = _graph_for_reasoning()
    seen = []

    def fake(prompt, max_tokens=None, think=None):
        seen.append(prompt)
        if "lập PHIẾU YẾU TỐ" in prompt or "căn cứ pháp lý của một bản nháp" in prompt:
            raise AssertionError("consult step ran with the flags off")
        if "suy_luan_irac" in prompt:
            return json.dumps({"suy_luan_irac": {}, "cau_tra_loi": " ".join(["Trả lời theo Điều 63 BLHS."] * 10),
                               "toi_danh": [], "dieu_luat": [{"luat": "BLHS", "dieu": "63", "khoan": "", "diem": "", "trich_dan": ""}]})
        if "diễn đạt lại câu hỏi" in prompt:
            return "Hỏi về giảm án."
        if "tối đa ba tội danh" in prompt:
            return "[]"
        if "KHÔNG gắn riêng với một tội" in prompt:
            return "[]"
        if "Đánh giá tình huống" in prompt:
            return "true"
        if "Coverage Critic" in prompt:
            return '{"du_can_cu": true, "van_de_thieu": [], "tool_calls": []}'
        return "{}"

    out = answer_question(g, QUESTION, fake, _fake_embed, cfg=REASONING_PRESETS["full"])
    assert out["phieu_yeu_to"] is None and out["tim_luat_theo_nhap"] is None and out["do_thi_truy_van"] is None
    assert not any("PHIẾU YẾU TỐ TÌNH HUỐNG" in p for p in seen)
