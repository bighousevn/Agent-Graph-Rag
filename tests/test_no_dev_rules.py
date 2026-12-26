"""With DEFAULTS["dev_rules"] off (every reported run), nothing written from
the errors on the 106 graded development questions reaches the LLM or the
graph walk (docs/AUDIT_2026-12-21_paper_readiness.md, sections 10-11)."""
import glob
import json

import numpy as np

from tests.test_reasoning_pipeline import _fake_embed, _graph_for_reasoning
from vn_legal_graph.prompts.vi import (
    LEGAL_ISSUES_PROMPT_PRE_DEV,
    QA_ANSWER_PROMPT_PRE_DEV,
    QA_REWRITE_PROMPT_PRE_DEV,
)
from vn_legal_graph.qa.pipeline import DEFAULTS, REASONING_PRESETS, answer_question, prompt_templates
from vn_legal_graph.reasoning.planner import run_adaptive_hop2
from vn_legal_graph.reasoning.verifier import deterministic_legal_issues, should_trigger_cove

# Hints taken from errors on the development questions: answer-prompt rules
# added after 2026-11-25, symbolic facts, IRAC example pairs, the critic's
# article hints and the CoVe error lists.
DEV_HINTS = (
    "gia hạn tạm giam", "số tháng mang thai", "khởi kiện vụ án hình sự", "người nào đủ 18 tuổi trở lên",
    "kiem_tra_so_lieu", "KIỂM CHỨNG SỐ LIỆU", "[Thẩm quyền tố tụng]", "[Quy tắc Điều 51 BLHS]",
    "[Phân biệt", "[Toán học Điều 63", "[Thời hạn Điều 333", "[Tính tuổi]", "đánh bạc Đ321",
    "giấy tờ thật Đ342", "cố ý Đ134", "1/3 mức án", "thẩm quyền truy tố", "khoản 4 Điều 17",
    "sai Điều 155 BLTTHS", "sai độ tuổi", "thời hạn tố giác Đ147", "thăm gặp Đ22", "xóa án tích Đ69",
)
# Phrases copied from development questions (they were in committed rule code).
COPIED = ("ngâm đơn", "ỉm hồ sơ", "bố là bệnh binh", "cướp tiệm vàng", "sơ hở rồi bỏ chạy", "bằng thpt giả",
          "quýnh", "súc phạm danh dự", "đá ngã xe")

QUESTION = "Người bị kết án 3 năm tù đã chấp hành 1 năm thì có được xét giảm án không?"


def test_dev_rules_off_by_default_and_in_every_preset():
    assert DEFAULTS["dev_rules"] is False
    assert all(not p.get("dev_rules") for p in REASONING_PRESETS.values())
    assert prompt_templates(DEFAULTS) == {
        "answer": QA_ANSWER_PROMPT_PRE_DEV, "rewrite": QA_REWRITE_PROMPT_PRE_DEV, "issues": LEGAL_ISSUES_PROMPT_PRE_DEV,
    }


def test_no_development_hint_reaches_any_prompt_in_the_full_preset():
    g = _graph_for_reasoning()
    prompts = []

    def fake(prompt, max_tokens=None, think=None):
        prompts.append(prompt)
        if "diễn đạt lại câu hỏi" in prompt:
            return "Người bị kết án phạt tù đã chấp hành một phần hình phạt hỏi điều kiện giảm án."
        if "tối đa ba tội danh" in prompt:
            return "[]"
        if "KHÔNG gắn riêng với một tội" in prompt:
            return '[{"van_de": "giảm mức hình phạt đã tuyên", "trich": "xét giảm án"}]'
        if "Đánh giá tình huống" in prompt:
            return "true"
        if "Coverage Critic" in prompt:
            return '{"du_can_cu": false, "van_de_thieu": ["x"], "tool_calls": [{"tool": "expand_law_deps"}]}'
        if "Verification Planner" in prompt:
            return '{"cau_hoi_kiem_chung": ["Điều kiện thời gian là gì?"]}'
        if "đối chiếu văn bản luật ĐỘC LẬP" in prompt:
            return '{"ket_qua": [{"cau_hoi": "Điều kiện?", "tra_loi_doc_lap": "Một phần ba thời hạn."}]}'
        if "So sánh CÂU TRẢ LỜI NHÁP" in prompt:
            return '{"co_mau_thuan": false, "loi_can_sua": []}'
        if "suy_luan_irac" in prompt:
            # Cites an article that was not shown: a generic citation issue, so
            # the retry and CoVe both run and their prompts are checked too.
            return json.dumps({
                "suy_luan_irac": {"van_de": "Giảm án", "yeu_to_cau_thanh": "-", "gia_thuyet_doi_lap": "-"},
                "cau_tra_loi": " ".join(["Người bị kết án có thể được xét giảm án theo Điều 63 và Điều 999 BLHS."] * 5),
                "toi_danh": [],
                "dieu_luat": [{"luat": "BLHS", "dieu": "999", "khoan": "", "diem": "", "trich_dan": ""}],
            }, ensure_ascii=False)
        raise AssertionError(f"Unexpected prompt: {prompt[:90]}")

    out = answer_question(g, QUESTION, fake, _fake_embed, cfg=REASONING_PRESETS["full"])
    assert out["dev_rules"] is False
    assert not out.get("kiem_chung_so_lieu")
    assert out["cove_verifier"]["triggered"] is True  # by the citation issue, not by a topic keyword
    blob = "\n".join(prompts)
    assert "Coverage Critic" in blob and "Verification Planner" in blob and "suy_luan_irac" in blob
    for phrase in DEV_HINTS + COPIED:
        assert phrase not in blob, phrase


def test_graph_walk_uses_only_statute_cross_references():
    g = _graph_for_reasoning()  # law:70 has LEGAL_DEP edges (curated) but no REFERS_TO
    clean = run_adaptive_hop2(g, QUESTION, ["law:70"], [], None, _fake_embed, np.array([0, 1, 0.0]),
                              use_llm_critic=False, dev_rules=False)
    dev = run_adaptive_hop2(g, QUESTION, ["law:70"], [], None, _fake_embed, np.array([0, 1, 0.0]),
                            use_llm_critic=False, dev_rules=True)
    assert clean["added"] == []
    assert dev["added"]  # the curated expungement cluster


def test_verifier_and_cove_gate_without_dev_rules():
    shown = {"BLHS Điều 173": "Điều 173. Tội trộm cắp tài sản\n1. Người nào trộm cắp tài sản..."}
    answer = {"cau_tra_loi": "Công an sẽ ra quyết định truy tố người lấy trộm theo Điều 173 BLHS.", "toi_danh": [],
              "dieu_luat": [{"luat": "BLHS", "dieu": "173", "khoan": "1", "diem": "", "trich_dan": "Người nào trộm cắp tài sản"}]}
    assert deterministic_legal_issues("Trộm xe đạp", answer, shown, dev_rules=False) == []
    assert deterministic_legal_issues("Trộm xe đạp", answer, shown, dev_rules=True)  # the "công an truy tố" rule
    q = "Bị án treo có được kháng cáo không?"  # dev topic keywords
    assert should_trigger_cove(q, answer, shown, [], dev_rules=False) == (False, "clean_skip")
    assert should_trigger_cove(q, answer, shown, [], dev_rules=True)[0] is True


def test_runtime_code_has_no_phrases_copied_from_development_questions():
    files = (glob.glob("vn_legal_graph/**/*.py", recursive=True) + glob.glob("app/*.py") + glob.glob("scripts/*.py")
             + ["modal_app.py", "modal_vllm_app.py", "modal_api_app.py"])
    hits = [(f, p) for f in files for p in COPIED if p in open(f, encoding="utf-8").read().lower()]
    assert hits == []
