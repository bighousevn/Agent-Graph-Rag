"""--route-vote, --sentencing-articles and --article-notes through the whole pipeline. No LLM,
no network; situations written for the tests."""
import json

import numpy as np

from tests.test_reasoning_pipeline import _fake_embed, _graph_for_reasoning
from vn_legal_graph.qa.pipeline import REASONING_PRESETS, ROUTE_VOTE_KEEP, answer_question


def _graph():
    g = _graph_for_reasoning()
    for n, title in ((51, "Các tình tiết giảm nhẹ trách nhiệm hình sự"), (52, "Các tình tiết tăng nặng trách nhiệm hình sự")):
        text = f"Điều {n}. {title}\n1. Nội dung thử nghiệm."
        g.add_node(f"law:{n}", "Law", embedding=np.array([0.0, 0.0, 0.1], dtype=np.float32), entry=n, suffix="",
                   bo_luat="BLHS", description=text, title=text.split("\n", 1)[0])
    return g


def _llm(prompts, judge="false"):
    def fake(prompt, max_tokens=None, think=None):
        prompts.append(prompt)
        if "suy_luan_irac" in prompt:
            return json.dumps({"suy_luan_irac": {}, "cau_tra_loi": " ".join(["Trả lời theo Điều 63 BLHS."] * 10),
                               "toi_danh": [], "dieu_luat": [{"luat": "BLHS", "dieu": "63", "khoan": "", "diem": "", "trich_dan": ""}]})
        if "diễn đạt lại câu hỏi" in prompt:
            return "Hỏi về giảm án."
        if "tối đa ba tội danh" in prompt or "KHÔNG gắn riêng với một tội" in prompt:
            return "[]"
        if "Đánh giá tình huống" in prompt:
            return judge
        if "Coverage Critic" in prompt:
            return '{"du_can_cu": true, "van_de_thieu": [], "tool_calls": []}'
        return "{}"
    return fake


ASKS_PUNISHMENT = "Người bị phạt 15 tháng tù muốn xin giảm án thì mức hình phạt còn bao nhiêu?"
OTHER = "Người bị kết án muốn nộp đơn xin xóa án tích thì gửi cho cơ quan nào?"
CFG = {**REASONING_PRESETS["full"], "use_adaptive_hop2": False, "use_ppr_links": False, "max_candidates": 4, "general_slots": 1,
       "title_search_all": 1, "top_k_laws_text": 1}


def test_sentencing_articles_shown_only_for_punishment_questions():
    shown = {}
    for q in (ASKS_PUNISHMENT, OTHER):
        for on in (False, True):
            out = answer_question(_graph(), q, _llm([]), _fake_embed, cfg={**CFG, "sentencing_articles": on})
            shown[q, on] = out["dieu_dung_de_tra_loi"]
    assert shown[ASKS_PUNISHMENT, True][-2:] == ["BLHS Điều 51", "BLHS Điều 52"]
    assert "BLHS Điều 52" not in shown[ASKS_PUNISHMENT, False]
    assert shown[OTHER, True] == shown[OTHER, False]


def test_route_vote_prompt_does_not_call_rejected_general_articles_unmet():
    for keep, expected in ((0, True), (ROUTE_VOTE_KEEP, False)):
        prompts = []
        out = answer_question(_graph(), ASKS_PUNISHMENT, _llm(prompts), _fake_embed, cfg={**CFG, "rejected_by_routes": keep})
        answer = [p for p in prompts if "suy_luan_irac" in p]
        assert out["dieu_dung_de_tra_loi"] and answer
        assert ("(chỉ tham khảo): không thỏa mãn" in answer[0]) is expected


def _cite(*arts):
    return [{"luat": "BLHS", "dieu": a, "khoan": "", "diem": "", "trich_dan": ""} for a in arts]


def test_note_issues_compare_the_notes_with_the_citations():
    from vn_legal_graph.reasoning.verifier import note_issues

    shown = {"BLHS Điều 63": "", "BLHS Điều 51": "", "BLHS Điều 70": ""}
    notes = [{"dieu": "[BLHS Điều 63]", "vai_tro": "áp dụng", "ly_do": ""}, {"dieu": "BLHS Điều 51", "vai_tro": "Áp dụng"},
             {"dieu": "BLHS Điều 70", "vai_tro": "liên quan"}, {"dieu": "BLHS Điều 999", "vai_tro": "áp dụng"}, "x"]
    issues = note_issues({"xet_tung_dieu": notes, "dieu_luat": _cite("63")}, shown)
    assert len(issues) == 1 and "BLHS Điều 51" in issues[0]
    assert not any(a in issues[0] for a in ("Điều 63", "Điều 70", "Điều 999"))
    assert note_issues({"xet_tung_dieu": notes, "dieu_luat": _cite("63", "51")}, shown) == []
    assert note_issues({"dieu_luat": []}, shown) == []  # flag off: no notes in the answer


def test_article_notes_ask_for_notes_and_retry_once_on_a_missing_citation():
    def run(on):
        prompts = []
        base = _llm(prompts)

        def fake(prompt, max_tokens=None, think=None):
            if "suy_luan_irac" not in prompt:
                return base(prompt, max_tokens=max_tokens, think=think)
            prompts.append(prompt)
            fixed = "LƯU Ý CẦN SỬA LẠI" in prompt
            return json.dumps({
                "xet_tung_dieu": [{"dieu": "BLHS Điều 63", "vai_tro": "áp dụng"}, {"dieu": "BLHS Điều 51", "vai_tro": "áp dụng"}],
                "cau_tra_loi": " ".join(["Trả lời theo Điều 63 và Điều 51 BLHS."] * 6), "toi_danh": [],
                "dieu_luat": _cite("63", "51") if fixed else _cite("63")}, ensure_ascii=False)

        out = answer_question(_graph(), ASKS_PUNISHMENT, fake, _fake_embed,
                              cfg={**CFG, "sentencing_articles": True, "article_notes": on, "use_cove_verifier": False})
        return out, [p for p in prompts if "suy_luan_irac" in p]

    out, prompts = run(True)
    assert '"xet_tung_dieu"' in prompts[0] and "120-300 từ" in prompts[0] and "80-200 từ" not in prompts[0]
    assert len(prompts) == 2 and [c["dieu"] for c in out["tra_loi"]["dieu_luat"]] == ["63", "51"]
    _, prompts = run(False)
    assert '"xet_tung_dieu"' not in prompts[0].split("LƯU Ý CẦN SỬA LẠI")[0] and "80-200 từ" in prompts[0]
