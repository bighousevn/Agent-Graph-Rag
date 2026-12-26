import json
import numpy as np

from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.graph.legal_links import enrich_legal_links
from vn_legal_graph.qa.pipeline import REASONING_PRESETS, answer_question


def _fake_embed(text: str) -> np.ndarray:
    t = text.lower()
    if "giảm án" in t or "một phần ba" in t or "63" in t:
        return np.array([1.0, 0.0, 0.0], dtype=np.float32)
    if "xóa án tích" in t or "70" in t or "71" in t:
        return np.array([0.0, 1.0, 0.0], dtype=np.float32)
    return np.array([0.0, 0.0, 1.0], dtype=np.float32)


def _graph_for_reasoning() -> HierarGraph:
    g = HierarGraph()
    nodes = [
        ("law:63", "BLHS", 63, "Điều 63. Giảm mức hình phạt đã tuyên\n1. Người bị kết án phạt tù đã chấp hành được ít nhất một phần ba thời hạn thì có thể được xét giảm thời hạn chấp hành hình phạt.", [1.0, 0.0, 0.0]),
        ("law:70", "BLHS", 70, "Điều 70. Đương nhiên được xóa án tích\n2. Người bị kết án đương nhiên được xóa án tích sau 02 năm đối với phạt tù đến 05 năm.", [0.0, 1.0, 0.0]),
        ("law:71", "BLHS", 71, "Điều 71. Xóa án tích theo quyết định của Tòa án\nTheo Điều 369 BLTTHS.", [0.0, 0.9, 0.1]),
        ("law:bltths:369", "BLTTHS", 369, "Điều 369. Thủ tục xóa án tích\nNgười bị kết án gửi đơn theo Điều 71 BLHS.", [0.0, 0.95, 0.0]),
    ]
    for nid, code, entry, desc, emb in nodes:
        g.add_node(nid, "Law", embedding=np.array(emb, dtype=np.float32), entry=entry, suffix="", bo_luat=code, description=desc, title=desc.split("\n", 1)[0])
    enrich_legal_links(g)
    return g


def test_full_reasoning_preset_fixes_boundary_math_with_cove():
    g = _graph_for_reasoning()
    answer_calls = 0

    def fake_llm(prompt: str, max_tokens=None, think=None):
        nonlocal answer_calls
        if "diễn đạt lại câu hỏi" in prompt:
            return "Người bị tuyên án 15 tháng tù đã chấp hành 5 tháng có đủ điều kiện xét giảm án không."
        if "tối đa ba tội danh" in prompt:
            return "[]"
        if "KHÔNG gắn riêng với một tội" in prompt:
            return '[{"van_de": "giảm mức hình phạt đã tuyên", "trich": "xét giảm án"}]'
        if "Đánh giá tình huống" in prompt:
            return "true"
        if "Coverage Critic" in prompt:
            return '{"du_can_cu": true, "van_de_thieu": [], "tool_calls": []}'
        if "Verification Planner" in prompt:
            return '{"cau_hoi_kiem_chung": ["5 tháng trên 15 tháng đã đạt ít nhất 1/3 theo khoản 1 Điều 63 BLHS chưa?"]}'
        if "đối chiếu văn bản luật ĐỘC LẬP" in prompt:
            return '{"ket_qua": [{"cau_hoi": "5/15 >= 1/3?", "tra_loi_doc_lap": "Đúng, 5/15 = đúng 1/3, ĐÃ ĐẠT điều kiện về thời gian chấp hành lần đầu."}]}'
        if "So sánh CÂU TRẢ LỜI NHÁP" in prompt:
            return '{"co_mau_thuan": false, "loi_can_sua": []}'
        if "suy_luan_irac" in prompt:
            answer_calls += 1
            assert "5 >= 5 là ĐÃ ĐẠT" in prompt  # Symbolic brief injected!
            if answer_calls == 1:
                # First draft intentionally makes the STT 61 mistake -> Tier-1 guard catches it!
                return json.dumps({
                    "kiem_tra_so_lieu": "5/15 tháng",
                    "suy_luan_irac": {"van_de": "Giảm án", "yeu_to_cau_thanh": "Điều 63", "gia_thuyet_doi_lap": "Không"},
                    "cau_tra_loi": "Chồng bạn mới chấp hành 5 tháng trên tổng 15 tháng nên chưa đủ điều kiện 1/3 để xét giảm án lần đầu theo khoản 1 Điều 63 Bộ luật Hình sự hiện hành, do đó cần tiếp tục chấp hành thêm thời gian phạt tù còn lại theo bản án đã tuyên của Tòa án nhân dân.",
                    "toi_danh": [],
                    "dieu_luat": [{"luat": "BLHS", "dieu": "63", "khoan": "1", "diem": "", "trich_dan": "đã chấp hành được ít nhất một phần ba thời hạn"}],
                }, ensure_ascii=False)
            # Retry receives Tier-1 math fix note and corrects the conclusion!
            assert "Mâu thuẫn toán học Điều 63" in prompt
            return json.dumps({
                "kiem_tra_so_lieu": "5/15 tháng = đúng 1/3 -> ĐÃ ĐẠT mốc tối thiểu.",
                "suy_luan_irac": {"van_de": "Điều kiện xét giảm án lần đầu", "yeu_to_cau_thanh": "Đã chấp hành 5/15 tháng = đúng 1/3", "gia_thuyet_doi_lap": "Cần thêm điều kiện có nhiều tiến bộ"},
                "cau_tra_loi": "Chồng bạn đã đạt điều kiện về thời gian chấp hành hình phạt để được xem xét giảm án lần đầu. Theo khoản 1 Điều 63 Bộ luật Hình sự, người bị kết án phạt tù có thời hạn phải chấp hành được ít nhất một phần ba thời hạn. Với mức án 15 tháng tù, một phần ba là 5 tháng nên việc đã chấp hành 5 tháng là đã đạt mốc tối thiểu; tuy nhiên vẫn cần đáp ứng thêm điều kiện có nhiều tiến bộ và chấp hành tốt nội quy trại giam.",
                "toi_danh": [],
                "dieu_luat": [{"luat": "BLHS", "dieu": "63", "khoan": "1", "diem": "", "trich_dan": "đã chấp hành được ít nhất một phần ba thời hạn"}],
            }, ensure_ascii=False)
        raise AssertionError(f"Unexpected prompt: {prompt[:90]}")

    out = answer_question(
        g,
        "Tòa tuyên án 15 tháng tù mà chồng e giam đc 5 tháng rồi có đc xét giảm không ạ?",
        fake_llm,
        _fake_embed,
        cfg={**REASONING_PRESETS["full"], "dev_rules": True},  # tests the development rules themselves
    )
    assert out["hoi_lai_vi_ngan"] is True
    assert "đã đạt điều kiện" in out["tra_loi"]["cau_tra_loi"].lower()
    assert "suy_luan_irac" in out["tra_loi"]
    assert out["kiem_chung_so_lieu"]
    assert out["cove_verifier"]["triggered"] is True
