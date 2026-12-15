import json
import numpy as np

from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.graph.legal_links import enrich_legal_links
from vn_legal_graph.qa.pipeline import REASONING_PRESETS, answer_question
from vn_legal_graph.reasoning.decompose import (
    detect_actor_labels,
    format_actor_matrix,
    needs_actor_decomposition,
    parse_decomposition_json,
)


def test_needs_actor_decomposition_skips_simple_citizen_questions():
    assert needs_actor_decomposition("Tòa tuyên án 15 tháng tù mà chồng e giam đc 5 tháng rồi có đc xét giảm không ạ?") is False
    assert needs_actor_decomposition("Người đánh bạc trên mạng 55 triệu bị truy tố khoản 2 Điều 321 có được hưởng án treo không?") is False
    # Clause/point letters ("điểm a", "điểm b") must NOT trigger actor labels!
    assert detect_actor_labels("Hành vi vi phạm điểm a, điểm b khoản 1 Điều 134 BLHS thì xử phạt sao?") == []
    assert needs_actor_decomposition("Hành vi vi phạm điểm a, điểm b khoản 1 Điều 134 BLHS thì xử phạt bao nhiêu năm tù?") is False


def test_needs_actor_decomposition_detects_multi_actor_cases():
    q = (
        "A và B bàn bạc bắt cóc E để đòi tiền chuộc. B đánh E bất tỉnh tưởng E đã chết. "
        "A bảo C mang E đi chôn. Khi chôn, C thấy E còn thở nhưng vẫn lấp đất khiến E chết ngạt. "
        "Sau đó D biết chuyện nên đe dọa báo công an để đòi B đưa 500 triệu đồng."
    )
    assert detect_actor_labels(q) == ["A", "B", "E", "C", "D"]
    assert needs_actor_decomposition(q) is True


def test_multi_actor_pipeline_isolates_actor_d_extortion_and_runs_cove_escape_hatch():
    g = HierarGraph()
    laws = [
        ("law:169", "BLHS", 169, "Điều 169. Tội bắt cóc nhằm chiếm đoạt tài sản\n1. Người nào bắt cóc người khác làm con tin nhằm chiếm đoạt tài sản. 4. Làm chết người.", [1.0, 0.0, 0.0, 0.0]),
        ("law:123", "BLHS", 123, "Điều 123. Tội giết người\n1. Người nào giết người thuộc một trong các trường hợp sau đây.", [0.0, 1.0, 0.0, 0.0]),
        ("law:170", "BLHS", 170, "Điều 170. Tội cưỡng đoạt tài sản\n1. Người nào đe dọa sẽ dùng vũ lực hoặc có thủ đoạn khác uy hiếp tinh thần người khác nhằm chiếm đoạt tài sản.", [0.0, 0.0, 1.0, 0.0]),
        ("law:17", "BLHS", 17, "Điều 17. Đồng phạm\n4. Người đồng phạm không phải chịu trách nhiệm hình sự về hành vi vượt quá của người thực hành.", [0.0, 0.0, 0.0, 1.0]),
        ("law:15", "BLHS", 15, "Điều 15. Phạm tội chưa đạt\nPhạm tội chưa đạt là cố ý thực hiện tội phạm nhưng không thực hiện được đến cùng.", [0.0, 0.1, 0.0, 0.9]),
        ("law:132", "BLHS", 132, "Điều 132. Tội không cứu giúp người đang ở trong tình trạng nguy hiểm đến tính mạng\n1. Người nào thấy người khác đang ở trong tình trạng nguy hiểm đến tính mạng.", [0.0, 0.85, 0.0, 0.15]),
        ("law:133", "BLHS", 133, "Điều 133. Tội đe dọa giết người\n1. Người nào đe dọa giết người, nếu có căn cứ làm cho người bị đe dọa lo sợ.", [0.1, 0.6, 0.3, 0.0]),
    ]
    for nid, code, entry, desc, emb in laws:
        g.add_node(nid, "Law", embedding=np.array(emb, dtype=np.float32), entry=entry, suffix="", bo_luat=code, description=desc, title=desc.split("\n", 1)[0])
    # Crime nodes
    g.add_node("crime:169", "Crime", embedding=np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), description="Tội bắt cóc nhằm chiếm đoạt tài sản")
    g.add_edge("law:169", "crime:169", "RELATED_CRIME")
    g.add_node("crime:123", "Crime", embedding=np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), description="Tội giết người")
    g.add_edge("law:123", "crime:123", "RELATED_CRIME")
    g.add_node("crime:170", "Crime", embedding=np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32), description="Tội cưỡng đoạt tài sản")
    g.add_edge("law:170", "crime:170", "RELATED_CRIME")
    enrich_legal_links(g)

    def fake_embed(text: str) -> np.ndarray:
        t = text.lower()
        if "cưỡng đoạt" in t or "500 triệu" in t or "tố cáo" in t or "báo công an" in t:
            return np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32)
        if "đồng phạm" in t or "vượt quá" in t:
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
        if "chưa đạt" in t:
            return np.array([0.0, 0.1, 0.0, 0.9], dtype=np.float32)
        if "bắt cóc" in t:
            return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        return np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)

    q = (
        "A và B bàn bạc bắt cóc E để đòi tiền chuộc. B đánh E bất tỉnh tưởng E đã chết. "
        "A bảo C mang E đi chôn. Khi chôn, C thấy E còn thở nhưng vẫn lấp đất khiến E chết ngạt. "
        "Sau đó D biết chuyện nên đe dọa báo công an để đòi B đưa 500 triệu đồng."
    )

    def fake_llm(prompt: str, max_tokens=None, think=None):
        if "PHÂN RÃ TÁCH RIÊNG từng chủ thể" in prompt:
            return json.dumps({
                "da_chu_the": True,
                "cac_chu_the": [
                    {"chu_the": "A", "hanh_vi": ["bắt cóc E", "bảo C đi chôn khi tưởng đã chết"], "y_thuc_loi": "tưởng E đã chết", "truy_van_hanh_vi": "bắt cóc đòi tiền chuộc", "toi_danh_nghi_van": ["Tội bắt cóc nhằm chiếm đoạt tài sản"]},
                    {"chu_the": "B", "hanh_vi": ["đánh E bất tỉnh rồi tưởng đã chết"], "y_thuc_loi": "sai lầm tưởng nạn nhân đã chết", "truy_van_hanh_vi": "đánh nạn nhân bất tỉnh", "toi_danh_nghi_van": ["Tội giết người"]},
                    {"chu_the": "C", "hanh_vi": ["thấy E còn thở nhưng vẫn chôn sống"], "y_thuc_loi": "cố ý gián tiếp", "truy_van_hanh_vi": "chôn sống người còn thở", "toi_danh_nghi_van": ["Tội giết người"]},
                    {"chu_the": "D", "hanh_vi": ["đe dọa báo công an đòi B 500 triệu"], "y_thuc_loi": "cố ý uy hiếp tinh thần chiếm đoạt tài sản", "truy_van_hanh_vi": "đe dọa báo công an đòi 500 triệu", "toi_danh_nghi_van": ["Tội cưỡng đoạt tài sản"]},
                ],
                "van_de_phan_chung": ["đồng phạm và vượt quá của người thực hành", "phạm tội chưa đạt"],
            }, ensure_ascii=False)
        if "diễn đạt lại câu hỏi" in prompt:
            return "Trách nhiệm hình sự của A, B, C, D trong vụ bắt cóc, chôn sống và đe dọa đòi tiền."
        if "tối đa ba tội danh" in prompt:
            # Simulate old funnel missing Điều 170! Actor decomposition must recover it!
            return '["Tội bắt cóc nhằm chiếm đoạt tài sản", "Tội giết người"]'
        if "KHÔNG gắn riêng với một tội" in prompt:
            return "[]"
        if "Đánh giá tình huống" in prompt:
            return "true"
        if "Coverage Critic" in prompt:
            assert "PHÂN RÃ TÁCH RIÊNG TỪNG CHỦ THỂ" in prompt
            return '{"du_can_cu": true, "van_de_thieu": [], "tool_calls": []}'
        if "Verification Planner" in prompt:
            return '{"cau_hoi_kiem_chung": ["D đe dọa báo công an đòi 500 triệu có phạm Điều 170 BLHS không?"]}'
        if "đối chiếu văn bản luật ĐỘC LẬP" in prompt:
            return '{"ket_qua": [{"cau_hoi": "D phạm Điều 170?", "tra_loi_doc_lap": "Đúng, thỏa mãn Điều 170 BLHS."}]}'
        if "So sánh CÂU TRẢ LỜI NHÁP" in prompt:
            return '{"co_mau_thuan": false, "loi_can_sua": [], "dieu_con_thieu": []}'
        if "suy_luan_irac" in prompt:
            assert "QUY TẮC BẮT BUỘC CHO TÌNH HUỐNG ĐA CHỦ THỂ" in prompt
            assert "Điều 170" in prompt
            assert "Điều 17" in prompt
            assert "Điều 15" in prompt
            return json.dumps({
                "kiem_tra_so_lieu": "500 triệu đồng",
                "suy_luan_irac": {
                    "van_de": "Tách trách nhiệm từng chủ thể A, B, C, D",
                    "yeu_to_cau_thanh": "A, B, C đồng phạm Điều 169; tách lỗi Giết người theo Điều 17 k4 và Điều 15; D phạm Điều 170",
                    "gia_thuyet_doi_lap": "D không phạm Điều 133 mà phạm Điều 170 BLHS",
                },
                "cau_tra_loi": (
                    "Cần tách riêng trách nhiệm hình sự của từng chủ thể A, B, C và D trong vụ án này. "
                    "A, B, C đồng phạm Tội bắt cóc nhằm chiếm đoạt tài sản theo Điều 169 Bộ luật Hình sự. "
                    "Riêng hành vi gây chết người phải phân hóa theo khoản 4 Điều 17 Bộ luật Hình sự: A chưa đủ cơ sở kết luận phạm Tội giết người nếu tin E đã chết; "
                    "B cần xem xét theo lỗi chủ quan lúc đánh (phạm tội chưa đạt theo Điều 15 hoặc tội tương ứng); C có dấu hiệu phạm Tội giết người theo Điều 123 với lỗi cố ý gián tiếp do biết E còn thở mà vẫn chôn sống. "
                    "Độc lập với đó, D đe dọa báo công an đòi 500 triệu đồng cấu thành Tội cưỡng đoạt tài sản theo khoản 1 Điều 170 Bộ luật Hình sự, không phải Đe dọa giết người."
                ),
                "toi_danh": ["Tội bắt cóc nhằm chiếm đoạt tài sản", "Tội giết người", "Tội cưỡng đoạt tài sản"],
                "dieu_luat": [
                    {"luat": "BLHS", "dieu": "169", "khoan": "1", "diem": "", "trich_dan": "Người nào bắt cóc người khác làm con tin nhằm chiếm đoạt tài sản"},
                    {"luat": "BLHS", "dieu": "17", "khoan": "4", "diem": "", "trich_dan": "Người đồng phạm không phải chịu trách nhiệm hình sự về hành vi vượt quá của người thực hành"},
                    {"luat": "BLHS", "dieu": "15", "khoan": "", "diem": "", "trich_dan": "Phạm tội chưa đạt là cố ý thực hiện tội phạm nhưng không thực hiện được đến cùng"},
                    {"luat": "BLHS", "dieu": "123", "khoan": "1", "diem": "", "trich_dan": "Người nào giết người thuộc một trong các trường hợp sau đây"},
                    {"luat": "BLHS", "dieu": "170", "khoan": "1", "diem": "", "trich_dan": "có thủ đoạn khác uy hiếp tinh thần người khác nhằm chiếm đoạt tài sản"},
                ],
            }, ensure_ascii=False)
        raise AssertionError(f"Unexpected prompt: {prompt[:120]}")

    out = answer_question(g, q, fake_llm, fake_embed, cfg=REASONING_PRESETS["full"])
    assert out["phan_ra_chu_the"]["da_chu_the"] is True
    assert "BLHS Điều 170" in out["dieu_dung_de_tra_loi"]
    assert "BLHS Điều 17" in out["dieu_dung_de_tra_loi"]
    assert "BLHS Điều 15" in out["dieu_dung_de_tra_loi"]
    assert out["cove_verifier"]["triggered"] is True
    assert out["cove_verifier"]["trigger_reason"] == "multi_actor_case"
