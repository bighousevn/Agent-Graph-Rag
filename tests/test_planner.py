import json
import numpy as np

from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.graph.legal_links import enrich_legal_links
from vn_legal_graph.reasoning.planner import run_adaptive_hop2


def _build_test_graph() -> HierarGraph:
    g = HierarGraph()
    items = [
        ("law:70", "BLHS", 70, "Điều 70. Đương nhiên được xóa án tích", [1.0, 0.0, 0.0]),
        ("law:71", "BLHS", 71, "Điều 71. Xóa án tích theo quyết định của Tòa án", [0.9, 0.1, 0.0]),
        ("law:bltths:369", "BLTTHS", 369, "Điều 369. Thủ tục xóa án tích", [0.95, 0.0, 0.0]),
        ("law:bltths:119", "BLTTHS", 119, "Điều 119. Tạm giam", [0.0, 1.0, 0.0]),
        ("law:tgtg:24", "TGTG", 24, "Điều 24. Chế độ nhận quà, gửi tiền lưu ký của người bị tạm giam", [0.0, 0.95, 0.0]),
        ("law:321", "BLHS", 321, "Điều 321. Tội đánh bạc", [0.0, 0.0, 1.0]),
        ("law:322", "BLHS", 322, "Điều 322. Tội tổ chức đánh bạc hoặc gá bạc", [0.0, 0.1, 0.9]),
        ("law:54", "BLHS", 54, "Điều 54. Quyết định hình phạt dưới mức thấp nhất của khung hình phạt", [0.0, 0.0, 0.85]),
        ("law:65", "BLHS", 65, "Điều 65. Án treo", [0.0, 0.0, 0.8]),
    ]
    for nid, code, entry, desc, emb in items:
        g.add_node(nid, "Law", embedding=np.array(emb, dtype=np.float32), entry=entry, suffix="", bo_luat=code, description=desc, title=desc)
    enrich_legal_links(g)
    return g


def test_hop2_recovers_blhs_70_for_expungement_stt53():
    g = _build_test_graph()
    out = run_adaptive_hop2(
        g,
        question="Em bị án 6 tháng tù, bao lâu được xóa án tích?",
        current_laws=["law:bltths:369", "law:71"],
        all_candidates=["law:bltths:369", "law:71"],
        generate=None,
        embed=lambda s: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        query_vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        use_llm_critic=False,
    )
    assert "law:70" in out["added"]


def test_hop2_recovers_tgtg_24_for_detention_deposit_stt57():
    g = _build_test_graph()
    out = run_adaptive_hop2(
        g,
        question="Người nhà bị tạm giam, gia đình lên gửi tiền lưu ký nhưng chưa lên hệ thống",
        current_laws=["law:bltths:119"],
        all_candidates=["law:bltths:119"],
        generate=None,
        embed=lambda s: np.array([0.0, 1.0, 0.0], dtype=np.float32),
        query_vec=np.array([0.0, 1.0, 0.0], dtype=np.float32),
        use_llm_critic=False,
    )
    assert "law:tgtg:24" in out["added"]


def test_hop2_llm_critic_executes_lookup_tool():
    g = _build_test_graph()

    def fake_gen(prompt, **kw):
        return json.dumps({
            "du_can_cu": False,
            "van_de_thieu": ["cần điều 54 để hạ khung"],
            "tool_calls": [{"tool": "lookup_article", "bo_luat": "BLHS", "dieu": "54"}],
        })

    out = run_adaptive_hop2(
        g,
        question="Bị khởi tố tội gì đó muốn xin giảm dưới mức thấp nhất của khung",
        current_laws=["law:321"],
        all_candidates=["law:321"],
        generate=fake_gen,
        embed=lambda s: np.array([0.0, 0.0, 1.0], dtype=np.float32),
        query_vec=np.array([0.0, 0.0, 1.0], dtype=np.float32),
        use_ppr=False,
        use_llm_critic=True,
    )
    assert "law:54" in out["added"]
    assert len(out["tool_calls"]) == 1


def test_hop2_has_no_keyword_shortcut_when_ppr_and_critic_off():
    g = _build_test_graph()
    out = run_adaptive_hop2(
        g,
        question="Em bị án 6 tháng tù, bao lâu được xóa án tích? Hỏi thêm về đánh bạc và gửi tiền lưu ký tạm giam.",
        current_laws=["law:bltths:369"],
        all_candidates=["law:bltths:369"],
        generate=None,
        embed=lambda s: np.array([1.0, 0.0, 0.0], dtype=np.float32),
        query_vec=np.array([1.0, 0.0, 0.0], dtype=np.float32),
        use_ppr=False,
        use_llm_critic=False,
    )
    assert out["added"] == []
