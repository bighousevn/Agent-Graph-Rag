import numpy as np

from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.graph.legal_links import (
    LEGAL_DEP,
    REFERS_TO,
    enrich_legal_links,
    expand_law_deps,
    extract_statute_references,
    lookup_article,
    ppr_expand,
    search_in_code,
)


def _mini_graph() -> HierarGraph:
    g = HierarGraph()
    nodes = [
        ("law:65", "BLHS", 65, "Điều 65. Án treo\nKhi xử phạt tù không quá 03 năm, xem Điều 54 và Điều 51 của Bộ luật này.", [1.0, 0.0, 0.0]),
        ("law:54", "BLHS", 54, "Điều 54. Quyết định hình phạt dưới mức thấp nhất của khung hình phạt\nTòa án có thể áp dụng Điều 51.", [0.9, 0.2, 0.0]),
        ("law:51", "BLHS", 51, "Điều 51. Các tình tiết giảm nhẹ trách nhiệm hình sự\n1. Người phạm tội tự nguyện bồi thường.", [0.8, 0.3, 0.0]),
        ("law:70", "BLHS", 70, "Điều 70. Đương nhiên được xóa án tích\nĐương nhiên xóa án tích sau 02 năm đối với phạt tù đến 05 năm.", [0.0, 1.0, 0.0]),
        ("law:71", "BLHS", 71, "Điều 71. Xóa án tích theo quyết định của Tòa án\nTheo thủ tục tại Điều 369 của Bộ luật Tố tụng hình sự.", [0.0, 0.9, 0.1]),
        ("law:bltths:369", "BLTTHS", 369, "Điều 369. Thủ tục xóa án tích\nNgười bị kết án gửi đơn theo Điều 71 Bộ luật Hình sự.", [0.0, 0.95, 0.0]),
        ("law:bltths:155", "BLTTHS", 155, "Điều 155. Khởi tố vụ án hình sự theo yêu cầu của bị hại\nChỉ khởi tố khoản 1 các điều 134, 135, 141 của Bộ luật Hình sự.", [0.0, 0.0, 1.0]),
        ("law:134", "BLHS", 134, "Điều 134. Tội cố ý gây thương tích\nGây thương tích từ 11% trở lên.", [0.0, 0.0, 0.9]),
        ("law:bltths:119", "BLTTHS", 119, "Điều 119. Tạm giam\nThông báo gia đình khi tạm giam.", [0.2, 0.2, 0.8]),
        ("law:tgtg:24", "TGTG", 24, "Điều 24. Chế độ nhận quà, gửi tiền lưu ký của người bị tạm giữ, tạm giam.", [0.2, 0.2, 0.9]),
    ]
    for nid, code, entry, desc, emb in nodes:
        g.add_node(nid, "Law", embedding=np.array(emb, dtype=np.float32), entry=entry, suffix="", bo_luat=code, description=desc)
    return g


def test_extract_statute_references_same_and_cross_code():
    refs = extract_statute_references(
        "Điều 71. Xóa án tích\nÁp dụng theo Điều 70 của Bộ luật này, Điều 369 Bộ luật Tố tụng hình sự, Điều 584 Bộ luật Dân sự, Điều 18 Nghị định 250/2025/NĐ-CP và Điều 11 Thông tư liên tịch 01/2017/TTLT-BCA-BQP-BTC-BNN&PTNT-VKSNDTC, không theo Điều 10 Bộ luật Tố tụng dân sự.",
        own_code="BLHS",
        own_article="71",
    )
    assert ("BLHS", "70") in refs
    assert ("BLTTHS", "369") in refs
    assert ("BLDS", "584") in refs
    assert ("ND250", "18") in refs
    assert ("TTLT01", "11") in refs
    # Civil Procedure Code reference must not be resolved into BLHS
    assert ("BLHS", "10") not in refs


def test_enrich_legal_links_idempotent_and_ppr_reaches_expungement():
    g = _mini_graph()
    added1 = enrich_legal_links(g)
    assert added1[REFERS_TO] > 0
    assert added1[LEGAL_DEP] > 0
    # Second call must be completely idempotent
    added2 = enrich_legal_links(g)
    assert added2 == {REFERS_TO: 0, LEGAL_DEP: 0}

    # From BLTTHS 369 + BLHS 71, PPR must pull BLHS 70 (STT 53 failure case!)
    q_exp = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    hits = [n for n, _ in ppr_expand(g, ["law:bltths:369", "law:71"], top_k=3, query_vec=q_exp)]
    assert "law:70" in hits

    # From BLTTHS 119, expand_law_deps must pull TGTG 24 (STT 57 failure case!)
    deps = expand_law_deps(g, ["law:bltths:119"], max_out=4, query_vec=np.array([0.2, 0.2, 0.9], dtype=np.float32))
    assert "law:tgtg:24" in deps


def test_lookup_and_search_in_code():
    g = _mini_graph()
    assert lookup_article(g, "TGTG", "24") == "law:tgtg:24"
    assert lookup_article(g, "BLHS", "70") == "law:70"
    res = search_in_code(g, "TGTG", np.array([0.2, 0.2, 0.9], dtype=np.float32), top_k=2)
    assert res == ["law:tgtg:24"]
