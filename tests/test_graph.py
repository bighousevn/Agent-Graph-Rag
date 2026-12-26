"""Tests for vn_legal_graph.graph (graph_db + build) with a fake embedder."""
import numpy as np
import pytest

from vn_legal_graph.graph.build import (
    add_knn_edges,
    attach_clusters,
    build_base_graph,
    cluster_inputs,
    cluster_prompt,
    detect_communities,
)
from vn_legal_graph.graph.graph_db import HierarGraph

TOPICS = ["ma túy", "trộm cắp", "cây"]


def fake_embed(text: str) -> np.ndarray:
    """One dimension per topic keyword, plus a small text-dependent term so
    no two vectors are identical."""
    v = np.array([1.0 if t in text else 0.0 for t in TOPICS] + [0.01 * (len(text) % 7)])
    return v if v[:3].any() else v + np.array([0.1, 0.1, 0.1, 0.0])


LAWS = [
    {"id": 173, "suffix": "", "items": [{"text": "Điều 173. Tội trộm cắp tài sản ...", "crime": ["Tội trộm cắp tài sản"],
                                         "judge_dep": ["Có lén lút chiếm đoạt tài sản không?"], "related_laws": []}]},
    {"id": 249, "suffix": "", "items": [{"text": "Điều 249. Tội tàng trữ trái phép chất ma túy ...",
                                         "crime": ["Tội tàng trữ trái phép chất ma túy"], "judge_dep": [], "related_laws": []}]},
]


def case(i, dieu, desc, acts=("x",), role="corpus", err=False):
    return {
        "id": f"c{i}", "vai_tro": role, "dac_trung_loi": err, "dieu": dieu, "toi_danh": [f"tội {dieu}"],
        "dac_trung": {"criminal_acts": list(acts)}, "mo_ta_dac_trung": desc, "dieu_khoan": [],
    }


CASES = (
    [case(i, [249], f"Hành vi phạm tội: tàng trữ ma túy {i}") for i in range(5)]
    + [case(10 + i, [173], f"Hành vi phạm tội: trộm cắp xe máy {i}") for i in range(5)]
    + [case(90, [999], "Hành vi phạm tội: trộm cắp điều không tồn tại")]
    + [case(91, [249], "không có hành vi", acts=())]
    + [case(92, [249], "lỗi", err=True)]
)


@pytest.fixture()
def built():
    g, report = build_base_graph(LAWS, CASES, fake_embed)
    return g, report


def test_base_graph_nodes_and_edges(built):
    g, report = built
    stats = g.stats()
    assert stats["nodes"] == {"Law": 2, "Crime": 2, "Case": 11}
    assert stats["edges"]["RELATED_CRIME"] == 2
    assert stats["edges"]["RELATES_TO_LAW"] == 10  # c90 points to a missing law
    assert g.neighbors("law:249", "RELATED_CRIME") == ["crime:249"]
    assert g.node("law:173")["judge_dep"] == ["Có lén lút chiếm đoạt tài sản không?"]
    assert report["thieu_law"] == [("c90", 999)]
    assert report["bo_qua_khong_co_hanh_vi"] == ["c91"]
    assert report["bo_qua_dac_trung_loi"] == ["c92"]


def test_test_cases_are_refused():
    with pytest.raises(ValueError):
        build_base_graph(LAWS, [case(1, [249], "ma túy", role="test")], fake_embed)


def test_search_finds_same_topic(built):
    g, _ = built
    hits = g.search(fake_embed("ma túy"), "Case", top_k=3)
    assert all(g.node(n)["law"] == [249] for n, _ in hits)
    restricted = g.search(fake_embed("ma túy"), "Case", top_k=3, among=["case:c10", "case:c11"])
    assert {n for n, _ in restricted} == {"case:c10", "case:c11"}


def test_knn_edges_stay_within_topic(built):
    g, _ = built
    assert add_knn_edges(g, k=3) == 11 * 3
    for target in g.neighbors("case:c0", "SIMILAR_TO"):
        assert g.node(target)["law"] == [249]
    assert "case:c0" not in g.neighbors("case:c0", "SIMILAR_TO")


def test_communities_and_cluster_inputs(built):
    g, _ = built
    add_knn_edges(g, k=3)
    comms = detect_communities(g, seed=42)
    assert sum(len(v) for v in comms.values()) == 11
    # drug and theft cases do not share a community
    for members in comms.values():
        laws = {tuple(g.node(m)["law"]) for m in members}
        assert not ({(249,), (173,)} <= laws)
    inputs = cluster_inputs(g, comms)
    drug = next(ci for ci in inputs if "Tội tàng trữ trái phép chất ma túy" in ci["top_crimes"])
    assert drug["top_crime_counts"][0] >= 1
    assert "Tội danh chủ yếu: Tội tàng trữ trái phép chất ma túy" in drug["input"]
    assert cluster_prompt(drug).endswith(drug["input"])


def test_attach_clusters_checks_input(built):
    g, _ = built
    add_knn_edges(g, k=3)
    inputs = cluster_inputs(g, detect_communities(g, seed=42))
    first, second = inputs[0], inputs[1]
    summaries = {
        str(first["cluster_id"]): {"input": first["input"], "summary": "Nhóm hành vi phạm tội: ma túy"},
        str(second["cluster_id"]): {"input": "đầu vào cũ", "summary": "x"},
    }
    report = attach_clusters(g, inputs, summaries, fake_embed)
    assert report["gan"] == [str(first["cluster_id"])]
    assert report["tom_tat_cu"] == [str(second["cluster_id"])]
    cid = f"cluster:{first['cluster_id']}"
    assert g.node(cid)["summary"] == "Nhóm hành vi phạm tội: ma túy"
    assert set(g.predecessors(cid, "BELONGS_TO")) == set(first["case_ids"])
    assert g.search(fake_embed("ma túy"), "Cluster", top_k=1)[0][0] == cid


def test_save_load_roundtrip(built, tmp_path):
    g, _ = built
    path = tmp_path / "g.pkl"
    g.save(str(path))
    g2 = HierarGraph.load(str(path))
    assert g2.stats() == g.stats()
    assert g2.search(fake_embed("trộm cắp"), "Case", 1) == g.search(fake_embed("trộm cắp"), "Case", 1)


def test_edge_to_missing_node_rejected():
    g = HierarGraph()
    g.add_node("law:1", "Law")
    with pytest.raises(KeyError):
        g.add_edge("law:1", "crime:1", "RELATED_CRIME")


def test_general_part_article_has_no_crime_node():
    laws = LAWS + [{"id": 51, "suffix": "", "title": "Các tình tiết giảm nhẹ trách nhiệm hình sự",
                    "items": [{"text": "Điều 51. Các tình tiết giảm nhẹ ...", "crime": [], "judge_dep": [], "related_laws": []}]}]
    g, _ = build_base_graph(laws, [], fake_embed)
    assert "law:51" in g.graph and "crime:51" not in g.graph
    assert g.neighbors("law:51", "RELATED_CRIME") == []
    assert g.node("law:51")["title"] == "Các tình tiết giảm nhẹ trách nhiệm hình sự"


def test_other_code_is_namespaced():
    laws = LAWS + [{"id": 155, "suffix": "", "bo_luat": "BLTTHS", "title": "Khởi tố vụ án hình sự theo yêu cầu của bị hại",
                    "items": [{"text": "Điều 155. Khởi tố ...", "crime": [], "judge_dep": [], "related_laws": []}]}]
    g, _ = build_base_graph(laws, [], fake_embed)
    assert "law:bltths:155" in g.graph and "law:155" not in g.graph
    assert g.node("law:bltths:155")["bo_luat"] == "BLTTHS"
    assert g.node("law:249")["bo_luat"] == "BLHS"


def test_static_guidance_nodes_and_interprets_edges(tmp_path):
    from vn_legal_graph.qa.pipeline import guidance_items, guidance_laws, pick_guidance

    laws = [
        {
            "id": 173,
            "suffix": "",
            "items": [{
                "text": "Điều 173. Tội trộm cắp tài sản ...",
                "crime": ["Tội trộm cắp tài sản"],
                "judge_dep": [],
                "related_laws": [
                    {"loai": "van_ban_huong_dan", "id": "Nghị quyết 04/2025/NQ-HĐTP, Điều 2", "text": "Hướng dẫn định lượng trộm cắp tài sản"},
                ],
            }],
        },
        {
            "id": 249,
            "suffix": "",
            "items": [{
                "text": "Điều 249. Tội tàng trữ trái phép chất ma túy ...",
                "crime": ["Tội tàng trữ trái phép chất ma túy"],
                "judge_dep": [],
                "related_laws": [
                    {"loai": "van_ban_huong_dan", "id": "Công văn 64/TANDTC-PC, mục 3", "text": "Hướng dẫn xử lý hành vi ma túy"},
                ],
            }],
        },
    ]
    g, _ = build_base_graph(laws, [], fake_embed)
    assert len(g.nodes_of("Guidance")) == 2
    assert g.stats()["edges"]["INTERPRETS"] == 2
    for gid in g.nodes_of("Guidance"):
        assert g.embedding(gid) is not None

    # Save & load preserves static Guidance nodes, vectors, and INTERPRETS edges
    pkl = tmp_path / "g_static.pkl"
    g.save(str(pkl))
    g2 = HierarGraph.load(str(pkl))
    assert len(g2.nodes_of("Guidance")) == 2
    assert g2.stats()["edges"]["INTERPRETS"] == 2

    # Route 2 search & pick_guidance work with embed=None (100% static vectors!)
    q = fake_embed("ma túy")
    assert guidance_laws(g2, q, embed=None, top_k=1) == ["law:249"]
    items = guidance_items(g2, "law:249")
    assert len(items) == 1 and "Công văn 64" in items[0]["id"]
    picked = pick_guidance(items, q, embed=None, budget=200, g=g2)
    assert "ma túy" in picked
