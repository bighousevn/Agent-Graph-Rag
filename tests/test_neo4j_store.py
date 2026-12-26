"""Tests for vn_legal_graph.graph.neo4j_store.

Property conversion runs everywhere. The round trip through a real
database replaces its contents, so it only runs with NEO4J_TEST=1
(docker compose up -d neo4j).
"""
import os

import numpy as np
import pytest

from tests.test_graph import fake_embed
from vn_legal_graph.graph.build import build_base_graph
from vn_legal_graph.graph.neo4j_store import from_props, to_props


def test_props_round_trip_keeps_nested_values():
    attrs = {
        "entry": np.int64(173),
        "description": "Điều 173. Tội trộm cắp tài sản",
        "judge_dep": ["Có lén lút không?", "Có chiếm đoạt không?"],
        "related_laws": [{"loai": "van_ban_huong_dan", "id": "NQ 04/2025", "text": "..."}],
        "empty": None,
        "mixed": [1, "a"],
    }
    props = to_props(attrs)
    assert props["entry"] == 173 and isinstance(props["entry"], int)
    assert props["judge_dep"] == attrs["judge_dep"]
    assert "related_laws__json" in props and "related_laws" not in props
    assert "mixed__json" in props and "empty" not in props
    back = from_props({**props, "embedding": [0.1, 0.2]})
    assert back["related_laws"] == attrs["related_laws"] and back["mixed"] == [1, "a"]
    assert "embedding" not in back


def test_neo4j_graph_embedding_edges_and_guidance_mock():
    from vn_legal_graph.graph.legal_links import LEGAL_DEP, expand_law_deps
    from vn_legal_graph.graph.neo4j_store import Neo4jGraph
    from vn_legal_graph.qa.pipeline import guidance_items, pick_guidance

    class _FakeSession:
        def __init__(self, state):
            self.state = state

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def run(self, query, **params):
            if "RETURN n.embedding AS emb" in query:
                emb = self.state["embs"].get(params["id"])
                return [{"emb": emb}] if emb is not None else []
            if "RETURN n, labels(n) AS labels" in query:
                nid = params["id"]
                if nid not in self.state["nodes"]:
                    return []
                ntype, attrs = self.state["nodes"][nid]
                return [{"n": attrs, "labels": ["Node", ntype]}]
            if "WHERE type(e) IN $rels" in query:
                rels = set(params["rels"])
                return [
                    {"u": u, "v": v, "rel": r}
                    for u, v, r in self.state["edges"]
                    if r in rels
                ]
            if "-[e:INTERPRETS]->(:Node" in query:
                nid = params["id"]
                return [{"id": u} for u, v, r in self.state["edges"] if v == nid and r == "INTERPRETS"]
            if "-[e:LEGAL_DEP]->(m)" in query:
                nid = params["id"]
                return [{"id": v} for u, v, r in self.state["edges"] if u == nid and r == "LEGAL_DEP"]
            if "-[e:LEGAL_DEP]->(:Node" in query:
                nid = params["id"]
                return [{"id": u} for u, v, r in self.state["edges"] if v == nid and r == "LEGAL_DEP"]
            return []

    class _FakeDriver:
        def __init__(self, state):
            self.state = state

        def session(self, database=None):
            return _FakeSession(self.state)

    state = {
        "nodes": {
            "law:173": ("Law", {"entry": 173, "bo_luat": "BLHS", "description": "Điều 173. Trộm cắp"}),
            "law:171": ("Law", {"entry": 171, "bo_luat": "BLHS", "description": "Điều 171. Cướp giật"}),
            "guidance:nq04_d1": ("Guidance", {"source_id": "NQ 04/2025 Điều 1", "description": "Hướng dẫn trộm cắp"}),
        },
        "embs": {
            "law:173": [1.0, 0.0],
            "law:171": [0.9, 0.1],
            "guidance:nq04_d1": [0.95, 0.05],
        },
        "edges": [
            ("law:173", "law:171", LEGAL_DEP),
            ("guidance:nq04_d1", "law:173", "INTERPRETS"),
        ],
    }
    db = Neo4jGraph(_FakeDriver(state))
    vec = db.embedding("guidance:nq04_d1")
    assert vec is not None and np.allclose(vec, [0.95, 0.05])
    assert db.embedding("missing:id") is None

    items = guidance_items(db, "law:173")
    assert len(items) == 1 and items[0]["node_id"] == "guidance:nq04_d1"
    picked = pick_guidance(
        items,
        np.array([1.0, 0.0], dtype=np.float32),
        embed=None,
        budget=500,
        g=db,
    )
    assert "NQ 04/2025 Điều 1" in picked

    expanded = expand_law_deps(db, ["law:173"], relations=(LEGAL_DEP,), max_out=3)
    assert "law:171" in expanded


@pytest.mark.skipif(os.environ.get("NEO4J_TEST") != "1", reason="needs a Neo4j it may wipe (NEO4J_TEST=1)")
def test_neo4j_answers_like_the_in_memory_graph():
    from vn_legal_graph.graph.neo4j_store import Neo4jGraph, connect, export_graph
    from tests.test_graph import LAWS

    g, _ = build_base_graph(LAWS, [], fake_embed)
    driver = connect()
    export_graph(g, driver)
    db = Neo4jGraph(driver)
    q = fake_embed("trộm cắp xe máy")
    assert [x for x, _ in db.search(q, "Law", 2)] == [x for x, _ in g.search(q, "Law", 2)]
    assert db.node("law:173")["entry"] == 173 and db.node("law:173")["node_type"] == "Law"
    assert db.predecessors("crime:173", "RELATED_CRIME") == g.predecessors("crime:173", "RELATED_CRIME")
    driver.close()
