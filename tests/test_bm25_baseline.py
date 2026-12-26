"""Plain-RAG baseline (qa/bm25_baseline.py): BM25 over the article texts, one answer."""
import importlib.util
import json
import math
import subprocess
import sys
from types import SimpleNamespace

import pytest

from vn_legal_graph.graph.graph_db import HierarGraph
from vn_legal_graph.qa.batch import write_csv
from vn_legal_graph.qa.bm25_baseline import B, K1, TOP_K, LawIndex, answer_with_bm25, tokens

ANSWER = ('{"cau_tra_loi": "' + "Bị truy cứu về tội trộm cắp tài sản theo khoản 1 Điều 173 BLHS. " * 5 +
          '", "toi_danh": ["Tội trộm cắp tài sản"], "dieu_luat": [{"luat": "BLHS", "dieu": "173", "khoan": "1", '
          '"trich_dan": "trộm cắp tài sản của người khác"}]}')


def _graph(n_filler=12):
    g = HierarGraph()
    g.add_node("law:173", "Law", entry=173, suffix="", bo_luat="BLHS",
               description="Điều 173. Tội trộm cắp tài sản\n1. Người nào trộm cắp tài sản của người khác")
    g.add_node("law:134", "Law", entry=134, suffix="", bo_luat="BLHS",
               description="Điều 134. Tội cố ý gây thương tích\n1. Người nào cố ý gây thương tích cho người khác")
    for i in range(n_filler):
        g.add_node(f"law:blds:{i + 1}", "Law", entry=i + 1, suffix="", bo_luat="BLDS",
                   description=f"Điều {i + 1}. Giao dịch dân sự\nQuy định về người và hợp đồng số {i}")
    return g


def test_bm25_score_by_hand_and_ranking():
    g = HierarGraph()
    for n, text in (("law:1", "trộm xe"), ("law:2", "trộm trộm xe máy"), ("law:3", "hợp đồng")):
        g.add_node(n, "Law", entry=int(n[-1]), suffix="", bo_luat="BLHS", description=text)
    hits = dict(LawIndex(g).search("Trộm?"))
    assert set(hits) == {"law:1", "law:2"}  # an article without any word of the question is never returned
    idf, mean = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5)), (2 + 4 + 2) / 3
    assert hits["law:2"] == pytest.approx(idf * 2 * (K1 + 1) / (2 + K1 * (1 - B + B * 4 / mean)))
    assert hits["law:1"] == pytest.approx(idf * 1 * (K1 + 1) / (1 + K1 * (1 - B + B * 2 / mean)))
    assert tokens("Điều 173. Trộm") == ["điều", "173", "trộm"]
    assert LawIndex(_graph()).search("Lấy trộm tài sản thì sao")[0][0] == "law:173"


def test_answer_uses_the_top_articles_and_the_system_prompt():
    prompts = []

    def fake(prompt, max_tokens=None):
        prompts.append(prompt)
        return ANSWER

    out = answer_with_bm25(LawIndex(_graph()), "Người lấy trộm tài sản của người khác bị xử lý sao?", fake,
                           {"ngay_hien_tai": "tháng 12/2026"})
    assert len(prompts) == 1 and "tháng 12/2026" in prompts[0] and "[BLHS Điều 173]" in prompts[0]
    assert len(out["dieu_dung_de_tra_loi"]) == TOP_K and out["dieu_dung_de_tra_loi"][0] == "BLHS Điều 173"
    assert out["kiem_tra_trich_dan"][0]["trong_tai_lieu"] and out["kiem_tra_trich_dan"][0]["trich_dan_co_that"]
    assert not out["tra_loi_loi"]


def test_batch_flag_runs_without_embedder(tmp_path, monkeypatch):
    import vn_legal_graph.config as config_mod
    import vn_legal_graph.embedding as embedding_mod
    import vn_legal_graph.graph.graph_db as graph_db_mod
    import vn_legal_graph.llm as llm_mod

    q = str(tmp_path / "q.csv")
    write_csv(q, [{"id": "7", "cau_hoi": "Lấy trộm tài sản bị xử lý thế nào?"}])
    base = [sys.executable, "scripts/answer_batch.py", "--input", q, "--dry-run", "--bm25"]
    res = subprocess.run(base, check=True, capture_output=True, text=True)
    assert "Baseline RAG thường (BM25, không đồ thị): BẬT" in res.stdout and "Tối đa 2 lời gọi LLM mỗi câu" in res.stdout
    assert subprocess.run(base + ["--no-graph"], capture_output=True).returncode != 0

    class FakeClient:
        def __init__(self, config=None):
            self.llm_config = SimpleNamespace(provider="fake", model="m", temperature=0.0, base_url="http://x")
            self.config = SimpleNamespace(cache_dir="")

        def generate(self, prompt, max_tokens=None):
            return ANSWER

    def never(*a, **k):
        raise AssertionError("embedder loaded in a --bm25 run")

    monkeypatch.setattr(config_mod.AppConfig, "from_env_file", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(llm_mod, "LLMClient", FakeClient)
    monkeypatch.setattr(graph_db_mod.HierarGraph, "load", staticmethod(lambda path: _graph()))
    monkeypatch.setattr(embedding_mod, "embedder_from_config", never)
    spec = importlib.util.spec_from_file_location("answer_batch", "scripts/answer_batch.py")
    ab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ab)
    (tmp_path / "outputs").mkdir()
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["answer_batch.py", "--input", q, "--bm25", "--tag", "bm25"])
    ab.main()
    out = json.loads((tmp_path / "outputs" / "answers_m_bm25.json").read_text(encoding="utf-8"))
    assert out[0]["dieu_dung_de_tra_loi"][0] == "BLHS Điều 173"
    manifest = json.loads((tmp_path / "outputs" / "answers_m_bm25.manifest.json").read_text(encoding="utf-8"))
    assert manifest["qa_cfg"]["bm25_baseline"] is True
