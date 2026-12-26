"""Tests for vn_legal_graph.qa.batch and scripts/answer_batch.py (no LLM)."""
import json
import subprocess
import sys

from openpyxl import Workbook, load_workbook

from vn_legal_graph.qa.batch import clean_questions, excel_row, mask_phones, question_of, read_table, write_csv


def test_mask_phones():
    assert mask_phones("gọi 0912345678 hoặc 0912 345 678 hay +84912345678") == (
        "gọi [SĐT] hoặc [SĐT] hay [SĐT]", 3)
    assert mask_phones("số tiền 40000000 đồng, năm 2026")[1] == 0  # 8 digits, not a phone


def test_clean_questions_keeps_id_and_text_only():
    rows = [
        {"post_id": 1, "author": "A", "url": "u1", "text": "Bị lừa  0912345678\n chuyển tiền?"},
        {"post_id": 2, "author": "B", "url": "u2", "text": "Bị lừa 0912345678 chuyển tiền?"},  # same text after spacing
        {"post_id": 1, "author": "C", "url": "u3", "text": "khác"},  # repeated id
        {"post_id": 4, "author": "D", "url": "u4", "text": "  "},
        {"post_id": 5, "author": "E", "url": "u5", "text": "Trộm xe 30 triệu?"},
    ]
    out, report = clean_questions(rows, "post_id", "text")
    assert out == [{"id": "1", "cau_hoi": "Bị lừa [SĐT] chuyển tiền?"}, {"id": "5", "cau_hoi": "Trộm xe 30 triệu?"}]
    assert report == {"vao": 5, "trong": 1, "trung_id": 1, "trung_noi_dung": 1, "che_sdt": 1, "ra": 2}


def test_read_table_csv_and_xlsx(tmp_path):
    write_csv(str(tmp_path / "q.csv"), [{"id": "7", "cau_hoi": "Đánh bạc 40 triệu?"}])
    assert read_table(str(tmp_path / "q.csv")) == [{"id": "7", "cau_hoi": "Đánh bạc 40 triệu?"}]
    wb = Workbook()
    wb.active.append(["id", "cau_hoi"])
    wb.active.append([8, "Cố ý gây thương tích 11%?"])
    wb.save(tmp_path / "q.xlsx")
    assert read_table(str(tmp_path / "q.xlsx")) == [{"id": 8, "cau_hoi": "Cố ý gây thương tích 11%?"}]


def test_question_of_puts_the_title_first():
    assert question_of({"cau_hoi": "nội dung"}, "cau_hoi") == "nội dung"
    assert question_of({"t": "Tiêu đề", "cau_hoi": "nội dung"}, "cau_hoi", "t") == "Tiêu đề\nnội dung"


def _result(qid):
    return {"id": qid, "cau_hoi": f"câu {qid}", "dien_dat_lai": "",
            "tra_loi": {"cau_tra_loi": "Theo Điều 321.", "toi_danh": ["Tội đánh bạc"],
                        "dieu_luat": [{"luat": "Bộ luật Hình sự", "dieu": "321", "khoan": "1", "diem": ""}]},
            "judge": {"BLHS Điều 321": {"ap_dung": True}, "BLHS Điều 322": {"ap_dung": False}},
            "truy_xuat": {"ung_vien": ["BLHS Điều 321", "BLHS Điều 322"]}, "tra_loi_loi": False}


def test_excel_row_and_merge_writes_json_and_excel(tmp_path):
    row = excel_row(_result("1"), 7)
    assert row[:7] == [7, "1", "câu 1", "Theo Điều 321.", "BLHS Điều 321 khoản 1", "Tội đánh bạc", "BLHS Điều 321"]
    assert row[-3:] == ["", "", ""]  # left for the person judging
    assert row[-4] == ""  # no citation check in an old result
    odd = _result("9")
    odd["tra_loi"]["toi_danh"] = [{"luat": "BLHS", "dieu": "174", "khoan": "2"}]  # an old result, not fixed
    assert excel_row(odd)[5] == "BLHS Điều 174 khoản 2"
    for k in (1, 2):
        (tmp_path / f"p{k}.json").write_text(json.dumps([_result(str(k))], ensure_ascii=False), encoding="utf-8")
    out = tmp_path / "all.json"
    subprocess.run([sys.executable, "scripts/answer_batch.py", "--merge", str(tmp_path / "p1.json"),
                    str(tmp_path / "p2.json"), "--merge-out", str(out)], check=True, capture_output=True)
    assert [r["id"] for r in json.loads(out.read_text(encoding="utf-8"))] == ["1", "2"]
    ws = load_workbook(tmp_path / "all.xlsx").active
    # STT is the place in the merged file, the number the grading sheets use
    assert ws["A1"].value == "STT" and ws["B1"].value == "Mã câu" and ws.max_row == 3
    assert (ws["A2"].value, ws["B2"].value, ws["A3"].value, ws["B3"].value) == (1, "1", 2, "2")


def test_dry_run_reads_the_file_and_shards(tmp_path):
    write_csv(str(tmp_path / "q.csv"), [{"id": str(i), "cau_hoi": f"câu hỏi {i}"} for i in range(5)])
    res = subprocess.run([sys.executable, "scripts/answer_batch.py", "--input", str(tmp_path / "q.csv"),
                          "--shard", "2/2", "--dry-run"], check=True, capture_output=True, text=True)
    assert "2 câu" in res.stdout and "  1: câu hỏi 1" in res.stdout and "  3: câu hỏi 3" in res.stdout


def test_parse_and_pick_ids(tmp_path):
    from vn_legal_graph.qa.batch import parse_ids, pick_ids

    (tmp_path / "ids.txt").write_text("3\n1\n", encoding="utf-8")
    assert parse_ids(str(tmp_path / "ids.txt")) == ["3", "1"]
    assert parse_ids("3, 1;5") == ["3", "1", "5"]
    rows = [{"id": str(i), "cau_hoi": f"câu {i}"} for i in range(5)]
    assert [r["id"] for r in pick_ids(rows, "id", ["3", "1"])] == ["1", "3"]  # file order kept
    import pytest

    with pytest.raises(KeyError):
        pick_ids(rows, "id", ["1", "9"])


def test_dry_run_with_ids(tmp_path):
    write_csv(str(tmp_path / "q.csv"), [{"id": str(i), "cau_hoi": f"câu hỏi {i}"} for i in range(6)])
    res = subprocess.run([sys.executable, "scripts/answer_batch.py", "--input", str(tmp_path / "q.csv"),
                          "--ids", "4,1,5", "--shard", "1/2", "--dry-run"], check=True, capture_output=True, text=True)
    assert "2 câu" in res.stdout and "  1: câu hỏi 1" in res.stdout and "  5: câu hỏi 5" in res.stdout
    bad = subprocess.run([sys.executable, "scripts/answer_batch.py", "--input", str(tmp_path / "q.csv"),
                          "--ids", "1,99", "--dry-run"], capture_output=True, text=True)
    assert bad.returncode != 0 and "99" in bad.stderr


def test_citation_check_text():
    from vn_legal_graph.qa.batch import citation_check_text

    rows = [{"cite": "BLHS Điều 134 khoản 6 điểm a", "trong_tai_lieu": True, "trich_dan_co_that": True,
             "vi_tri": "khoản 6", "khop_vi_tri": False},
            {"cite": "BLHS Điều 134 khoản 1 điểm b", "trong_tai_lieu": True, "trich_dan_co_that": True,
             "vi_tri": "khoản 1 điểm b", "khop_vi_tri": True},
            {"cite": "BLHS Điều 173", "trong_tai_lieu": False, "trich_dan_co_that": None, "vi_tri": None, "khop_vi_tri": None}]
    assert citation_check_text(rows).splitlines() == [
        "BLHS Điều 134 khoản 6 điểm a: LỆCH: đoạn trích nằm ở khoản 6",
        "BLHS Điều 134 khoản 1 điểm b: đúng vị trí (khoản 1 điểm b)",
        "BLHS Điều 173: điều không có trong tài liệu đưa vào"]
    assert citation_check_text([], ["Điều 174"]) == "Nêu trong câu trả lời nhưng không ghi căn cứ: Điều 174"


def test_excel_row_notes_collapsed_points():
    r = _result("5")
    r["tra_loi"]["gop_diem"] = ["Điều 134 khoản 1: gộp 3 điểm (a, b, c) thành cả khoản"]
    assert excel_row(r)[10] == "Tự động gộp: Điều 134 khoản 1: gộp 3 điểm (a, b, c) thành cả khoản"


def test_ref_date_and_rewrites_from(tmp_path):
    import importlib.util

    import pytest

    spec = importlib.util.spec_from_file_location("answer_batch", "scripts/answer_batch.py")
    ab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ab)
    assert ab.ref_date_label("12/2026") == "tháng 12/2026" == ab.ref_date_label(" 12 / 2026 ")
    for bad in ("2026-12", "13/2026", ""):
        with pytest.raises(SystemExit):
            ab.ref_date_label(bad)
    run = tmp_path / "run1.json"
    run.write_text(json.dumps([{"id": 1, "dien_dat_lai": "A"}, {"id": "2", "dien_dat_lai": ""}]), encoding="utf-8")
    assert ab.load_rewrites(str(run)) == {"1": "A", "2": ""}

    write_csv(str(tmp_path / "q.csv"), [{"id": str(i), "cau_hoi": f"câu {i}"} for i in (1, 2, 3)])
    base = [sys.executable, "scripts/answer_batch.py", "--input", str(tmp_path / "q.csv"), "--dry-run",
            "--reasoning-mode", "full", "--ref-date", "12/2026", "--rewrites-from", str(run)]
    res = subprocess.run(base + ["--ids", "1,2"], check=True, capture_output=True, text=True)
    assert "tháng 12/2026" in res.stdout and "lấy từ" in res.stdout
    res = subprocess.run(base, capture_output=True, text=True)
    assert res.returncode != 0 and "1 câu không có câu diễn đạt lại" in res.stderr


def test_manifest_records_code_graph_prompts_and_ids(tmp_path):
    import os

    from vn_legal_graph.run_manifest import build_manifest, write_manifest

    m = build_manifest(os.getcwd(), argv=["x"], qa_cfg={"ngay_hien_tai": "tháng 12/2026"},
                       llm={"provider": "vllm", "model": "m", "temperature": 0.0},
                       graph_path="outputs/hierargraph.pkl", ids=["b", "a"])
    assert m["git"]["commit"] and isinstance(m["git"]["uncommitted_files"], int)
    assert len(m["prompt_sources_sha256"]["vn_legal_graph/prompts/vi.py"]) == 64
    assert m["questions"]["n"] == 2 and m["questions"]["ids"] == ["b", "a"]
    assert "api_key" not in json.dumps(m)
    write_manifest(str(tmp_path / "r.manifest.json"), m)
    assert json.load(open(tmp_path / "r.manifest.json", encoding="utf-8"))["qa_cfg"]["ngay_hien_tai"] == "tháng 12/2026"


def test_no_graph_baseline_answers_without_graph_or_retrieval(tmp_path, monkeypatch):
    """--no-graph: one LLM answer per question from pipeline.answer_without_graph;
    the graph and the embedder are never loaded."""
    import importlib.util
    from types import SimpleNamespace

    import vn_legal_graph.config as config_mod
    import vn_legal_graph.embedding as embedding_mod
    import vn_legal_graph.graph.graph_db as graph_db_mod
    import vn_legal_graph.llm as llm_mod

    write_csv(str(tmp_path / "q.csv"), [{"id": "7", "cau_hoi": "Lấy trộm xe máy 20 triệu bị xử lý thế nào?"}])
    res = subprocess.run([sys.executable, "scripts/answer_batch.py", "--input", str(tmp_path / "q.csv"),
                          "--dry-run", "--no-graph"], check=True, capture_output=True, text=True)
    assert "Baseline LLM không truy xuất (không đồ thị, không văn bản luật): BẬT" in res.stdout
    assert "Tối đa 2 lời gọi LLM mỗi câu" in res.stdout

    prompts = []

    class FakeClient:
        def __init__(self, config=None):
            self.llm_config = SimpleNamespace(provider="fake", model="m", temperature=0.0, base_url="http://x")
            self.config = SimpleNamespace(cache_dir="")

        def generate(self, prompt, max_tokens=None):
            prompts.append(prompt)
            return ('{"cau_tra_loi": "Bị truy cứu về tội trộm cắp tài sản theo khoản 1 Điều 173 BLHS, phạt tù đến 3 năm.",'
                    ' "toi_danh": ["Tội trộm cắp tài sản"], "dieu_luat": [{"luat": "BLHS", "dieu": "173", "khoan": "1"}]}')

    def never(*a, **k):
        raise AssertionError("graph or embedder loaded in a --no-graph run")

    monkeypatch.setattr(config_mod.AppConfig, "from_env_file", staticmethod(lambda *a, **k: None))
    monkeypatch.setattr(llm_mod, "LLMClient", FakeClient)
    monkeypatch.setattr(graph_db_mod.HierarGraph, "load", staticmethod(never))
    monkeypatch.setattr(embedding_mod, "embedder_from_config", never)
    spec = importlib.util.spec_from_file_location("answer_batch", "scripts/answer_batch.py")
    ab = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ab)
    (tmp_path / "outputs").mkdir()
    q = str(tmp_path / "q.csv")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["answer_batch.py", "--input", q, "--no-graph", "--tag", "base"])
    ab.main()
    out = json.loads((tmp_path / "outputs" / "answers_m_base.json").read_text(encoding="utf-8"))
    assert len(prompts) <= 2 and "Lấy trộm xe máy 20 triệu" in prompts[0]  # a short answer is asked once more
    assert out[0]["id"] == "7" and out[0]["dieu_dung_de_tra_loi"] == [] and not out[0]["tra_loi_loi"]
    assert out[0]["tra_loi"]["dieu_luat"][0]["dieu"] == "173"
    manifest = json.loads((tmp_path / "outputs" / "answers_m_base.manifest.json").read_text(encoding="utf-8"))
    assert manifest["qa_cfg"]["no_graph"] is True
