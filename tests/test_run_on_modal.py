"""Tests for scripts/run_on_modal.py (no Modal call)."""
import importlib.util
import subprocess
import sys

from vn_legal_graph.qa.batch import write_csv

spec = importlib.util.spec_from_file_location("run_on_modal", "scripts/run_on_modal.py")
rom = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rom)


def test_modal_constants_read_without_modal():
    c = rom.modal_constants("modal_app.py")
    assert c["MODEL"] and c["GPU"] and c["MAX_CONTAINERS"] == 1
    assert c["PARALLEL"] >= 1 and c["GPU"] in rom.GPU_USD_PER_SECOND


def test_load_env_file(tmp_path):
    f = tmp_path / "p.env"
    f.write_text("# note\nexport A=1\nB='x y'\n\nC=\"z\"\nnot a line\n", encoding="utf-8")
    assert rom.load_env_file(str(f), base={}) == {"A": "1", "B": "x y", "C": "z"}


def test_load_env_file_expands_variables_like_a_shell(tmp_path):
    # .modal_proxy.env writes LLM_BASE_URL=$QWEN_MODAL_URL (run 2026-11-21 failed with MissingSchema)
    f = tmp_path / "p.env"
    f.write_text("URL=https://x.modal.run\nexport LLM_BASE_URL=$URL\nexport UI=\"${URL}/v1\"\n"
                 "LIT='$URL'\nHOME_DIR=$H/a\nMISSING=$NOPE\n", encoding="utf-8")
    env = rom.load_env_file(str(f), base={"H": "/home"})
    assert env["LLM_BASE_URL"] == "https://x.modal.run" and env["UI"] == "https://x.modal.run/v1"
    assert env["LIT"] == "$URL" and env["HOME_DIR"] == "/home/a" and env["MISSING"] == ""


def test_restart_limit_and_battery_check():
    assert rom.MAX_RESTARTS >= 1
    assert isinstance(rom.on_battery(), bool)  # False off macOS (no pmset)


def test_shards_and_command():
    assert rom.shard_names(2) == ["1/2", "2/2"] and rom.shard_names(1) == [""]
    assert rom.model_slug("qwen3.6:35b-a3b") == "qwen3.6_35b-a3b"

    class A:
        input, id_col, text_col, tag, ids, limit = "q.csv", "id", "cau_hoi", "t", "ids.txt", 0
    cmd = rom.batch_command(A, "1/2")
    assert cmd[1:3] == ["scripts/answer_batch.py", "--input"] and "--ids" in cmd and cmd[-2:] == ["--shard", "1/2"]
    assert "--limit" not in cmd


def test_dry_run_calls_nothing_on_modal(tmp_path):
    write_csv(str(tmp_path / "q.csv"), [{"id": str(i), "cau_hoi": f"câu hỏi {i}"} for i in range(5)])
    res = subprocess.run([sys.executable, "scripts/run_on_modal.py", "--input", str(tmp_path / "q.csv"),
                          "--ids", "1,3", "--tag", "thu", "--dry-run", "--env-file", "/nonexistent"],
                         check=True, capture_output=True, text=True)
    assert "2 câu" in res.stdout and "Kế hoạch" in res.stdout and "modal app stop" in res.stdout


def test_vllm_app_constants_and_server_env():
    c = rom.modal_constants("modal_vllm_app.py")
    assert c["PROVIDER"] == "vllm" and c["APP_NAME"] == "legal-qwen-vllm" and c["MAX_CONTAINERS"] == 1
    assert c["GPU"] in rom.GPU_USD_PER_SECOND and len(c["MODEL_REVISION"]) == 40
    env = rom.server_env(c, {"LLM_BASE_URL": "https://my-ws--legal-qwen-serve.modal.run"})
    assert env["LLM_PROVIDER"] == "vllm" and env["LLM_MODEL"] == c["MODEL"]
    assert env["LLM_BASE_URL"] == "https://my-ws--legal-qwen-vllm-serve.modal.run/v1"
    assert '"VLLM_VERSION"' in env["LLM_SERVER_INFO"]
    assert rom.server_env(c, {"LLM_BASE_URL_VLLM": "https://x.modal.run/v1/"})["LLM_BASE_URL"] == "https://x.modal.run/v1"
    ollama = rom.server_env(rom.modal_constants("modal_app.py"), {"LLM_BASE_URL": "https://w--legal-qwen-serve.modal.run"})
    assert ollama["LLM_PROVIDER"] == "ollama" and "LLM_BASE_URL" not in ollama  # keeps .modal_proxy.env's URL


def test_ref_date_and_rewrites_are_passed_to_answer_batch():
    class A:
        input, id_col, text_col, tag, ids, limit = "q.csv", "id", "cau_hoi", "t", "", 0
        ref_date, rewrites_from = "12/2026", "outputs/run1.json"
    cmd = rom.batch_command(A)
    assert cmd[cmd.index("--ref-date") + 1] == "12/2026"
    assert cmd[cmd.index("--rewrites-from") + 1] == "outputs/run1.json"
    assert "--no-graph" not in cmd
    A.no_graph = True
    assert "--no-graph" in rom.batch_command(A) and "--bm25" not in rom.batch_command(A)
    A.no_graph, A.bm25 = False, True
    assert "--bm25" in rom.batch_command(A) and "--no-graph" not in rom.batch_command(A)
    assert "--route-vote" not in rom.batch_command(A) and "--sentencing-articles" not in rom.batch_command(A)
    A.route_vote = A.sentencing_articles = A.article_notes = True
    assert {"--route-vote", "--sentencing-articles", "--article-notes"} <= set(rom.batch_command(A))


def test_probe_dry_run_calls_nothing_on_modal(tmp_path):
    import json as _json

    cache = tmp_path / "cache"
    cache.mkdir()
    for i, p in enumerate(["Đánh giá tình huống A", "luật sư tư vấn B"]):
        (cache / f"{i}.json").write_text(_json.dumps({"prompt": p, "response": "x"}), encoding="utf-8")
    res = subprocess.run([sys.executable, "scripts/run_on_modal.py", "--app-file", "modal_vllm_app.py",
                          "--probe-cache", str(cache), "--tag", "probe", "--dry-run", "--env-file", "/nonexistent"],
                         check=True, capture_output=True, text=True)
    assert "2 prompt" in res.stdout and "modal deploy modal_vllm_app.py" in res.stdout
    assert "modal app stop legal-qwen-vllm" in res.stdout
