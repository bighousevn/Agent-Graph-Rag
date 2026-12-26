#!/usr/bin/env python3
"""Answer a question file with the model of modal_app.py on a Modal GPU, in
one go: download the model (if needed), deploy, check the model answers
without thinking, run answer_batch.py in --shards parallel parts against the
Modal URL, merge, and always stop the Modal app at the end (no GPU left
running).

The pipeline (rewrite, retrieval, prompts, citation check) runs on this
machine; only the LLM runs on Modal. Keep the machine awake: on macOS the
script runs `caffeinate` for its own lifetime. A run that stops halfway is
resumed from the LLM cache (.cache/llm) by running it again.

    python scripts/run_on_modal.py --input data/raw/fb/cau_hoi.csv \
        --ids results/qwen36_cham106/ids_106.txt --tag cham106 --out-dir results/qwen36_cham106
    python scripts/run_on_modal.py ... --dry-run     # plan and question count only, no Modal call

Batch-invariant vLLM server instead of Ollama (modal_vllm_app.py), and the
determinism probe that must pass before it is used for reported runs:

    python scripts/run_on_modal.py --app-file modal_vllm_app.py \
        --probe-cache .cache/llm_canary15_det_r1 --tag probe_vllm

Needs .modal_proxy.env (proxy token and URL, see modal_app.py) and `modal`
logged in (`modal setup`).
"""
import argparse
import ast
import json
import os
import re
import shutil
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

APP_NAME = "legal-qwen"  # modal_app.py; other app files set APP_NAME themselves
# Modal list prices per second (modal.com/pricing, read 2026-11-14), for the cost line only.
GPU_USD_PER_SECOND = {"T4": 0.000164, "L4": 0.000222, "A10": 0.000306, "L40S": 0.000542,
                      "A100-40GB": 0.000583, "A100-80GB": 0.000694, "H100": 0.001097}


def modal_constants(path: str) -> dict:
    """The upper-case string/int constants of modal_app.py (MODEL, GPU, ...), read without importing modal."""
    out = {}
    for node in ast.parse(open(path, encoding="utf-8").read()).body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id.isupper():
                    out[t.id] = node.value.value
    return out


def load_env_file(path: str, base=None) -> dict:
    """KEY=VALUE lines (optional `export`, quotes, # comments) of a shell env file,
    with $VAR / ${VAR} taken from earlier lines or base (as a shell would;
    single quotes keep $ as is). Values are never printed."""
    base = dict(os.environ if base is None else base)
    env = {}

    def expand(m):
        name = m.group(1) or m.group(2)
        return env.get(name, base.get(name, ""))

    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
        if m:
            raw = m.group(2).strip()
            if len(raw) >= 2 and raw[0] == raw[-1] == "'":
                env[m.group(1)] = raw[1:-1]
            else:
                env[m.group(1)] = re.sub(r"\$\{(\w+)\}|\$(\w+)", expand, raw.strip('"'))
    return env


def model_slug(model: str) -> str:
    return re.sub(r"[^\w.-]", "_", model)


def shard_names(n: int) -> list:
    return [f"{k}/{n}" for k in range(1, n + 1)] if n > 1 else [""]


def batch_command(args, shard: str = "") -> list:
    cmd = [sys.executable, "scripts/answer_batch.py", "--input", args.input, "--id-col", args.id_col,
           "--text-col", args.text_col, "--tag", args.tag]
    if getattr(args, "reasoning_mode", "v2") != "v2":
        cmd += ["--reasoning-mode", args.reasoning_mode]
    if getattr(args, "no_hop2_critic", False):
        cmd += ["--no-hop2-critic"]
    if getattr(args, "no_cove", False):
        cmd += ["--no-cove"]
    if getattr(args, "no_actor_decomposition", False):
        cmd += ["--no-actor-decomposition"]
    if getattr(args, "dev_rules", False):
        cmd += ["--dev-rules"]
    if getattr(args, "no_general_fixes", False):
        cmd += ["--no-general-fixes"]
    if getattr(args, "symbolic_engine", False):
        cmd += ["--symbolic-engine"]
    if getattr(args, "consult", False):
        cmd += ["--consult"]
    if getattr(args, "l4l", False):
        cmd += ["--l4l"]
    if getattr(args, "route_vote", False):
        cmd += ["--route-vote"]
    if getattr(args, "sentencing_articles", False):
        cmd += ["--sentencing-articles"]
    if getattr(args, "article_notes", False):
        cmd += ["--article-notes"]
    if getattr(args, "no_graph", False):
        cmd += ["--no-graph"]
    if getattr(args, "bm25", False):
        cmd += ["--bm25"]
    if getattr(args, "ref_date", ""):
        cmd += ["--ref-date", args.ref_date]
    if getattr(args, "rewrites_from", ""):
        cmd += ["--rewrites-from", args.rewrites_from]
    if args.ids:
        cmd += ["--ids", args.ids]
    if args.limit:
        cmd += ["--limit", str(args.limit)]
    if shard:
        cmd += ["--shard", shard]
    return cmd


def modal_cli() -> str:
    local = os.path.join(os.path.dirname(sys.executable), "modal")
    return local if os.path.exists(local) else "modal"


def run(cmd, **kw):
    print("$", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True, cwd=ROOT, **kw)


def server_env(const: dict, env: dict) -> dict:
    """LLM_* variables for the app file's server. Ollama (modal_app.py) keeps
    LLM_BASE_URL; a vLLM app is served at <workspace>--<APP_NAME>-serve and
    speaks the OpenAI API under /v1 (LLM_BASE_URL_VLLM overrides)."""
    provider = const.get("PROVIDER", "ollama")
    out = {"LLM_PROVIDER": provider, "LLM_MODEL": const["MODEL"],
           "LLM_SERVER_INFO": json.dumps(const, ensure_ascii=False, sort_keys=True)}
    if provider == "vllm":
        url = env.get("LLM_BASE_URL_VLLM", "")
        if not url:
            app = const.get("APP_NAME", APP_NAME)
            url = re.sub(r"--[a-z0-9-]+-serve\.modal\.run", f"--{app}-serve.modal.run",
                         env.get("LLM_BASE_URL", "").rstrip("/"))
        out["LLM_BASE_URL"] = url.rstrip("/") if url.rstrip("/").endswith("/v1") else url.rstrip("/") + "/v1"
    return out


def check_model(minutes: int = 15) -> None:
    """Wait for the cold start, then ask a true/false question twice: the model must answer at once, without thinking."""
    from vn_legal_graph.config import AppConfig
    from vn_legal_graph.judge.judge_law import parse_bool
    from vn_legal_graph.llm import LLMClient

    import requests

    client = LLMClient(AppConfig.from_env_file(os.path.join(ROOT, ".env")))
    q = "Trả lời đúng một từ true hoặc false: trộm cắp tài sản là tội phạm?"
    start, last = time.time(), None
    while time.time() - start < minutes * 60:
        try:
            client.raw_chat(q, 16)
            break
        except (requests.exceptions.InvalidURL, requests.exceptions.MissingSchema,
                requests.exceptions.InvalidSchema) as e:  # a config error, waiting will not help
            raise SystemExit(f"URL của Modal không hợp lệ ({type(e).__name__}): kiểm tra LLM_BASE_URL trong .modal_proxy.env")
        except requests.exceptions.HTTPError as e:
            if e.response is not None and e.response.status_code in (401, 403):
                raise SystemExit("Modal từ chối khóa proxy (401/403): kiểm tra MODAL_PROXY_KEY/SECRET")
            last = e
        except Exception as e:  # cold start: container + model load
            if getattr(e, "status_code", None) in (401, 403):  # OpenAI client (vLLM app)
                raise SystemExit("Modal từ chối khóa proxy (401/403): kiểm tra MODAL_PROXY_KEY/SECRET")
            last = e
        if last is not None:
            print(f"  đang khởi động GPU ({(time.time() - start) / 60:.0f} phút)...", flush=True)
            time.sleep(20)
    else:
        raise SystemExit(f"Model trên Modal không trả lời sau {minutes} phút: {type(last).__name__}")
    t = time.time()
    raw, truncated = client.raw_chat(q, 16)
    took = time.time() - t
    print(f"  thử: {raw!r}, {took:.1f}s (khởi động {(t - start) / 60:.1f} phút)", flush=True)
    if truncated or parse_bool(raw) is not True:
        raise SystemExit("Model vẫn suy nghĩ hoặc không trả lời true/false: dừng, không chạy tiếp")
    if took > 15:
        raise SystemExit(f"Một câu true/false mất {took:.0f}s: quá chậm, dừng")


MAX_RESTARTS = 5  # per part: a network drop (machine asleep, Wi-Fi) kills a part; it resumes from the LLM cache


def on_battery() -> bool:
    """macOS on battery: caffeinate cannot stop system sleep then, and a closed lid always sleeps."""
    try:
        return "Battery Power" in subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout
    except OSError:
        return False


def count_done(log_path: str) -> int:
    if not os.path.exists(log_path):
        return 0
    return sum(1 for line in open(log_path, encoding="utf-8") if line.startswith("["))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", default="", help="Question file (not needed with --probe-cache).")
    p.add_argument("--ids", default="", help="Only these question ids (comma list or a file), as answer_batch.py.")
    p.add_argument("--id-col", default="id")
    p.add_argument("--text-col", default="cau_hoi")
    p.add_argument("--tag", required=True)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--shards", type=int, default=0, help="Parallel parts (default: PARALLEL of modal_app.py).")
    p.add_argument("--out-dir", default="", help="Copy the merged .json/.xlsx and logs here.")
    p.add_argument("--env-file", default=".modal_proxy.env")
    p.add_argument("--skip-pull", action="store_true", help="The model is already in the Modal Volume.")
    p.add_argument("--keep-running", action="store_true", help="Do not stop the Modal app at the end.")
    p.add_argument("--reasoning-mode", default="v2", choices=["v2", "m1_m2", "m1_m2_m3", "full"])
    p.add_argument("--no-hop2-critic", action="store_true")
    p.add_argument("--no-cove", action="store_true")
    p.add_argument("--no-actor-decomposition", action="store_true")
    p.add_argument("--cache-dir", default="", help="Isolated LLM cache directory (avoids hitting stale .cache/llm).")
    p.add_argument("--app-file", default="modal_app.py", help="Modal app to serve the model (modal_vllm_app.py: batch-invariant vLLM).")
    p.add_argument("--ref-date", default="", help="MM/YYYY current date in prompts, passed to answer_batch.py.")
    p.add_argument("--dev-rules", action="store_true", help="Ablation only: answer_batch.py --dev-rules.")
    p.add_argument("--no-general-fixes", action="store_true", help="Baseline: answer_batch.py --no-general-fixes.")
    p.add_argument("--symbolic-engine", action="store_true", help="answer_batch.py --symbolic-engine.")
    p.add_argument("--consult", action="store_true", help="answer_batch.py --consult (JurisMA-style).")
    p.add_argument("--l4l", action="store_true", help="answer_batch.py --l4l (L4L-style solver step).")
    p.add_argument("--route-vote", action="store_true", help="answer_batch.py --route-vote (article selection).")
    p.add_argument("--sentencing-articles", action="store_true", help="answer_batch.py --sentencing-articles.")
    p.add_argument("--article-notes", action="store_true", help="answer_batch.py --article-notes (Chain-of-Note).")
    p.add_argument("--no-graph", action="store_true", help="Baseline: answer_batch.py --no-graph (LLM only, no retrieval).")
    p.add_argument("--bm25", action="store_true", help="Baseline: answer_batch.py --bm25 (plain RAG, no graph).")
    p.add_argument("--rewrites-from", default="", help="Answer file whose Step-1 restatements are reused.")
    p.add_argument("--probe-cache", default="", help="Run scripts/determinism_probe.py on this LLM cache instead of a question file.")
    p.add_argument("--probe-n", type=int, default=120)
    p.add_argument("--dry-run", action="store_true")
    args = p.parse_args()
    os.chdir(ROOT)

    if not args.input and not args.probe_cache:
        raise SystemExit("Cần --input (file câu hỏi) hoặc --probe-cache (thử độ lặp lại của server)")
    const = modal_constants(os.path.join(ROOT, args.app_file))
    model, gpu = const["MODEL"], const["GPU"]
    app_name = const.get("APP_NAME", APP_NAME)
    shards = shard_names(args.shards or int(const.get("PARALLEL", 1)))
    slug = model_slug(model)
    probe_out = f"outputs/determinism_probe_{args.tag}.json"
    probe_cmd = [sys.executable, "scripts/determinism_probe.py", "--cache-dir", args.probe_cache,
                 "--n", str(args.probe_n), "--concurrency", str(int(const.get("PARALLEL", 1))), "--out", probe_out]
    print(f"Model {model} trên GPU {gpu} (Modal, {args.app_file}, {const.get('PROVIDER', 'ollama')}), "
          f"{'thử độ lặp lại' if args.probe_cache else f'{len(shards)} phần song song'}, tag {args.tag}")
    run(probe_cmd + ["--dry-run"] if args.probe_cache else batch_command(args) + ["--dry-run"])
    if args.dry_run:
        pull = "" if args.skip_pull else f"modal run {args.app_file}::pull -> "
        work = "thử độ lặp lại" if args.probe_cache else "chạy -> gộp"
        print(f"Kế hoạch: {pull}modal deploy {args.app_file} -> thử model -> {work} -> modal app stop {app_name}")
        return

    os.environ.update(load_env_file(os.path.join(ROOT, args.env_file)))
    # Modal cuts every request at 150 s; a longer client timeout only hangs on a dead connection.
    os.environ.update({"LLM_TEMPERATURE": "0", "LLM_TIMEOUT": "170",
                       "LLM_API_KEY": os.environ.get("LLM_API_KEY") or "ollama", "PYTHONUNBUFFERED": "1",
                       **server_env(const, os.environ)})
    if args.cache_dir:
        os.environ["CACHE_DIR"] = args.cache_dir
    if not (os.environ.get("LLM_BASE_URL", "").startswith("https://") and os.environ.get("MODAL_PROXY_KEY")):
        raise SystemExit(f"{args.env_file}: LLM_BASE_URL không phải https://... hoặc thiếu MODAL_PROXY_KEY")
    awake = subprocess.Popen(["caffeinate", "-dimsu", "-w", str(os.getpid())]) if shutil.which("caffeinate") else None
    if on_battery():
        print("CẢNH BÁO: máy đang chạy pin. Hãy cắm sạc và mở nắp, nếu không máy vẫn ngủ và mất mạng giữa chừng.", flush=True)

    t0, gpu_from = time.time(), None
    try:
        if not args.skip_pull:
            run([modal_cli(), "run", f"{args.app_file}::pull"])
        run([modal_cli(), "deploy", args.app_file])
        gpu_from = time.time()
        check_model()
        if args.probe_cache:
            run(probe_cmd)
            if args.out_dir:
                os.makedirs(args.out_dir, exist_ok=True)
                shutil.copy(probe_out, args.out_dir)
            return

        os.makedirs("outputs", exist_ok=True)
        logs = {s: f"outputs/tra_loi_{args.tag}{'_phan' + s.replace('/', '-') if s else ''}.log" for s in shards}
        def launch(s, mode="w"):
            return subprocess.Popen(batch_command(args, s), cwd=ROOT, stdout=open(logs[s], mode),
                                    stderr=subprocess.STDOUT)

        procs = {s: launch(s) for s in shards}
        restarts = {s: 0 for s in shards}
        while True:
            for s, pr in procs.items():
                if pr.poll() not in (None, 0) and restarts[s] < MAX_RESTARTS:
                    restarts[s] += 1
                    print(f"  phần {s or 'toàn bộ'} lỗi (mã {pr.returncode}, xem {logs[s]}); chạy lại lần "
                          f"{restarts[s]}/{MAX_RESTARTS} sau 30 giây, các câu đã xong lấy từ cache", flush=True)
                    time.sleep(30)
                    procs[s] = launch(s, "a")
            if all(pr.poll() is not None for pr in procs.values()):
                break
            time.sleep(60)
            done = {s or "toàn bộ": count_done(logs[s]) for s in shards}
            print(time.strftime("%H:%M"), "đã xong (câu):", done,
                  f"| {(time.time() - gpu_from) / 60:.0f} phút GPU", flush=True)
        failed = {s: pr.returncode for s, pr in procs.items() if pr.returncode}
        if failed:
            raise SystemExit(f"Phần lỗi {failed}; xem {[logs[s] for s in failed]}. Chạy lại lệnh này để tiếp tục từ cache.")

        merged = f"outputs/answers_{slug}_{args.tag}.json"
        if shards != [""]:
            parts = [f"outputs/answers_{slug}_{args.tag}_phan{s.replace('/', '-')}.json" for s in shards]
            run([sys.executable, "scripts/answer_batch.py", "--merge", *parts, "--merge-out", merged])
        if args.out_dir:
            os.makedirs(args.out_dir, exist_ok=True)
            for f in [merged, os.path.splitext(merged)[0] + ".xlsx", *logs.values()]:
                if os.path.exists(f):
                    shutil.copy(f, args.out_dir)
            print("Kết quả ở", args.out_dir)
    finally:
        if not args.keep_running:
            subprocess.run([modal_cli(), "app", "stop", "--yes", app_name], cwd=ROOT)
            print("Đã tắt Modal app", app_name, flush=True)
        if gpu_from:
            secs = time.time() - gpu_from
            rate = GPU_USD_PER_SECOND.get(gpu)
            cost = f", tối đa ~{secs * rate:.2f} USD" if rate else ""
            print(f"Tổng {(time.time() - t0) / 60:.0f} phút; GPU có thể bật tối đa ~{secs / 60:.0f} phút{cost} "
                  "(GPU chỉ chạy khi có lời gọi tới; chưa tính CPU và 5 phút chờ tắt). Số thật: Modal -> Usage")
        if awake:
            awake.terminate()


if __name__ == "__main__":
    main()
