#!/usr/bin/env python3
"""Does the LLM server give the same answer to the same prompt? Replays
prompts saved in an LLM cache directory (one earlier run) against the live
server --repeats times, in a new random order each time and --concurrency
requests at once (as a real run batches them), and reports the share of
prompts whose answers were identical every time, by prompt kind.

Why: the 106-question runs of 2026-12-19 sent 1,683 prompts word for word in
both runs; only 84% got the same answer (Step 1 restatement 12%, element
judging 68%), and the canary with PARALLEL=1 still differed on its 2nd call.
A serving setup is fit for reported runs only if this probe gives ~100%.

    python scripts/determinism_probe.py --cache-dir .cache/llm_canary15_det_r1 --dry-run
    python scripts/run_on_modal.py --app-file modal_vllm_app.py --probe-cache .cache/llm_canary15_det_r1 --tag probe_vllm

Never writes to the LLM cache (LLMClient.raw_chat).
"""
import argparse
import collections
import glob
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Dict, List, Tuple

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# First words of each prompt template (vn_legal_graph/prompts/vi.py and the
# reasoning modules), to report the rate per pipeline step.
KINDS = (
    ("Coverage Critic", "coverage_critic"),
    ("Verification Planner", "cove_plan"),
    ("đối chiếu văn bản luật ĐỘC LẬP", "cove_answer"),
    ("So sánh CÂU TRẢ LỜI NHÁP", "cove_judge"),
    ("diễn đạt lại câu hỏi của người dân", "step1_rewrite"),
    ("tối đa ba tội danh", "crime_guess"),
    ("KHÔNG gắn riêng với một tội", "legal_issues"),
    ("Các yếu tố cần xét", "judge_elements"),
    ("Yếu tố thỏa mãn", "judge_final"),
    ("Đánh giá tình huống", "judge_simple"),
    ("luật sư tư vấn", "answer"),
)


def prompt_kind(prompt: str) -> str:
    for marker, name in KINDS:
        if marker in prompt:
            return name
    return "other"


def load_prompts(cache_dir: str) -> List[str]:
    out = []
    for path in sorted(glob.glob(os.path.join(cache_dir, "*.json"))):
        try:
            out.append(json.load(open(path, encoding="utf-8"))["prompt"])
        except (OSError, ValueError, KeyError):
            continue
    return out


def sample_prompts(prompts: List[str], n: int, seed: int = 42) -> List[str]:
    """n prompts spread over the kinds (round robin), fixed by seed."""
    rng = random.Random(seed)
    by_kind: Dict[str, List[str]] = collections.defaultdict(list)
    for p in prompts:
        by_kind[prompt_kind(p)].append(p)
    for lst in by_kind.values():
        rng.shuffle(lst)
    picked: List[str] = []
    while len(picked) < n and any(by_kind.values()):
        for k in sorted(by_kind):
            if by_kind[k] and len(picked) < n:
                picked.append(by_kind[k].pop())
    return picked


def probe(prompts: List[str], chat: Callable[[str], Tuple[str, bool]], repeats: int = 2,
          concurrency: int = 8, seed: int = 42) -> Dict:
    """chat(prompt) -> (text, truncated). Returns per-kind and overall rates."""
    rng = random.Random(seed)
    answers: List[List[str]] = [[] for _ in prompts]
    for _ in range(repeats):
        order = list(range(len(prompts)))
        rng.shuffle(order)
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            for i, (text, _trunc) in zip(order, pool.map(lambda j: chat(prompts[j]), order)):
                answers[i].append(text)
    rows = []
    for p, a in zip(prompts, answers):
        rows.append({"kind": prompt_kind(p), "identical": len(set(a)) == 1, "n_distinct": len(set(a)),
                     "prompt_head": p[:80]})
    kinds = collections.defaultdict(lambda: [0, 0])
    for r in rows:
        kinds[r["kind"]][0] += 1
        kinds[r["kind"]][1] += r["identical"]
    same = sum(r["identical"] for r in rows)
    return {
        "n_prompts": len(rows), "repeats": repeats, "concurrency": concurrency,
        "identical": same, "identical_rate": same / len(rows) if rows else None,
        "by_kind": {k: {"n": n, "identical": s, "rate": s / n} for k, (n, s) in sorted(kinds.items())},
        "rows": rows,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache-dir", required=True, help="LLM cache of an earlier run (prompts are read from it).")
    ap.add_argument("--n", type=int, default=120, help="Prompts to replay (spread over the kinds).")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--max-tokens", type=int, default=768)
    ap.add_argument("--out", default="outputs/determinism_probe.json")
    ap.add_argument("--dotenv-path", default=".env")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    prompts = sample_prompts(load_prompts(args.cache_dir), args.n)
    kinds = collections.Counter(prompt_kind(p) for p in prompts)
    chars = sum(len(p) for p in prompts)
    print(f"{len(prompts)} prompt từ {args.cache_dir} × {args.repeats} lần = {len(prompts) * args.repeats} lời gọi "
          f"(~{chars * args.repeats / 3.5 / 1e6:.2f} triệu token vào, tối đa {args.max_tokens} token ra mỗi lời gọi); "
          f"theo loại: {dict(kinds)}")
    if args.dry_run or not prompts:
        return

    from vn_legal_graph.config import AppConfig
    from vn_legal_graph.llm import LLMClient

    client = LLMClient(AppConfig.from_env_file(args.dotenv_path))
    print(f"LLM: {client.llm_config.provider} / {client.llm_config.model} / temperature {client.llm_config.temperature}")
    res = probe(prompts, lambda p: client.raw_chat(p, args.max_tokens), args.repeats, args.concurrency)
    res["llm"] = {"provider": client.llm_config.provider, "model": client.llm_config.model,
                  "temperature": client.llm_config.temperature}
    res["server"] = os.environ.get("LLM_SERVER_INFO") or None
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=2)
    print(f"Giống hệt qua {args.repeats} lần: {res['identical']}/{res['n_prompts']} ({res['identical_rate']:.1%})")
    for k, v in res["by_kind"].items():
        print(f"  {k:18} {v['identical']:4}/{v['n']:<4} {v['rate']:.0%}")
    print(f"Đã ghi {args.out}")


if __name__ == "__main__":
    main()
