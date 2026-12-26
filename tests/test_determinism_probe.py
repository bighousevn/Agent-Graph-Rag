"""scripts/determinism_probe.py with fake servers (no LLM)."""
import importlib.util
import itertools
import json

spec = importlib.util.spec_from_file_location("determinism_probe", "scripts/determinism_probe.py")
dp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dp)


def test_prompt_kinds_cover_the_pipeline_templates():
    assert dp.prompt_kind("... diễn đạt lại câu hỏi của người dân ...") == "step1_rewrite"
    assert dp.prompt_kind("Bạn là bộ kiểm tra độ phủ căn cứ pháp lý (Coverage Critic)") == "coverage_critic"
    assert dp.prompt_kind("xin chào") == "other"


def test_probe_separates_a_stable_server_from_an_unstable_one():
    prompts = [f"Đánh giá tình huống {i}" for i in range(6)] + ["luật sư tư vấn x"]
    stable = dp.probe(prompts, lambda p: (p.upper(), False), repeats=3, concurrency=4)
    assert stable["identical"] == 7 and stable["identical_rate"] == 1.0
    counter = itertools.count()
    unstable = dp.probe(prompts, lambda p: ("true" if "tư vấn" in p else f"{next(counter)}", False), repeats=2)
    assert unstable["identical"] == 1
    assert unstable["by_kind"]["judge_simple"] == {"n": 6, "identical": 0, "rate": 0.0}


def test_sample_spreads_over_kinds_and_is_fixed_by_seed(tmp_path):
    for i in range(10):
        p = ("Đánh giá tình huống " if i < 8 else "luật sư tư vấn ") + str(i)
        (tmp_path / f"{i}.json").write_text(json.dumps({"prompt": p, "response": ""}), encoding="utf-8")
    prompts = dp.load_prompts(str(tmp_path))
    s = dp.sample_prompts(prompts, 4)
    assert sum("tư vấn" in p for p in s) == 2  # round robin, not 4 of the common kind
    assert s == dp.sample_prompts(prompts, 4)
