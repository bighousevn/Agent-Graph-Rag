"""Tests for vn_legal_graph.llm caching, with a fake OpenAI client."""
from types import SimpleNamespace

from vn_legal_graph.config import AppConfig, LLMConfig
from vn_legal_graph.llm import LLMClient


class FakeOpenAI:
    def __init__(self, answers):
        self.answers = list(answers)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        text, finish = self.answers.pop(0)
        return SimpleNamespace(
            choices=[SimpleNamespace(finish_reason=finish, message=SimpleNamespace(content=text))]
        )


def client_with(tmp_path, answers):
    cfg = AppConfig(llm=LLMConfig(api_key="fake", model="m"), cache_dir=str(tmp_path))
    c = LLMClient(cfg)
    c._client = FakeOpenAI(answers)
    return c


def test_complete_answer_is_cached(tmp_path):
    c = client_with(tmp_path, [("ok", "stop")])
    assert c.generate("p") == "ok"
    assert c.generate("p") == "ok"  # from cache, no second API call
    assert len(c._client.calls) == 1


def test_truncated_answer_is_not_cached(tmp_path):
    c = client_with(tmp_path, [("[cụt", "length"), ('["đủ"]', "stop")])
    assert c.generate("p") == "[cụt"
    assert c.generate("p") == '["đủ"]'
    assert len(c._client.calls) == 2


def test_explicit_max_tokens_is_part_of_cache_key(tmp_path):
    c = client_with(tmp_path, [("a", "stop"), ("b", "stop")])
    assert c.generate("p") == "a"
    assert c.generate("p", max_tokens=4096) == "b"
    assert c._client.calls[1]["max_tokens"] == 4096
    assert c._cache_path("p") != c._cache_path("p", 4096)


def test_deepseek_request_disables_thinking_by_default(tmp_path):
    cfg = AppConfig(
        llm=LLMConfig(api_key="fake", model="deepseek-v4-pro", provider="deepseek"), cache_dir=str(tmp_path)
    )
    c = LLMClient(cfg)
    c._client = FakeOpenAI([("true", "stop")])
    c.generate("p", max_tokens=16)
    call = c._client.calls[0]
    assert call["extra_body"] == {"thinking": {"type": "disabled"}}
    assert call["temperature"] == cfg.llm.temperature
    assert call["max_tokens"] == 16


def test_deepseek_thinking_enabled_drops_temperature_and_raises_limit(tmp_path):
    cfg = AppConfig(
        llm=LLMConfig(api_key="fake", model="deepseek-v4-pro", provider="deepseek", thinking="enabled"),
        cache_dir=str(tmp_path),
    )
    c = LLMClient(cfg)
    c._client = FakeOpenAI([("true", "stop")])
    c.generate("p", max_tokens=16)
    call = c._client.calls[0]
    assert call["extra_body"] == {"thinking": {"type": "enabled"}}
    assert "temperature" not in call
    assert call["max_tokens"] >= 8192


def test_openai_request_has_no_extra_body(tmp_path):
    c = client_with(tmp_path, [("ok", "stop")])
    c.generate("p")
    assert "extra_body" not in c._client.calls[0]


def test_annotate_articles_parallel_keeps_order(tmp_path):
    from vn_legal_graph.law.judge_dep import annotate_articles

    def art(i, title):
        return {"id": i, "suffix": "", "title": title, "phan": "", "phan_title": "", "chuong": "", "chuong_title": "",
                "khoan": [{"so": 1, "text": f"nội dung {i}", "diem": []}], "preamble": ""}

    arts = [art(1, "Nhiệm vụ"), art(2, "Tội A"), art(3, "Tội B"), art(4, "Tội C")]

    class Fake:
        def generate(self, prompt, max_tokens=None):
            n = prompt.split("Điều ")[-1].split(".")[0]
            return f'["Có {n} không?"]'

    out = annotate_articles(arts, Fake(), workers=3)
    assert [a["judge_dep"] for a in out] == [[], ["Có 2 không?"], ["Có 3 không?"], ["Có 4 không?"]]


def test_qwen3_gets_no_think_and_think_block_is_stripped(tmp_path):
    cfg = AppConfig(llm=LLMConfig(api_key="ollama", model="Qwen/Qwen3-8B", provider="openai"), cache_dir=str(tmp_path))  # e.g. vLLM
    c = LLMClient(cfg)
    c._client = FakeOpenAI([("<think>\n\n</think>\n\n{\"a\": 1}", "stop")])
    assert c.generate("p") == '{"a": 1}'
    assert c._client.calls[0]["messages"][0]["content"] == "p\n/no_think"
    assert "extra_body" not in c._client.calls[0]


def test_other_models_prompt_unchanged(tmp_path):
    c = client_with(tmp_path, [("ok", "stop")])
    c.generate("p")
    assert c._client.calls[0]["messages"][0]["content"] == "p"


def test_ollama_uses_native_chat_without_thinking(tmp_path, monkeypatch):
    import requests

    sent = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "<think>\n\n</think>\n\ntrue"}, "done_reason": "stop"}

    monkeypatch.setattr(requests, "post", lambda url, json, timeout: sent.append((url, json)) or Resp())
    cfg = AppConfig(llm=LLMConfig(api_key="ollama", model="qwen3:8b-q8_0", provider="ollama",
                                  base_url="http://localhost:11434/v1"), cache_dir=str(tmp_path))
    c = LLMClient(cfg)
    assert c.generate("p", max_tokens=16) == "true"
    url, body = sent[0]
    assert url == "http://localhost:11434/api/chat" and body["think"] is False and body["stream"] is False
    assert body["messages"][0]["content"] == "p" and body["options"]["num_predict"] == 128
    assert c.generate("p", max_tokens=16) == "true" and len(sent) == 1  # cached


def test_ollama_sends_proxy_auth_headers_and_keeps_the_cache_key(tmp_path, monkeypatch):
    import requests

    sent = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "true"}, "done_reason": "stop"}

    monkeypatch.setattr(requests, "post", lambda url, json, timeout, headers: sent.append((url, headers)) or Resp())
    remote = LLMConfig(api_key="ollama", model="qwen3:8b-q8_0", provider="ollama",
                       base_url="https://ws--legal-qwen-serve.modal.run", headers={"Modal-Key": "k", "Modal-Secret": "s"})
    c = LLMClient(AppConfig(llm=remote, cache_dir=str(tmp_path)))
    assert c.generate("p", max_tokens=16) == "true"
    assert sent == [("https://ws--legal-qwen-serve.modal.run/api/chat", {"Modal-Key": "k", "Modal-Secret": "s"})]
    local = LLMConfig(api_key="ollama", model="qwen3:8b-q8_0", provider="ollama", base_url="http://localhost:11434/v1")
    assert LLMClient(AppConfig(llm=local, cache_dir=str(tmp_path)))._cache_path("p", 16) == c._cache_path("p", 16)


def test_ollama_per_call_think_override_and_distinct_cache_key(tmp_path, monkeypatch):
    import requests

    sent = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": '{"cau_tra_loi": "ok"}'}, "done_reason": "stop"}

    monkeypatch.setattr(requests, "post", lambda url, json, timeout: sent.append(json) or Resp())
    cfg = AppConfig(llm=LLMConfig(api_key="ollama", model="qwen3.6:35b-a3b", provider="ollama",
                                  base_url="http://localhost:11434/v1"), cache_dir=str(tmp_path))
    c = LLMClient(cfg)
    c.generate("p", max_tokens=16)
    c.generate("p", max_tokens=3072, think=True)
    assert sent[0]["think"] is False
    assert sent[1]["think"] is True and sent[1]["options"]["num_predict"] == 3072
    assert c._cache_path("p", 3072) != c._cache_path("p", 3072, think=True)


def test_qwen3_openai_think_override_omits_no_think(tmp_path):
    cfg = AppConfig(llm=LLMConfig(api_key="ollama", model="Qwen/Qwen3-8B", provider="openai"), cache_dir=str(tmp_path))
    c = LLMClient(cfg)
    c._client = FakeOpenAI([("<think>2026-2008=18</think>{\"a\": 1}", "stop")])
    assert c.generate("p", think=True) == '{"a": 1}'
    assert c._client.calls[0]["messages"][0]["content"] == "p"


def test_ollama_greedy_temperature_locks_seed_and_top_k(tmp_path, monkeypatch):
    import requests

    sent = []

    class Resp:
        def raise_for_status(self):
            pass

        def json(self):
            return {"message": {"content": "ok"}, "done_reason": "stop"}

    monkeypatch.setattr(requests, "post", lambda url, json, timeout: sent.append(json) or Resp())
    greedy = AppConfig(
        llm=LLMConfig(api_key="ollama", model="qwen3.6:35b-a3b", provider="ollama",
                      temperature=0.0, base_url="http://localhost:11434/v1"),
        cache_dir=str(tmp_path / "g"),
    )
    LLMClient(greedy).generate("p", max_tokens=16)
    opts_g = sent[0]["options"]
    assert opts_g["temperature"] == 0.0 and opts_g["seed"] == 42 and opts_g["top_k"] == 1 and opts_g["top_p"] == 1.0

    warm = AppConfig(
        llm=LLMConfig(api_key="ollama", model="qwen3.6:35b-a3b", provider="ollama",
                      temperature=0.7, base_url="http://localhost:11434/v1"),
        cache_dir=str(tmp_path / "w"),
    )
    LLMClient(warm).generate("p", max_tokens=16)
    assert "top_k" not in sent[1]["options"] and "seed" not in sent[1]["options"]


def test_cut_answer_with_explicit_limit_is_cached_for_exact_replay(tmp_path):
    import json

    c = client_with(tmp_path, [("[cụt", "length")])
    assert c.generate("p", max_tokens=8) == "[cụt"
    assert c.generate("p", max_tokens=8) == "[cụt"  # replayed, not asked again
    assert len(c._client.calls) == 1
    assert json.load(open(c._cache_path("p", 8), encoding="utf-8"))["truncated"] is True


def test_vllm_provider_uses_template_switch_not_no_think(tmp_path):
    cfg = AppConfig(
        llm=LLMConfig(api_key="fake", model="Qwen/Qwen3.6-35B-A3B-FP8", provider="vllm", temperature=0.0,
                      headers={"Modal-Key": "k", "Modal-Secret": "s"}),
        cache_dir=str(tmp_path),
    )
    c = LLMClient(cfg)
    c._client = FakeOpenAI([("true", "stop")])
    c.generate("p", max_tokens=16)
    call = c._client.calls[0]
    assert call["messages"][0]["content"] == "p"  # no "/no_think" appended
    assert call["extra_body"] == {"chat_template_kwargs": {"enable_thinking": False}}
    assert call["temperature"] == 0.0 and call["seed"] == 42
    ollama = LLMClient(AppConfig(llm=LLMConfig(model="Qwen/Qwen3.6-35B-A3B-FP8", provider="ollama", temperature=0.0),
                                 cache_dir=str(tmp_path)))
    assert c._cache_path("p", 16) != ollama._cache_path("p", 16)


def test_raw_chat_is_never_cached(tmp_path):
    c = client_with(tmp_path, [("a", "stop"), ("b", "length")])
    assert c.raw_chat("p", 16) == ("a", False)
    assert c.raw_chat("p", 16) == ("b", True)
    assert not list(tmp_path.iterdir())
