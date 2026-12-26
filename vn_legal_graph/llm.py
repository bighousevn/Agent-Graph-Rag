"""OpenAI-compatible LLM client used for all extraction steps
(judge_dep questions, judicial-guidance linking, later: case feature
extraction and cluster summarization).

Kept provider-agnostic on purpose: point LLM_BASE_URL / LLM_MODEL at
OpenAI, DeepSeek, or any other OpenAI-compatible endpoint via .env.

Every call is cached to disk by a hash of (model, prompt, temperature) so
re-running a script after a crash, or during development, does not
re-spend API budget on prompts already answered.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
from typing import Optional

from .config import AppConfig, LLMConfig


class LLMError(RuntimeError):
    pass


THINK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


def no_think(model: str, thinking: str) -> bool:
    """Qwen3 thinks by default; "/no_think" in the message switches it off
    on any server (Ollama, vLLM), like DeepSeek's thinking flag. Provider
    "vllm" uses the chat template switch instead (see _request_kwargs)."""
    return "qwen3" in model.lower() and thinking != "enabled"


# OpenAI-compatible servers that take Qwen's chat-template switch
# ("chat_template_kwargs": {"enable_thinking": ...}) instead of "/no_think".
TEMPLATE_THINKING_PROVIDERS = ("vllm",)


def strip_think(text: str) -> str:
    return THINK_RE.sub("", text).strip()


# Ollama: the native /api/chat with "think": false. Through the OpenAI
# endpoint "/no_think" was not enough (Kaggle run 2026-10-08: 1,028 of the
# true/false judge calls hit their 16-token limit while the model thought).
# Short limits get a floor so a stray prefix does not cut the answer; the
# cache key keeps the caller's limit.
OLLAMA_MIN_PREDICT = 128


class LLMClient:
    def __init__(self, config: Optional[AppConfig] = None):
        self.config = config or AppConfig.from_env_file()
        self.llm_config: LLMConfig = self.config.llm
        self._client = None  # lazy: avoid requiring `openai` pkg for dry runs
        self._lock = threading.Lock()  # generate() may be called from worker threads

    def _get_client(self):
        with self._lock:
            return self._get_client_unlocked()

    def _get_client_unlocked(self):
        if self._client is None:
            try:
                from openai import OpenAI
            except ImportError as e:  # pragma: no cover
                raise LLMError(
                    "The `openai` package is required to call the LLM. "
                    "Install it with `pip install openai`."
                ) from e
            if not self.llm_config.api_key:
                raise LLMError(
                    "No LLM_API_KEY configured. Set it in .env or the "
                    "environment before making LLM calls."
                )
            self._client = OpenAI(
                base_url=self.llm_config.base_url,
                api_key=self.llm_config.api_key,
                # Modal proxy auth (modal_vllm_app.py); none for public APIs.
                default_headers=self.llm_config.headers or None,
            )
        return self._client

    def _use_think(self, think: Optional[bool] = None) -> bool:
        return (self.llm_config.thinking == "enabled") if think is None else bool(think)

    def _cache_path(
        self, prompt: str, max_tokens: Optional[int] = None, think: Optional[bool] = None
    ) -> str:
        use_think = self._use_think(think)
        fields = {
            "model": self.llm_config.model,
            "temperature": self.llm_config.temperature,
            "prompt": prompt,
        }
        # Only an explicit per-call limit is part of the key, so entries
        # written before this field existed (default limit) stay valid.
        if max_tokens is not None:
            fields["max_tokens"] = max_tokens
        if self.llm_config.provider == "deepseek" and use_think:
            fields["thinking"] = "enabled"
        elif use_think:
            fields["think"] = True
        elif think is False and self.llm_config.thinking == "enabled":
            fields["think"] = False
        if self.llm_config.provider == "ollama":
            fields["ollama_native"] = True  # not the /v1 answers of the first Kaggle run
        elif self.llm_config.provider in TEMPLATE_THINKING_PROVIDERS:
            fields["provider"] = self.llm_config.provider  # never mixed with Ollama answers
        if self.llm_config.temperature <= 0:
            fields["greedy_seed"] = 42  # isolate deterministic greedy cache from older unseeded entries
        key = json.dumps(
            fields,
            ensure_ascii=False,
            sort_keys=True,
        )
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()
        cache_dir = self.config.cache_dir
        os.makedirs(cache_dir, exist_ok=True)
        return os.path.join(cache_dir, f"{digest}.json")

    def _request_kwargs(
        self, prompt: str, max_tokens: Optional[int], think: Optional[bool] = None
    ) -> dict:
        cfg = self.llm_config
        use_think = self._use_think(think)
        thinking_str = "enabled" if use_think else "disabled"
        if cfg.provider not in TEMPLATE_THINKING_PROVIDERS and no_think(cfg.model, thinking_str):
            prompt = prompt + "\n/no_think"
        kwargs = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens or cfg.max_tokens,
            "timeout": cfg.timeout,
        }
        if cfg.provider == "deepseek":
            # DeepSeek V4 models think by default; switched off unless asked,
            # so short answers (true/false, JSON) are not eaten by reasoning
            # and temperature still applies.
            kwargs["extra_body"] = {"thinking": {"type": thinking_str}}
            if use_think:
                kwargs["max_tokens"] = max(kwargs["max_tokens"], 8192)
                return kwargs
        elif cfg.provider in TEMPLATE_THINKING_PROVIDERS:
            kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": use_think}}
        kwargs["temperature"] = cfg.temperature
        if cfg.temperature <= 0:
            kwargs["seed"] = 42
        return kwargs

    @staticmethod
    def _ollama_options(cfg: LLMConfig, limit: int) -> dict:
        opts: dict = {"temperature": cfg.temperature, "num_predict": max(limit, OLLAMA_MIN_PREDICT)}
        if cfg.temperature <= 0:
            # Lock greedy sampling parameters so Ollama does not vary tie-breaking across runs.
            opts.update({"seed": 42, "top_k": 1, "top_p": 1.0})
        return opts

    def _ollama_chat(
        self, prompt: str, max_tokens: Optional[int], think: Optional[bool] = None
    ):
        """(text, truncated) from Ollama's native /api/chat."""
        import requests

        cfg = self.llm_config
        use_think = self._use_think(think)
        limit = max_tokens or cfg.max_tokens
        body = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": False,
            "think": use_think,
            "options": self._ollama_options(cfg, limit),
        }
        url = re.sub(r"/v1/?$", "", cfg.base_url.rstrip("/")) + "/api/chat"
        extra = {"headers": cfg.headers} if cfg.headers else {}  # Modal proxy auth (modal_app.py)
        resp = requests.post(url, json=body, timeout=cfg.timeout, **extra)
        resp.raise_for_status()
        data = resp.json()
        return strip_think(data["message"].get("content") or ""), data.get("done_reason") == "length"

    def _ollama_chat_stream(
        self, prompt: str, max_tokens: Optional[int], think: Optional[bool] = None, on_chunk=None
    ):
        """Stream tokens from Ollama's native /api/chat and return (full_text, truncated)."""
        import requests

        cfg = self.llm_config
        use_think = self._use_think(think)
        limit = max_tokens or cfg.max_tokens
        body = {
            "model": cfg.model,
            "messages": [{"role": "user", "content": prompt}],
            "stream": True,
            "think": use_think,
            "options": self._ollama_options(cfg, limit),
        }
        url = re.sub(r"/v1/?$", "", cfg.base_url.rstrip("/")) + "/api/chat"
        extra = {"headers": cfg.headers} if cfg.headers else {}
        chunks = []
        truncated = False
        with requests.post(url, json=body, timeout=cfg.timeout, stream=True, **extra) as resp:
            resp.raise_for_status()
            for raw_line in resp.iter_lines(decode_unicode=True):
                if not raw_line:
                    continue
                try:
                    data = json.loads(raw_line)
                except json.JSONDecodeError:
                    continue
                delta = (data.get("message") or {}).get("content") or ""
                if delta:
                    chunks.append(delta)
                    if on_chunk is not None:
                        on_chunk(delta)
                if data.get("done"):
                    truncated = data.get("done_reason") == "length"
                    break
        return strip_think("".join(chunks)), truncated

    def raw_chat(self, prompt: str, max_tokens: Optional[int] = None, think: Optional[bool] = None):
        """(text, truncated) for one call, never cached: for health checks and
        determinism probes (scripts/determinism_probe.py, run_on_modal.py)."""
        if self.llm_config.provider == "ollama":
            return self._ollama_chat(prompt, max_tokens, think=think)
        resp = self._get_client().chat.completions.create(**self._request_kwargs(prompt, max_tokens, think=think))
        choice = resp.choices[0]
        return strip_think(choice.message.content or ""), choice.finish_reason == "length"

    def generate(
        self,
        prompt: str,
        max_tokens: Optional[int] = None,
        retries: int = 3,
        retry_delay: float = 2.0,
        think: Optional[bool] = None,
        on_chunk=None,
    ) -> str:
        """Send a single-turn prompt to the configured LLM and return the
        text response. Cached on disk when config.cache_llm_calls is True.
        When `on_chunk` is provided on Ollama, streams token deltas live."""
        cache_path = (
            self._cache_path(prompt, max_tokens, think=think)
            if self.config.cache_llm_calls
            else None
        )
        if cache_path and os.path.exists(cache_path):
            with open(cache_path, "r", encoding="utf-8") as f:
                cached = json.load(f)["response"]
            if on_chunk is not None and cached:
                on_chunk(cached)
            return cached

        client = None if self.llm_config.provider == "ollama" else self._get_client()
        last_error: Optional[Exception] = None
        for attempt in range(1, retries + 1):
            try:
                if client is None:
                    if on_chunk is not None:
                        text, truncated = self._ollama_chat_stream(prompt, max_tokens, think=think, on_chunk=on_chunk)
                    else:
                        text, truncated = self._ollama_chat(prompt, max_tokens, think=think)
                else:
                    resp = client.chat.completions.create(
                        **self._request_kwargs(prompt, max_tokens, think=think)
                    )
                    choice = resp.choices[0]
                    text = strip_think(choice.message.content or "")
                    truncated = choice.finish_reason == "length"
                    if on_chunk is not None and text:
                        on_chunk(text)
                if truncated and max_tokens is None:
                    # Cut off by the default limit: return it (the caller's
                    # parser decides), but never cache it, or a re-run with
                    # a larger default would get the truncated answer back.
                    print(
                        f"Warning: LLM answer truncated at max_tokens="
                        f"{self.llm_config.max_tokens}; not cached."
                    )
                    return text
                if truncated:
                    # An explicit limit is part of the cache key, so a larger
                    # limit is a new key: caching the cut answer is safe and
                    # makes a re-run from cache replay this run exactly
                    # (before, every cut answer was asked again on re-runs).
                    print(f"Warning: LLM answer truncated at max_tokens={max_tokens}; cached as truncated.")
                if cache_path:
                    entry = {"prompt": prompt, "response": text}
                    if truncated:
                        entry["truncated"] = True
                    with open(cache_path, "w", encoding="utf-8") as f:
                        json.dump(entry, f, ensure_ascii=False)
                return text
            except Exception as e:  # noqa: BLE001 - broad on purpose, retried
                last_error = e
                if attempt < retries:
                    time.sleep(retry_delay * attempt)
        raise LLMError(f"LLM call failed after {retries} attempts: {last_error}")
