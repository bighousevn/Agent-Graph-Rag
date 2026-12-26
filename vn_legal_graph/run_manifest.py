"""What a result file was made with, written next to it, so a number in the
report can be traced to its code, graph, prompts, model and settings.

Run 2026-12-19/20 showed why: the 106-question results carry no record of
the commit (33 files uncommitted), the Ollama settings (PARALLEL, KV cache
type, flash attention changed between runs), the reference date in the
prompts (date.today()), or the canary ID list (kept in /tmp, since lost).
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import platform
import subprocess
from typing import Dict, Iterable, Optional

# Source files whose text reaches the LLM prompts or decides what is shown.
PROMPT_SOURCES = (
    "vn_legal_graph/prompts/vi.py",
    "vn_legal_graph/qa/pipeline.py",
    "vn_legal_graph/judge/judge_law.py",
    "vn_legal_graph/reasoning/decompose.py",
    "vn_legal_graph/reasoning/planner.py",
    "vn_legal_graph/reasoning/symbolic.py",
    "vn_legal_graph/reasoning/syllogism.py",
    "vn_legal_graph/reasoning/verifier.py",
)


def sha256_file(path: str, chunk: int = 1 << 20) -> Optional[str]:
    if not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def sha256_text(items: Iterable[str]) -> str:
    h = hashlib.sha256()
    for x in items:
        h.update(str(x).encode("utf-8"))
        h.update(b"\0")
    return h.hexdigest()


def _git(root: str, *args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, timeout=20).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return ""


def git_state(root: str) -> Dict:
    dirty = [line[3:] for line in _git(root, "status", "--porcelain").splitlines() if line.strip()]
    return {
        "commit": _git(root, "rev-parse", "HEAD") or None,
        "branch": _git(root, "rev-parse", "--abbrev-ref", "HEAD") or None,
        "uncommitted_files": len(dirty),
        # A dirty tree is not reproducible from the commit alone: keep a hash
        # of the diff so two runs can at least be shown to share it.
        "diff_sha256": sha256_text([_git(root, "diff", "HEAD")]) if dirty else None,
    }


def build_manifest(
    root: str,
    *,
    argv: Iterable[str],
    qa_cfg: Dict,
    llm: Dict,
    graph_path: str,
    ids: Iterable[str],
    extra: Optional[Dict] = None,
) -> Dict:
    """llm: provider, model, temperature, base_url host (never keys or headers)."""
    ids = [str(i) for i in ids]
    prompt_files = {p: sha256_file(os.path.join(root, p)) for p in PROMPT_SOURCES}
    server_info = os.environ.get("LLM_SERVER_INFO", "")
    return {
        "created": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "argv": list(argv),
        "git": git_state(root),
        "graph": {"path": graph_path, "sha256": sha256_file(os.path.join(root, graph_path) if not os.path.isabs(graph_path) else graph_path)},
        "prompt_sources_sha256": prompt_files,
        "qa_cfg": qa_cfg,
        "llm": llm,
        "server": json.loads(server_info) if server_info.strip().startswith("{") else (server_info or None),
        "questions": {"n": len(ids), "ids_sha256": sha256_text(ids), "ids": ids},
        "python": platform.python_version(),
        **(extra or {}),
    }


def write_manifest(path: str, manifest: Dict) -> None:
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2, default=str)
    os.replace(tmp, path)
