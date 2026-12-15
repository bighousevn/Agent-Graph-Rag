"""Deploy ONLY the LegalGraphRAG Backend API (FastAPI + SSE + HierarGraph + Embedder) on Modal.

Frontend (`frontend/`) is hosted separately (e.g. GitHub Pages / Vercel / Cloudflare Pages)
and calls this public HTTPS backend API over CORS.

Architecture:
- Modal GPU (`modal_app.py` / `legal-qwen`): Qwen3.6-35B-A3B on A100-80GB (scales to zero).
- Modal CPU (`modal_api_app.py` / `legal-ai-api`): FastAPI SSE + 2,136-article HierarGraph
  + Vietnamese Bi-Encoder (scales to zero, talks to `legal-qwen` via encrypted Modal Secret).

Deploy backend:
    .venv/bin/modal deploy modal_app.py
    .venv/bin/modal deploy modal_api_app.py
"""
from __future__ import annotations

import os
import re
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parent


def _load_proxy_secret() -> modal.Secret:
    """Load .modal_proxy.env (supporting `export` and `$VAR`) into an encrypted Modal Secret
    without ever printing values."""
    env_path = ROOT / ".modal_proxy.env"
    parsed: dict[str, str] = {}
    if env_path.is_file():
        def _expand(m: re.Match) -> str:
            name = m.group(1) or m.group(2)
            return parsed.get(name, "")

        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            m = re.match(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
            if not m:
                continue
            raw = m.group(2).strip()
            if len(raw) >= 2 and raw[0] == raw[-1] == "'":
                parsed[m.group(1)] = raw[1:-1]
            else:
                parsed[m.group(1)] = re.sub(r"\$\{(\w+)\}|\$(\w+)", _expand, raw.strip('"'))

    base_url = parsed.get("UI_LLM_BASE_URL") or parsed.get("LLM_BASE_URL") or ""
    payload = {
        "UI_LLM_BASE_URL": base_url,
        "UI_LLM_MODEL": "qwen3.6:35b-a3b",
        "MODAL_PROXY_KEY": parsed.get("MODAL_PROXY_KEY", ""),
        "MODAL_PROXY_SECRET": parsed.get("MODAL_PROXY_SECRET", ""),
        "GRAPH_PATH": "/app/outputs/hierargraph.pkl",
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
    }
    return modal.Secret.from_dict(payload)


api_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.5.1+cpu", extra_index_url="https://download.pytorch.org/whl/cpu")
    .pip_install(
        "fastapi==0.115.6",
        "uvicorn==0.34.0",
        "pydantic==2.10.4",
        "requests==2.32.3",
        "networkx==3.4.2",
        "numpy==1.26.4",
        "pyvi==0.1.1",
        "sentence-transformers==3.3.1",
        "openpyxl==3.1.5",
    )
    # Bake the Vietnamese bi-encoder into the image so cold start takes ~3s with zero HF download.
    .run_commands(
        "python -c \"from sentence_transformers import SentenceTransformer; "
        "SentenceTransformer('bkai-foundation-models/vietnamese-bi-encoder', device='cpu')\""
    )
    .add_local_dir(str(ROOT / "vn_legal_graph"), remote_path="/app/vn_legal_graph")
    .add_local_dir(str(ROOT / "app"), remote_path="/app/app")
    .add_local_file(str(ROOT / "outputs" / "hierargraph.pkl"), remote_path="/app/outputs/hierargraph.pkl")
    .add_local_file(str(ROOT / "data" / "raw" / "questions.xlsx"), remote_path="/app/data/raw/questions.xlsx")
)

cache_vol = modal.Volume.from_name("legal-ai-api-cache", create_if_missing=True)
app = modal.App("legal-ai-api", image=api_image)


@app.function(
    cpu=4,
    memory=4096,
    scaledown_window=120,
    timeout=600,
    secrets=[_load_proxy_secret()],
    volumes={"/app/.cache": cache_vol},
)
@modal.concurrent(max_inputs=16)
@modal.asgi_app()
def api():
    import sys

    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    from app.api import app as fastapi_app, state

    state.preload()
    cache_vol.commit()
    return fastapi_app
