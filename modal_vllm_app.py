"""Qwen3.6-35B-A3B on a Modal GPU through vLLM in batch-invariant mode, for
runs whose numbers are reported (same prompt -> same answer, whatever else
is in the batch). modal_app.py (Ollama, Q4_K_M GGUF) stays for the UI and
quick trials.

Why a second server: on the Ollama app, identical prompts got different
greedy answers between runs (2026-12-19/20: 84% identical with PARALLEL=8,
94% with PARALLEL=1). vLLM documents batch invariance (VLLM_BATCH_INVARIANT=1)
and lists Qwen3.6-35B-A3B-FP8 among its tested models ("CUDA only"), on
NVIDIA GPUs of compute capability >= 8.0
(https://docs.vllm.ai/en/latest/features/batch_invariance/, read 2026-12-21).
Prefix caching is switched off as well: a reused prefix is computed on a
different path than a fresh one.

NOT RUN YET. Before any reported run, check it with the probe (about 10
minutes of GPU):

    python scripts/run_on_modal.py --app-file modal_vllm_app.py \
        --probe-cache .cache/llm_canary15_det_r1 --tag probe_vllm --skip-pull

and accept the server only if scripts/determinism_probe.py reports ~100%
identical. The weights are FP8, not the Q4_K_M of modal_app.py, so its
answers are a different model build: rerun the baselines on it too.

Same proxy auth as modal_app.py (.modal_proxy.env); the URL is
https://<workspace>--legal-qwen-vllm-serve.modal.run/v1 (run_on_modal.py
derives it from LLM_BASE_URL, or set LLM_BASE_URL_VLLM).
"""
import subprocess

import modal

APP_NAME = "legal-qwen-vllm"
PROVIDER = "vllm"  # scripts/run_on_modal.py: OpenAI-compatible client, Qwen template thinking switch
MODEL = "Qwen/Qwen3.6-35B-A3B-FP8"
MODEL_REVISION = "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2"  # Hugging Face commit, 2026-11-07
VLLM_VERSION = "0.35.0"  # PyPI, 2026-12-08
PORT = 8000
# H100: FP8 runs natively. A100-80GB (sm80) meets the documented floor for
# batch invariance but runs FP8 weights through a weight-only kernel; probe it
# before using it (cheaper per second, see GPU_USD_PER_SECOND).
GPU = "H100"
PARALLEL = 8  # max concurrent sequences; batch invariance makes this safe
MAX_MODEL_LEN = 24576  # = OLLAMA_CONTEXT_LENGTH of modal_app.py
SCALEDOWN_SECONDS = 120
MAX_CONTAINERS = 1  # cost cap: one GPU at a time

image = (
    modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
    .entrypoint([])
    .uv_pip_install(f"vllm=={VLLM_VERSION}", "huggingface_hub[hf_transfer]")
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "VLLM_BATCH_INVARIANT": "1",
    })
)
hf_cache = modal.Volume.from_name("legal-qwen-hf-cache", create_if_missing=True)
vllm_cache = modal.Volume.from_name("legal-qwen-vllm-cache", create_if_missing=True)
app = modal.App(APP_NAME, image=image)
VOLUMES = {"/root/.cache/huggingface": hf_cache, "/root/.cache/vllm": vllm_cache}


@app.function(volumes=VOLUMES, timeout=3600)
def pull():
    """Download the pinned weights into the Volume (CPU only)."""
    from huggingface_hub import snapshot_download

    snapshot_download(MODEL, revision=MODEL_REVISION)
    hf_cache.commit()


def serve_command() -> list:
    return [
        "vllm", "serve", MODEL,
        "--revision", MODEL_REVISION,
        "--served-model-name", MODEL,
        "--host", "0.0.0.0", "--port", str(PORT),
        "--max-model-len", str(MAX_MODEL_LEN),
        "--max-num-seqs", str(PARALLEL),
        "--no-enable-prefix-caching",
        "--generation-config", "vllm",  # no sampling defaults from the model card
        "--seed", "42",
    ]


@app.function(gpu=GPU, volumes=VOLUMES, timeout=24 * 3600,
              scaledown_window=SCALEDOWN_SECONDS, max_containers=MAX_CONTAINERS)
@modal.concurrent(max_inputs=PARALLEL)
@modal.web_server(port=PORT, startup_timeout=1200, requires_proxy_auth=True)
def serve():
    subprocess.Popen(serve_command())
