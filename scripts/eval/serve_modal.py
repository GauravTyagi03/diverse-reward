"""
Modal deployment: serves any HuggingFace model (or local checkpoint) via vLLM
with an OpenAI-compatible API.

One-time setup:
    pip install modal
    modal setup          # opens browser to authenticate

Ephemeral deploy (live while this terminal is open, Ctrl-C to stop):
    modal serve scripts/eval/serve_modal.py

Persistent deploy (survives terminal close; stops only when idle):
    modal deploy scripts/eval/serve_modal.py
    # To tear down: modal app stop vllm-qwen3-4b-base

First run downloads ~8 GB of weights into a Modal Volume (persists across runs).
Subsequent cold-starts skip the download and load in ~60 s.

To serve a checkpoint trained with train_modal.py, change MODEL_NAME to the
Volume path of the merged weights, e.g.:
    MODEL_NAME = "/checkpoints/diver-instruct/merged"

Then run eval:
    python scripts/eval/eval_openai.py \\
        base_url="https://<username>--<app-name>-serve.modal.run/v1" \\
        model_name="/checkpoints/diver-instruct/merged" \\
        test_parquet="dataset/game48/1k_dataset/test.parquet" \\
        use_chat=True k=8
"""

import modal

# --------------------------------------------------------------------------
# Config — edit these to change model or hardware
# --------------------------------------------------------------------------
# HuggingFace model ID  →  MODEL_NAME = "Qwen/Qwen3-4B"
# Trained checkpoint    →  MODEL_NAME = "/checkpoints/<run-name>/merged"
MODEL_NAME    = "Qwen/Qwen3-4B"
GPU_TYPE      = "A10G"     # 24 GB VRAM; sufficient for any 4B model in bf16
MAX_MODEL_LEN = 4096       # context length; keep >= max_tokens used in eval
# --------------------------------------------------------------------------

APP_NAME = "vllm-" + MODEL_NAME.split("/")[-1].lower().replace(".", "-")

app = modal.App(APP_NAME)

# Both volumes are attached so we can load either HuggingFace weights or
# checkpoint weights saved by train_modal.py from the same container.
model_volume      = modal.Volume.from_name("vllm-model-cache",  create_if_missing=True)
checkpoint_volume = modal.Volume.from_name("grpo-checkpoints",  create_if_missing=True)

vllm_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "vllm>=0.7.3",
        "huggingface_hub[hf_transfer]>=0.23",
    )
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)


@app.function(
    image=vllm_image,
    gpu=GPU_TYPE,
    timeout=3600,                  # max lifetime of one container
    container_idle_timeout=300,    # spin down after 5 min of no requests
    volumes={
        "/model-cache":  model_volume,
        "/checkpoints":  checkpoint_volume,
    },
)
@modal.web_server(port=8000, startup_timeout=300)
def serve():
    """Start vLLM's OpenAI-compatible server on port 8000."""
    import os
    import subprocess

    os.environ["HF_HOME"] = "/model-cache/hub"
    os.environ["TRANSFORMERS_CACHE"] = "/model-cache/hub"

    proc = subprocess.Popen([
        "python", "-m", "vllm.entrypoints.openai.api_server",
        "--model",                  MODEL_NAME,
        "--host",                   "0.0.0.0",
        "--port",                   "8000",
        "--dtype",                  "bfloat16",
        "--max-model-len",          str(MAX_MODEL_LEN),
        "--gpu-memory-utilization", "0.90",
        "--disable-log-requests",
    ])
    proc.wait()
