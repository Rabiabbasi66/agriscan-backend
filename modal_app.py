"""Modal.com deployment for the AgriScan 3D FastAPI backend.

Deploy:  modal deploy modal_app.py
Secrets: modal secret create agriscan-secrets \
             MONGODB_URI=... JWT_SECRET_KEY=... \
             ALLOWED_ORIGINS=... ENV=production \
             TRUSTED_PROXY_HOPS=0   # Keep 0 unless Modal edge XFF behavior is confirmed

Disease Advisor (RAG chat) needs these in the same secret:
             LLM_PROVIDER=gemini LLM_API_KEY=... LLM_MODEL=... \
             LLM_FALLBACK_MODEL=... CHAT_RATE_LIMIT=10 \
             CHAT_MAX_MESSAGE_CHARS=1000
"""
import os

import modal

app = modal.App("agriscan-api")

# Cold-start control: min_containers=0 (default) scales to zero when idle —
# cheapest, but the first request after idle pays a ~15 s cold start (image
# pull + model load). Set MODAL_MIN_CONTAINERS=1 at deploy time to keep one
# warm container: faster first response, but Modal bills for the whole time
# it stays warm (~GB-seconds of CPU/memory continuously). Example:
#   MODAL_MIN_CONTAINERS=1 modal deploy modal_app.py
_MIN_CONTAINERS = int(os.environ.get("MODAL_MIN_CONTAINERS", "0") or "0")

# Same recipe as the Dockerfile: CPU-only torch first (requirements.txt pins
# satisfy the +cpu local versions), then the rest of requirements.txt.
image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("libgl1", "libglib2.0-0", "libgomp1", "gcc", "g++")
    .pip_install(
        "torch==2.16.0+cpu",
        "torchvision==0.29.1+cpu",
        index_url="https://download.pytorch.org/whl/cpu",
    )
    .add_local_file("requirements.txt", "/root/requirements.txt", copy=True)
    .run_commands("pip install --no-cache-dir -r /root/requirements.txt")
    # App package + model weights. Paths mirror the repo layout so
    # BACKEND_DIR-relative resolution (models/best.pt, yolov8n-cls.pt,
    # models/domain_guard.npz) keeps working unchanged.
    .add_local_dir("app", "/root/app")
    # rag/ is imported at runtime by the Disease Advisor (embeddings + the
    # Urdu glossary JSON); without it app.main fails to import.
    .add_local_dir("rag", "/root/rag")
    .add_local_dir("models", "/root/models")
    .add_local_file("yolov8n-cls.pt", "/root/yolov8n-cls.pt")
)


@app.function(
    image=image,
    secrets=[modal.Secret.from_name("agriscan-secrets")],
    cpu=1,
    memory=2048,
    min_containers=_MIN_CONTAINERS,  # 0 = scale to zero (cold start ~15 s)
    scaledown_window=300,
    timeout=300,
)
@modal.asgi_app()
def fastapi_app():
    # Ultralytics writes settings.yaml under YOLO_CONFIG_DIR; Modal containers
    # may have a read-only HOME, so point it at writable /tmp before app import.
    import os
    os.environ.setdefault("YOLO_CONFIG_DIR", "/tmp/Ultralytics")
    # Safe checkpoint loading: torch.load(weights_only=True) allow-list.
    os.environ.setdefault("ULTRALYTICS_SAFE_LOAD", "1")
    from app.main import app as fastapi

    return fastapi
