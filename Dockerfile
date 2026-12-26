FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1
ENV PYTHONUNBUFFERED=1
ENV PYTHONPATH=/app
# Ultralytics writes its settings.yaml under YOLO_CONFIG_DIR; containers may
# have a read-only/nonexistent HOME, so point it at writable /tmp.
ENV YOLO_CONFIG_DIR=/tmp/Ultralytics
# Load .pt checkpoints with torch.load(weights_only=True) (safe allow-list).
ENV ULTRALYTICS_SAFE_LOAD=1

WORKDIR /app

RUN apt-get update && apt-get install -y \
    gcc g++ libgl1 libglib2.0-0 libsm6 libxext6 libxrender-dev libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# CPU-only PyTorch from the official CPU wheel index, installed FIRST and
# pinned to the exact versions the project uses. On Linux the default PyPI
# torch wheels pull the multi-GB CUDA/nvidia stack; the CPU index avoids that.
RUN pip install --no-cache-dir \
    torch==2.16.0 torchvision==0.29.1 \
    --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
# requirements.txt pins the same torch/torchvision versions; pip sees them
# already satisfied by the CPU wheels above and does not reinstall them.
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Hugging Face Spaces requires the container to listen on port 7860.
# $PORT still overrides for other hosts (e.g. Cloud Run injects it).
EXPOSE 7860

# Probe the lightweight /health endpoint with the standard library (curl is not
# installed). start-period allows for the MongoDB retry and model warm-up on a
# cold start; compose may override this with its own healthcheck.
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
  CMD ["python", "-c", "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '7860') + '/health', timeout=3)"]

CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
