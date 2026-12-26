---
title: AgriScan 3D API
emoji: 🌾
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# AgriScan 3D — FastAPI Backend

AI crop-disease detection API. YOLOv8n classifier (38 PlantVillage classes),
JWT auth, MongoDB persistence, per-IP rate limiting, hardened upload validation.

## Inference pipeline (`app/services/disease_predictor.py`)

- **TTA:** each image is scored as original + h-flip + v-flip (3 passes);
  softmax vectors are averaged.
- **Multi-crop:** images ≥320 px on the short edge are additionally split
  into 4 overlapping ~60% tiles, each scored with an h-flip pair (8 passes).
  Full-frame and tile evidence are blended 50/50. Small close-ups skip
  tiling (3 passes total).
- **Crop aggregation:** probabilities are summed per crop so split votes
  across same-crop diseases still count toward the right crop
  (`crop_confidence` in the response).
- **Confidence banding:** `confidence_level` is `high` (≥80%),
  `medium` (detected), or `low` (below threshold); `user_tip` suggests a
  closer photo on low confidence. Both are additive fields — the existing
  response contract is unchanged.
- Latency depends on hardware and image size. Measured on the development
  CPU with the 512 px sample photos (4 crop tiles): about 0.3 s warm after the
  first call, and about 1.1 s for the first call. `inference_time_ms` is
  returned per request; no fixed latency value is claimed in the UI.

**Live:** `https://rabiabbasi66--agriscan-api-fastapi-app.us-east.modal.run`
(hosted on Modal.com serverless — scales to zero when idle). The live
endpoint currently runs an older build; redeploy it to pick up the current code.

## Environment variables

| Variable | Required | Notes |
|---|---|---|
| `MONGODB_URI` | yes | MongoDB Atlas connection string |
| `JWT_SECRET_KEY` | yes | ≥32 chars, no default — app refuses to start without it |
| `ALLOWED_ORIGINS` | prod | Comma-separated origins, e.g. `https://app.vercel.app` |
| `ENV` | prod | `production` disables `/docs`, `/redoc`, `/openapi.json` |
| `ENABLE_DOMAIN_ROUTERS` | no | `false` (default) — fields/uploads/results/notifications off |
| `TRUSTED_PROXY_HOPS` | no | `0` (default). Ignores `X-Forwarded-For` and uses the direct peer address. Raise only after confirming the proxy appends the real client IP to `X-Forwarded-For`; otherwise a client can spoof the header. |
| `MODEL_SHA256` | no | SHA-256 hex digest of `models/best.pt`. Defaults to the digest of the bundled weights; a mismatch stops the model from loading. Set to an empty string to disable, or update after an approved retrain. |
| `PLANT_GATE_SHA256` | no | SHA-256 hex digest of `yolov8n-cls.pt` (plant-domain gate). Defaults to the bundled file's digest. |
| `DOMAIN_REFERENCE_SHA256` | no | SHA-256 hex digest of `models/domain_guard.npz`. Defaults to the bundled file's digest. |

See `.env.example` for the full list.

## Local run

```bash
pip install -r requirements.txt
uvicorn app.main:app --host 0.0.0.0 --port 7860
```

## Modal.com deploy

```bash
pip install modal && modal token new
modal secret create agriscan-secrets \
  MONGODB_URI="..." JWT_SECRET_KEY="..." \
  ALLOWED_ORIGINS="https://your-app.vercel.app" ENV="production" \
  TRUSTED_PROXY_HOPS="0"
modal deploy modal_app.py
```

## Docker

```bash
docker build -t agriscan-api .
docker run -p 7860:7860 --env-file .env agriscan-api
```

The image exposes port 7860 and defines a `HEALTHCHECK` that probes `/health` (honouring `$PORT` if set). `.dockerignore` excludes `.env*`, `docker-test.env`, the local dataset, logs, training/evaluation scripts, uploads, test images and development files. Only the runtime model assets are copied into the image.

## Tests

```bash
pytest tests/ -q
```
