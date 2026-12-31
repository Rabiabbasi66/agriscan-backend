---
title: AgriScan 3D API
emoji: 🌾
colorFrom: green
colorTo: blue
sdk: docker
app_port: 7860
pinned: false
---

# AgriScan 3D — Backend

FastAPI backend for AgriScan 3D.
It runs a YOLOv8n-cls crop-disease classifier on uploaded leaf images, handles JWT accounts with refresh tokens, saves predictions for signed-in users in MongoDB, and serves prediction history.

**Live URL:** <https://rabiabbasi66--agriscan-api-fastapi-app.us-east.modal.run>

- Live health check: `GET /health` returns `200` with status `ok`.
- In production (`ENV` not `development`), `/docs`, `/redoc`, and `/openapi.json` are disabled and return `404`.

Related links:

- Backend repo: <https://github.com/Rabiabbasi66/agriscan-backend>
- Frontend repo: <https://github.com/Rabiabbasi66/Agriscan-3D-frontend>
- Live frontend: <https://agriscan-3d.vercel.app/>

## Features

### Disease prediction

- `POST /api/v1/predict` takes one image file (JPEG, PNG, or WebP), max 10 MB by default.
- Checks file type by content type and by magic bytes.
- Resizes the image to at most 512 px on the long edge before model input.
- Uses a plant-domain gate (`app/services/domain_guard.py`) to reject images that do not look like a supported leaf.
  Rejected images return `415` and are not saved.
- Runs a YOLOv8n-cls model with 38 PlantVillage classes.
  It averages original, horizontal flip, and vertical flip passes.
  Images at least 320 px on the short edge also use four overlapping tiles, and full-frame and tile scores are blended 50/50.
- Returns crop, disease, confidence, `is_healthy`, `detected`, class name and index, top-k classes, confidence level, crop confidence, disease reference text, category, and a short user tip.
- Anonymous requests run inference only and are not saved.
- Signed-in requests are saved to the `predictions` collection in MongoDB.
  If MongoDB is down, the result still returns with `saved_to_db: false` and `prediction_id: null`.
- If the model cannot load, `/predict` returns `503`.

### Disease Advisor chat (RAG)

- `POST /api/v1/chat` (JWT required) answers crop-disease and app questions from a curated knowledge base.
- Flow: embed the question (`gemini-embedding-001`), `$vectorSearch` top-k on the `kb_chunks` MongoDB collection, then a grounded Gemini answer under a strict system prompt.
- Optional `prediction_id` attaches one of the user's saved scans (owner-checked; another user's scan returns `404`). `language` is `"en"` or `"ur"` (default `"en"`); Urdu answers use a fixed glossary (`rag/urdu_glossary.json`) and RTL-friendly wording.
- Fixed texts (dose refusal, quota/busy errors, out-of-scope refusal) are localised per language; a dose guard (English + Urdu patterns) replaces any answer containing a real dose or mixing rate.
- Per-account rate limit (`CHAT_RATE_LIMIT` per `RATE_LIMIT_WINDOW_SECONDS`, in memory — exact only with one worker/container).
- Knowledge base lives in `rag/knowledge/` (38 classes, healthy care, app FAQ, app guide). Ingest with `python rag/ingest.py` (idempotent); validate with `python rag/validate_kb.py`; eval with `python rag/eval/run_eval.py`. Full steps in `RAG_SETUP.md`.

### Accounts and history

- Register, login, logout, token refresh, profile read and update, and password change.
- Passwords are hashed with bcrypt. Registration always creates a `farmer` account; the request cannot set a role.
- Prediction history for the current user: paginated list and single item, both owner-scoped.
- Farm CRUD endpoints, owner-scoped per user.

### Health and operations

- `GET /health` gives a fast status response.
- `GET /health/full` also pings MongoDB and reports `connected` or `unreachable`.
- Per-IP rate limits on login, register, refresh, logout, change password, and predict.
- Audit log lines for auth events go to stdout and drop password and token fields.
- Security response headers are added to every HTTP response, including error responses.

### Domain routers (disabled by default)

The code has extra routers for fields, uploads, results, and notifications.
They are **disabled by default** because the current frontend does not use them.
The app mounts them only when `ENABLE_DOMAIN_ROUTERS=true` in the environment.

When enabled, they add owner-scoped endpoints for fields, uploads, analysis results and PDF reports, plus a WebSocket for job notifications.
Uploads use a background pipeline with Celery, Redis, and S3-compatible storage.
This pipeline has not been tested with the current frontend.

## Tech stack

Versions below match `requirements.txt` and `requirements-dev.txt`.
Python 3.11 is used in the Dockerfile and CI. The local check used Python 3.11.9.

| Part | Technology |
| --- | --- |
| API | FastAPI 0.168.4, Starlette 1.11.2, Uvicorn 0.32.1 |
| Validation and settings | Pydantic 2.10.3, pydantic-settings 2.6.1, python-dotenv 1.2.4 |
| AI | Ultralytics 8.4.254, PyTorch 2.16.0 (CPU), torchvision 0.29.1 |
| Image and math | OpenCV headless 4.10.0.84, NumPy 1.26.4, Pillow 13.0.0 |
| Database | MongoDB Atlas or local MongoDB, Motor 3.7.1, PyMongo 4.20.3 |
| Auth | PyJWT 2.15.1, passlib 1.7.4, bcrypt 4.2.0 |
| Optional pipeline | Celery 5.4.0, Redis 5.2.0, boto3 1.35.80, reportlab 4.2.5 |
| Tests | pytest 9.2.0, pytest-asyncio 1.5.0, pip-audit 2.10.1 |
| Deploy | Modal (`modal_app.py`), Docker, Docker Compose |

## Folder structure

```text
agriscan-backend/
├── .env.example                 # environment template (placeholders only)
├── .github/workflows/ci.yml     # secret scan, pip-audit, pytest
├── Dockerfile                   # Python 3.11 slim, CPU PyTorch, port 7860
├── docker-compose.yml           # api, worker, beat, redis, minio, optional flower
├── modal_app.py                 # Modal deployment entry point
├── pytest.ini
├── requirements.txt
├── requirements-dev.txt
├── README.md
├── models/
│   ├── best.pt                  # YOLOv8n-cls weights, 38 classes
│   └── domain_guard.npz         # reference data for the plant gate
├── yolov8n-cls.pt               # ImageNet model used by the plant gate
├── tools/build_domain_reference.py
├── test_images/                 # sample images for local checks (dev static mount)
├── train_model.py               # training script
├── download_dataset.py          # PlantVillage dataset download
├── download_kaggle.py
├── organize_dataset_fixed.py
├── eval_confusion_matrix.py
├── check_results.py
├── rag/                          # Disease Advisor knowledge base and tooling
│   ├── knowledge/                # per-crop JSON + healthy_care, app_faq, app_guide
│   ├── urdu_glossary.json        # fixed Urdu terms for language="ur" answers
│   ├── chunker.py                # knowledge entries -> chunks
│   ├── embeddings.py             # Gemini embedding client (ingest + query)
│   ├── create_index.py           # Atlas vector index setup
│   ├── ingest.py                 # idempotent embed + upsert into kb_chunks
│   ├── validate_kb.py            # knowledge base validator
│   ├── eval/                     # run_eval.py + questions.json (40 questions)
│   └── TODO.md                   # app facts verified during the app-guide work
├── tests/
│   ├── conftest.py
│   └── test_*.py                 # 12 test files
└── app/
    ├── main.py                  # FastAPI app, middleware, router mounting
    ├── config.py                # settings from environment
    ├── database.py              # MongoDB connection and indexes
    ├── dependencies.py          # JWT user dependencies
    ├── routers/                 # auth, chat, farms, health, predict, predictions, fields, uploads, results, notifications
    ├── services/                # disease predictor, plant gate, disease info, chat_service, llm, farm/field/upload/notification/report services
    ├── schemas/                 # request and response models
    ├── models/                  # MongoDB document helpers
    ├── utils/                   # security, rate limit, audit, headers, storage, validation, logger
    ├── workers/tasks.py         # Celery tasks for optional upload pipeline
    └── ai/                      # detector, NDVI, point cloud code for optional pipeline
```

Local-only files and folders are not part of the repo: `venv/`, `.env`, `docker-test.env`, `logs/`, `uploads/`, `runs/`, `plantvillage_dataset/`, and `agriscan_model/`.

## API endpoints

Base path for API routes: `/api/v1`.
Health routes are mounted at the root.
"Login needed" means the request must send `Authorization: Bearer <access_token>`.

### Mounted by default

| Method | Path | Login needed | Notes |
| --- | --- | --- | --- |
| GET | `/` | No | Service name, status, version |
| GET | `/health` | No | Fast health response |
| GET | `/health/full` | No | Also pings MongoDB |
| POST | `/api/v1/auth/register` | No | Create a `farmer` account |
| POST | `/api/v1/auth/login` | No | Returns access and refresh tokens |
| POST | `/api/v1/auth/refresh-token` | No | Refresh token in JSON body |
| POST | `/api/v1/auth/logout` | No | Refresh token in JSON body; revokes its token chain |
| GET | `/api/v1/auth/me` | Yes | Current user profile |
| PATCH | `/api/v1/auth/me` | Yes | Update full name, phone, or FCM token |
| POST | `/api/v1/auth/change-password` | Yes | Old and new password in body; revokes old tokens |
| POST | `/api/v1/predict` | Optional | Anonymous scan is allowed. A valid token saves the result. A bad or expired token returns `401`. |
| GET | `/api/v1/predictions` | Yes | Paginated history. Query: `page` (default 1), `page_size` (default 20, max 100) |
| GET | `/api/v1/predictions/{prediction_id}` | Yes | Owner only; other users get `404` |
| POST | `/api/v1/chat` | Yes | Disease Advisor. Body: `message`, optional `prediction_id`, `history`, `language` (`en`/`ur`). Returns `answer`, `sources`, `used_prediction`. |
| POST | `/api/v1/farms` | Yes | Create a farm |
| GET | `/api/v1/farms` | Yes | List own farms, paginated |
| GET | `/api/v1/farms/{farm_id}` | Yes | Owner only |
| PATCH | `/api/v1/farms/{farm_id}` | Yes | Owner only |
| DELETE | `/api/v1/farms/{farm_id}` | Yes | Owner only |

### Mounted only when `ENABLE_DOMAIN_ROUTERS=true`

| Method | Path | Login needed | Notes |
| --- | --- | --- | --- |
| POST | `/api/v1/fields` | Yes | Create a field under an owned farm |
| GET | `/api/v1/fields/farm/{farm_id}` | Yes | List fields for an owned farm |
| GET | `/api/v1/fields/{field_id}` | Yes | Owner only |
| PATCH | `/api/v1/fields/{field_id}` | Yes | Owner only |
| DELETE | `/api/v1/fields/{field_id}` | Yes | Owner only |
| POST | `/api/v1/uploads` | Yes | Upload images or video for an owned field; queues processing |
| GET | `/api/v1/uploads/{upload_id}` | Yes | Owner only |
| GET | `/api/v1/uploads/{upload_id}/job-status` | Yes | Owner only |
| GET | `/api/v1/results/upload/{upload_id}` | Yes | Analysis result for an owned upload |
| GET | `/api/v1/results/field/{field_id}` | Yes | Health history for an owned field |
| GET | `/api/v1/results/report/{upload_id}/pdf` | Yes | PDF report for an owned upload |
| WebSocket | `/api/v1/notifications/ws/{user_id}` | Yes | Token in `Authorization: Bearer` header or `token` query parameter; subject must match `user_id` |

Invalid MongoDB ObjectIds return `422`. Missing records and records owned by another user return `404`.

## Login and tokens

1. Register with `POST /api/v1/auth/register`.
   Body fields: `email`, `password`, `full_name`, optional `phone`.
   Password rules: 8 to 72 bytes, with an uppercase letter, a lowercase letter, a digit, and a special character.
2. Login with `POST /api/v1/auth/login`.
   The response has `access_token`, `refresh_token`, `token_type: "bearer"`, and `expires_in`.
3. Send the access token as `Authorization: Bearer <access_token>` on protected routes.
4. Access tokens are signed JWTs (HS256), 30 minutes by default.
   Refresh tokens last 7 days by default.
5. Refresh with `POST /api/v1/auth/refresh-token` and body `{"refresh_token": "<token>"}`.
   The server issues a new access token and a new refresh token, and revokes the old refresh token.
6. Reusing an old or revoked refresh token revokes the whole login chain and returns `401`.
   The client must log in again.
7. Logout with `POST /api/v1/auth/logout` and the refresh token in the body.
   It revokes the refresh token chain. Access tokens are stateless and expire on their own.
8. Password change bumps the user's `token_version` and revokes all refresh tokens for the account.
   Old access tokens are rejected at the token version check.

Refresh tokens are stored in MongoDB as SHA-256 hashes, not plain text.
The server checks the token hash, expiry, user active state, and token version.
The frontend keeps tokens in `sessionStorage` for the tab session only.

## Security measures

These measures reduce common risks. They are not a claim that the system is fully secure.

- **Password storage:** bcrypt hashing. Unknown-email logins run a dummy hash check to reduce timing differences. Login errors stay generic.
- **JWT settings:** HS256 only. The app refuses to start if `JWT_SECRET_KEY` is missing or shorter than 32 characters.
- **Refresh token rotation:** hashed storage, one-time use, and full-chain revocation on replay, logout, or password change.
- **Owner checks:** predictions, farms, fields, uploads, results, and notifications scope queries to the verified JWT user. Another user's record returns `404`.
- **Input checks:** invalid ObjectIds return `422`; `422` responses include `type`, `loc`, and `msg` but do not echo submitted values; unexpected errors return a generic `500` message.
- **Upload size cap:** request body size is limited before multipart parsing (`MAX_UPLOAD_SIZE + 64 KB` for `/predict`, `MAX_JSON_BODY_SIZE` for other API writes). Oversized bodies get `413`.
- **Upload type checks:** `/predict` accepts only JPEG, PNG, and WebP, checked by content type and magic bytes. The plant gate rejects supported-format images that are not supported leaves.
- **Model checks:** `MODEL_SHA256`, `PLANT_GATE_SHA256`, and `DOMAIN_REFERENCE_SHA256` verify bundled model files before load. Docker and Modal set `ULTRALYTICS_SAFE_LOAD=1`.
- **Rate limits:** sliding window per client IP, in memory. `TRUSTED_PROXY_HOPS=0` by default, so `X-Forwarded-For` is ignored. Set it only after confirming the real proxy appends the client IP.
- **CORS:** explicit origins only. With `allow_credentials=True`, production with an empty `ALLOWED_ORIGINS` allows no cross-origin browser calls. `CORS_ORIGIN_REGEX` is optional and empty by default.
- **Response headers:** `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `X-Frame-Options: DENY`, `Referrer-Policy: strict-origin-when-cross-origin`, `Permissions-Policy`, and `Strict-Transport-Security` on every HTTP response. Development docs routes get a docs-specific CSP.
- **No public docs in production:** `/docs`, `/redoc`, and `/openapi.json` are disabled unless `ENV=development`.
- **No caching for API data:** `/api/*` responses get `Cache-Control: no-store`.
- **Audit logs:** auth events go to stdout without password, token, JWT, or authorization fields.
- **CI checks:** secret scan of tracked files, `pip-audit`, and pytest.
  CI ignores `GHSA-rr9w-vmjp-9cg9` because it is open for Pillow 13.0.0 in `ImageMath`, which this app does not use. Remove the ignore after installing a fixed Pillow release.
- **Docker Compose:** required secrets use `:?` so startup fails if missing; Redis requires a password and has no published port; MinIO and Flower bind to `127.0.0.1`.

## Environment variables

Copy `.env.example` to `.env` and replace placeholders. Never commit `.env`.
Values below are placeholders or defaults, not real secrets.

### Core

| Variable | Required | Purpose |
| --- | --- | --- |
| `MONGODB_URI` | Yes | MongoDB connection string. `MONGODB_URL` is also accepted as an old alias. |
| `MONGODB_DB_NAME` | No | Database name. Default `agriscan`. |
| `JWT_SECRET_KEY` | Yes | Random secret, at least 32 characters. The app will not start without it. |
| `JWT_ALGORITHM` | No | Must be `HS256`. Default `HS256`. |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | No | Access token lifetime. Default `30`. `JWT_EXPIRE_MINUTES` is accepted as an old alias. |
| `JWT_REFRESH_TOKEN_EXPIRE_DAYS` | No | Refresh token lifetime. Default `7`. |
| `ENV` | No | `development` shows docs. Any other value is treated as production for security checks. Default `development`. |
| `ALLOWED_ORIGINS` | For browser clients | Comma-separated allowed origins, for example `http://localhost:3000` for local dev. In production, empty means no cross-origin browser calls. |
| `CORS_ORIGIN_REGEX` | No | Optional regex for extra allowed origins. Default empty (no regex matching). Keep it narrow if set. |
| `TRUSTED_PROXY_HOPS` | No | Number of trusted proxy hops. Default `0` ignores `X-Forwarded-For`. |
| `ENABLE_DOMAIN_ROUTERS` | No | `true` mounts fields, uploads, results, and notifications. Default `false`. |
| `MAX_UPLOAD_SIZE` | No | Max image bytes for `/predict`. Default `10485760` (10 MB). |
| `MAX_JSON_BODY_SIZE` | No | Max body bytes for other API writes. Default `1048576` (1 MB). |
| `RATE_LIMIT_WINDOW_SECONDS` | No | Rate limit window. Default `60`. |
| `LOGIN_RATE_LIMIT`, `REGISTER_RATE_LIMIT`, `CHANGE_PASSWORD_RATE_LIMIT` | No | Attempts per window. Default `5` each. |
| `REFRESH_RATE_LIMIT` | No | Default `30` per window. |
| `LOGOUT_RATE_LIMIT` | No | Default `20` per window. |
| `PREDICT_RATE_LIMIT` | No | Default `10` per window. |
| `APP_NAME`, `APP_VERSION`, `DEBUG` | No | App metadata. Defaults `AgriScan 3D API`, `1.0.0`, `false`. |
| `CLASSIFIER_API_URL`, `CLASSIFIER_API_KEY` | No | Reserved settings for a remote classifier. The current predictor uses local model files. |

### Disease Advisor (LLM and RAG)

| Variable | Required | Purpose |
| --- | --- | --- |
| `LLM_PROVIDER` | For chat | `gemini` enables the Disease Advisor. Default `gemini`. |
| `LLM_API_KEY` | For chat | Gemini API key. Also used for query embeddings. Never commit or log it. |
| `LLM_MODEL` | For chat | Primary Gemini model for answers. |
| `LLM_FALLBACK_MODEL` | No | Comma-separated fallback models tried on quota (429) or availability (503) errors. |
| `EMBEDDING_MODEL` | No | Embedding model for ingest and chat. Default `gemini-embedding-001`. Changing it requires a re-ingest. |
| `EMBEDDING_DIM` | No | Embedding dimensions. Default `768`. |
| `RAG_VECTOR_INDEX` | No | Atlas vector index name on `kb_chunks`. Default `vector_index`. |
| `RAG_TOP_K` | No | Retrieved chunks per question. Default `4`. |
| `CHAT_MAX_MESSAGE_CHARS` | No | Max question length. Default `1000`. |
| `CHAT_RATE_LIMIT` | No | Messages per window per account. Default `10`. In memory: exact only with one worker/container. |

### Model

| Variable | Required | Purpose |
| --- | --- | --- |
| `YOLO_MODEL_PATH` | No | Classifier weights path. Default `models/best.pt`. |
| `YOLO_CONFIDENCE_THRESHOLD` | No | Minimum top-1 confidence to report a class. Default `0.40`. Below it the API returns `detected: false`. |
| `YOLO_IOU_THRESHOLD` | No | Default `0.45`. |
| `PLANT_GATE_MODEL_PATH` | No | Plant gate model path. Default `yolov8n-cls.pt`. |
| `DOMAIN_REFERENCE_PATH` | No | Plant gate reference data. Default `models/domain_guard.npz`. |
| `PLANT_SCORE_THRESHOLD` | No | Plant-likeness threshold. Default `0.03`. |
| `BLUR_VARIANCE_THRESHOLD` | No | Blur rejection threshold. Default `12.0`. |
| `MODEL_SHA256` | No | SHA-256 digest check for `models/best.pt`. Default checks the bundled file. Set an empty string to disable. |
| `PLANT_GATE_SHA256` | No | SHA-256 digest check for `yolov8n-cls.pt`. Default checks the bundled file. Set an empty string to disable. |
| `DOMAIN_REFERENCE_SHA256` | No | SHA-256 digest check for `models/domain_guard.npz`. Default checks the bundled file. Set an empty string to disable. |

Update the digest variables after an approved model replacement, or the model will refuse to load.

### Optional storage, messaging, and email

| Variable | Purpose |
| --- | --- |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, `S3_BUCKET_NAME`, `S3_ENDPOINT_URL` | S3 or MinIO settings for the optional upload pipeline. |
| `REDIS_URL`, `CELERY_BROKER_URL`, `CELERY_RESULT_BACKEND` | Redis and Celery settings for background tasks. |
| `FCM_SERVER_KEY` | Optional push notification key. |
| `SMTP_HOST`, `SMTP_PORT`, `SMTP_USER`, `SMTP_PASSWORD` | Optional email settings. |
| `REDIS_PASSWORD`, `MINIO_ROOT_USER`, `MINIO_ROOT_PASSWORD` | Required by `docker-compose.yml` for the local stack. Compose fails if these are missing. |
| `ULTRALYTICS_SAFE_LOAD` | Set to `1` to load `.pt` checkpoints with `torch.load(weights_only=True)`. Docker and Modal set this. |
| `PORT` | Container listen port in Docker. The Dockerfile defaults to `7860`; Compose sets `8000`. |

## Setup and run on Windows

### Prerequisites

- Python 3.11
- Git
- A MongoDB database (Atlas or local)

### Steps

Run these commands in PowerShell from the repo folder:

```powershell
git clone https://github.com/Rabiabbasi66/agriscan-backend.git
cd agriscan-backend
py -3.11 -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
pip install -r requirements-dev.txt
Copy-Item .env.example .env
notepad .env
```

Fill at least these values in `.env`:

```dotenv
MONGODB_URI=mongodb://localhost:27017
MONGODB_DB_NAME=agriscan
JWT_SECRET_KEY=<at-least-32-random-characters>
ALLOWED_ORIGINS=http://localhost:3000
```

Start the API from the backend folder:

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

- API base: <http://127.0.0.1:8000>
- Health: <http://127.0.0.1:8000/health>
- Docs in development: <http://127.0.0.1:8000/docs>

Notes:

- The model path is resolved relative to the backend folder, so start the app from this folder.
- Startup loads the model once. If the model fails to load, startup continues and `/predict` returns `503`.
- If MongoDB is unreachable, startup retries once. Anonymous prediction still works; accounts and history return `503` without the database.
- Run one Uvicorn worker. The rate limiter keeps state in process memory.
- Set `ENV=production` on any public deployment to disable docs.

## Tests and build

Run the backend tests from the backend folder:

```powershell
.\venv\Scripts\python.exe -m pytest tests/ -q
```

- Test command: `pytest tests/ -q` (also configured in `pytest.ini`).
- The suite has 12 test files and passed 187 tests on `main` (includes the Disease Advisor chat tests with a mocked LLM).
- Tests use a mocked MongoDB and do not need a live database or server.
- There is no compile or bundle step for the Python backend.
- Optional container build:

  ```powershell
  docker build -t agriscan-api .
  ```

  The Docker build was not run in the local verification environment because Docker is not installed there.

CI workflow (`.github/workflows/ci.yml`) runs on push to `main` and on pull requests:

1. secret scan of tracked files
2. dependency install
3. `pip-audit` with the Pillow advisory ignore noted above
4. `python -m pytest tests/ -q`

There is no auto deploy job in the CI workflow.

## Deploy on Modal

Live deployment: <https://modal.com/apps/rabiabbasi66/main/deployed/agriscan-api>

`modal_app.py` defines the Modal app `agriscan-api`.

- Image: Debian slim, Python 3.11, CPU-only PyTorch, then `requirements.txt`.
- Files added: `app/`, `models/`, and `yolov8n-cls.pt`.
- Function: 1 CPU, 2048 MB memory, timeout 300 s, `min_containers=0` (scales to zero), `scaledown_window=300`.
- Secret: reads the Modal secret named `agriscan-secrets`.
- Sets `YOLO_CONFIG_DIR=/tmp/Ultralytics` and `ULTRALYTICS_SAFE_LOAD=1`.

### Deploy steps

Run these commands from the backend folder. Replace every placeholder with your own value. Never commit real values.

```bash
pip install modal
modal token new
modal secret create agriscan-secrets \
  MONGODB_URI="<mongodb-connection-string>" \
  JWT_SECRET_KEY="<at-least-32-random-characters>" \
  ALLOWED_ORIGINS="https://<frontend-domain>" \
  ENV="production" \
  TRUSTED_PROXY_HOPS="0"
modal deploy modal_app.py
```

Recommended secret values and why:

- `ENV="production"` disables `/docs`, `/redoc`, and `/openapi.json`.
- `ALLOWED_ORIGINS` must list the frontend origin, for example `https://agriscan-3d.vercel.app`.
- `TRUSTED_PROXY_HOPS="0"` is the safe default unless you confirm how the proxy sets `X-Forwarded-For`.

After the deploy finishes, check the live service:

```bash
curl -i https://rabiabbasi66--agriscan-api-fastapi-app.us-east.modal.run/health
```

Expected: HTTP `200` and a JSON body with `"status":"ok"`.

If a deploy has a problem, see `ROLLBACK.md` in the backend folder for the rollback note.

## Docker and Docker Compose

Single container:

```bash
docker build -t agriscan-api .
docker run -p 7860:7860 --env-file .env agriscan-api
```

- The Dockerfile uses `python:3.11-slim`, installs CPU-only PyTorch from the official CPU wheel index, and sets `ULTRALYTICS_SAFE_LOAD=1`.
- It exposes port `7860`, honours `$PORT` if set, and has a `HEALTHCHECK` that calls `/health`.
- `.dockerignore` keeps `.env*`, local datasets, logs, and dev files out of the image.

Full local stack with `docker-compose.yml`:

```bash
docker compose up
docker compose --profile monitoring up   # also starts Flower on 127.0.0.1:5555
```

- Services: `api`, `worker`, `beat`, `redis`, `minio`, and optional `flower`.
- `docker-compose.yml` requires `REDIS_PASSWORD`, `MINIO_ROOT_USER`, and `MINIO_ROOT_PASSWORD` in `.env`.
- Redis is password-protected and has no published port. MinIO uses `127.0.0.1:9000` and `127.0.0.1:9001`.
- **Docker Compose has not been tested.** Docker was not installed in the local verification environment, so the Compose file was only parsed, not run.

## Known limitations

- **Fields, uploads, results, and notifications are disabled by default.** They mount only with `ENABLE_DOMAIN_ROUTERS=true`. The current frontend does not use them.
- **Docker Compose is untested.** The Compose stack and the optional Celery/Redis/MinIO upload pipeline have not been run end to end in this environment.
- **Rate limiter is single-process.** Limits live in memory. With multiple workers or containers, each process keeps its own counters, so run one worker unless you move limits to shared storage.
- **No Redis rate limiter.** Redis is used only for the optional Celery pipeline. Rate limits do not use Redis.
- **Classifier only.** The model returns a crop-disease class and confidence, not bounding boxes or lesion locations.
- **PlantVillage scope.** The model covers 38 classes from PlantVillage. Field accuracy is not measured. Unsupported or out-of-domain images can be rejected by the plant gate or get low confidence.
- **Model cold start.** The live Modal app scales to zero. The first request after idle can be slow.
- **MongoDB needed for accounts and history.** Without MongoDB, anonymous prediction runs without saving; login, register, history, and farms return `503`.
- **Refresh token rotation can end a session in two tabs.** If two tabs send the same refresh token at the same time, one request is treated as replay and the chain is revoked. The user must sign in again.
- **Open Pillow advisory.** Pillow 13.0.0 has advisory `GHSA-rr9w-vmjp-9cg9` (`ImageMath`). The app does not use `ImageMath`. CI ignores it until Pillow is upgraded to a fixed release.
- **Audit log scope.** Auth events are logged to stdout. There is no separate audit log storage or log viewer in this repo.
- **No live external checks in the test suite.** Tests do not call live Modal, Docker, or a real MongoDB instance.
