from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi.staticfiles import StaticFiles
import asyncio
import json
import time
import logging

from app.config import settings
from app.database import db
from app.utils.logger import setup_logging
from app.routers import auth, farms, health
from app.routers import predict
from app.routers import predictions

# Domain routers with incomplete owner scoping — mounted only when
# ENABLE_DOMAIN_ROUTERS=true. Import lazily so disabling truly removes them.
if settings.ENABLE_DOMAIN_ROUTERS:
    from app.routers import fields, uploads, results, notifications
    _domain_routers = [
        (fields.router, "Fields"),
        (uploads.router, "Uploads"),
        (results.router, "Results"),
        (notifications.router, "Notifications"),
    ]
else:
    _domain_routers = []
from app.services.disease_predictor import get_predictor
from starlette.concurrency import run_in_threadpool


setup_logging()
logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("🚀 AgriScan 3D API starting up...")
    if await db.connect():
        logger.info("✅ Connected to MongoDB")
    else:
        # Cold starts (Modal/Docker) can make the first Atlas handshake slow;
        # give it one retry before running without persistence.
        await asyncio.sleep(3)
        if await db.connect():
            logger.info("✅ Connected to MongoDB (retry)")
        else:
            logger.warning("MongoDB unavailable - AI scans run without persistence")

    # Load the trained weights once and keep them resident. Failures are
    # logged instead of aborting startup: /predict then answers 503 clearly.
    try:
        predictor = await run_in_threadpool(get_predictor)
        await run_in_threadpool(predictor.warm_up)
        logger.info("✅ YOLOv8 model ready (%d classes)", predictor.num_classes)
    except Exception:
        logger.exception("❌ YOLOv8 model failed to load — /predict will return 503")

    yield
    logger.info("🔻 Shutting down...")
    await db.close()
    logger.info("✅ Disconnected from MongoDB")


app = FastAPI(
    title=settings.APP_NAME,
    version=settings.APP_VERSION,
    description="AgriScan 3D AI Crop Disease Detection API",
    # Interactive API docs are a dev convenience; disable them in production
    # so endpoint schemas are not publicly enumerable.
    docs_url=None if settings.is_production else "/docs",
    redoc_url=None if settings.is_production else "/redoc",
    openapi_url=None if settings.is_production else "/openapi.json",
    lifespan=lifespan,
    swagger_ui_parameters={"persistAuthorization": True}
)


app.add_middleware(GZipMiddleware, minimum_size=1000)

# Explicit origins only: a wildcard is incompatible with allow_credentials
# (browsers reject "Access-Control-Allow-Origin: *" on credentialed requests).
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    # Optional regex for extra origins (CORS_ORIGIN_REGEX env). Empty/unset
    # means no regex matching — explicit ALLOWED_ORIGINS only. A broad
    # pattern here is dangerous because allow_credentials=True.
    allow_origin_regex=settings.CORS_ORIGIN_REGEX or None,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Resolve relative to backend/ so the mount works regardless of shell CWD,
# and skip it entirely if the directory is absent (e.g. fresh checkout).
def _mount_dev_static(application: FastAPI, *, is_production: bool, directory: Path) -> bool:
    """Mount the local sample images in development only."""
    if is_production or not directory.is_dir():
        return False
    application.mount(
        "/test_images",
        StaticFiles(directory=directory),
        name="test_images",
    )
    return True


_test_images_dir = Path(__file__).resolve().parents[1] / "test_images"
_mount_dev_static(
    app,
    is_production=settings.is_production,
    directory=_test_images_dir,
)


class _BodyTooLarge(Exception):
    """Internal signal from the streaming body guard."""


class UploadBodyLimitMiddleware:
    """Reject an oversized /predict request before multipart parsing.

    The endpoint still checks the file size, but Starlette parses and spools
    multipart bodies before the handler runs. This ASGI layer caps the whole
    request body first, including chunked bodies with no Content-Length.
    """

    def __init__(self, app, max_body_size: int, path: str = "/api/v1/predict"):
        self.app = app
        self.max_body_size = max_body_size
        self.path = path

    async def _reject(self, send) -> None:
        body = json.dumps({"detail": "Image too large"}).encode("utf-8")
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"connection", b"close"),
            ],
        })
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send) -> None:
        if (
            scope.get("type") != "http"
            or scope.get("method") != "POST"
            or scope.get("path") != self.path
        ):
            await self.app(scope, receive, send)
            return

        headers = dict(scope.get("headers") or [])
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length) > self.max_body_size:
                    await self._reject(send)
                    return
            except ValueError:
                # Let the HTTP layer reject an invalid Content-Length.
                pass

        received = 0
        response_started = False

        async def limited_receive():
            nonlocal received
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > self.max_body_size:
                    raise _BodyTooLarge
            return message

        async def tracking_send(message):
            nonlocal response_started
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if response_started:
                raise
            await self._reject(send)


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    # API responses can contain user data (predictions, tokens, profile);
    # forbid browser/proxy caching. Static mounts keep their own defaults.
    if request.url.path.startswith("/api/"):
        response.headers["Cache-Control"] = "no-store"
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "strict-origin-when-cross-origin")
    return response


# Add last so this guard is the outermost middleware and sees the request body
# before Starlette's multipart parser spools it.
app.add_middleware(
    UploadBodyLimitMiddleware,
    max_body_size=settings.MAX_UPLOAD_SIZE + 64 * 1024,
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
    )


PREFIX = "/api/v1"

# Health lives outside the API prefix so probes can hit plain /health.
app.include_router(health.router, tags=["Health"])

for router, tag in [
    (auth.router, "Auth"),
    (farms.router, "Farms"),
    *_domain_routers,
    (predict.router, "Disease Prediction"),
    (predictions.router, "Predictions"),
]:
    app.include_router(router, prefix=PREFIX, tags=[tag])


@app.get("/")
async def root():
    return {
        "message": "AgriScan 3D API",
        "status": "running",
        "version": settings.APP_VERSION,
    }