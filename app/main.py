from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi.staticfiles import StaticFiles
import asyncio
import json
import re
import time
import logging
import uuid

from app.config import settings
from app.database import db
from app.utils.logger import setup_logging
from app.utils.security_headers import (
    SECURITY_HEADERS,
    security_headers_for_path as headers_for_path,
)
from app.routers import auth, farms, health
from app.routers import predict
from app.routers import predictions
from app.routers import chat

# Domain routers are owner-scoped but remain opt-in via
# ENABLE_DOMAIN_ROUTERS=true (default false). Import lazily so disabling
# truly removes them.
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

# Error monitoring is a no-op unless SENTRY_DSN is configured.
from app.observability import init_sentry
init_sentry()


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
    """Reject oversized request bodies before framework parsing.

    The /predict endpoint still checks the file size, but Starlette parses and
    spools multipart bodies before the handler runs. This ASGI layer caps the
    whole request body first, including chunked bodies with no Content-Length.
    Other API requests (auth, profile, …) get a smaller JSON/form limit.
    """

    def __init__(
        self,
        app,
        max_body_size: int,
        path: str = "/api/v1/predict",
        json_max_body_size: int = 1_048_576,
        api_prefix: str = "/api/",
    ):
        self.app = app
        self.max_body_size = max_body_size
        self.json_max_body_size = json_max_body_size
        self.path = path
        self.api_prefix = api_prefix

    def _limit_for(self, method: str, path: str):
        """Return (limit_bytes, detail) or None when the body is not capped."""
        if method == "POST" and path == self.path:
            return self.max_body_size, "Image too large"
        if method in {"POST", "PUT", "PATCH"} and path.startswith(self.api_prefix):
            return self.json_max_body_size, "Request body too large"
        return None

    async def _reject(self, send, detail: str) -> None:
        body = json.dumps({"detail": detail}).encode("utf-8")
        headers = [
            (b"content-type", b"application/json"),
            (b"content-length", str(len(body)).encode("ascii")),
            (b"cache-control", b"no-store"),
            (b"connection", b"close"),
        ]
        headers.extend(
            (name.lower().encode("ascii"), value.encode("ascii"))
            for name, value in SECURITY_HEADERS.items()
        )
        await send({
            "type": "http.response.start",
            "status": 413,
            "headers": headers,
        })
        await send({"type": "http.response.body", "body": body})

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        method = (scope.get("method") or "GET").upper()
        limit = self._limit_for(method, scope.get("path") or "")
        if limit is None:
            await self.app(scope, receive, send)
            return
        max_body_size, detail = limit

        headers = dict(scope.get("headers") or [])
        content_length = headers.get(b"content-length")
        if content_length is not None:
            try:
                if int(content_length) > max_body_size:
                    await self._reject(send, detail)
                    return
            except ValueError:
                # Let the HTTP layer reject an invalid Content-Length.
                pass

        received = 0
        exceeded = False
        response_started = False
        replaced = False

        async def limited_receive():
            nonlocal received, exceeded
            message = await receive()
            if message.get("type") == "http.request":
                received += len(message.get("body", b""))
                if received > max_body_size:
                    exceeded = True
                    raise _BodyTooLarge
            return message

        async def tracking_send(message):
            nonlocal response_started, replaced
            if replaced:
                # Drop the inner app's body after our 413 was sent.
                return
            if (
                exceeded
                and not response_started
                and message.get("type") == "http.response.start"
            ):
                # FastAPI turns an aborted body into a generic 400 parse
                # error. Replace that response with the real 413.
                replaced = True
                response_started = True
                await self._reject(send, detail)
                return
            if message.get("type") == "http.response.start":
                response_started = True
            await send(message)

        try:
            await self.app(scope, limited_receive, tracking_send)
        except _BodyTooLarge:
            if response_started:
                raise
            if not replaced:
                await self._reject(send, detail)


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
    return response


@app.middleware("http")
async def log_requests(request: Request, call_next):
    """One structured line per request: id, method, route, status, duration.

    Deliberately excludes query strings, headers and bodies — URLs can carry
    tokens and bodies carry passwords/chat text. The request id is returned
    to the client as X-Request-ID so support can correlate with Sentry.
    """
    request_id = uuid.uuid4().hex[:12]
    request.state.request_id = request_id
    start = time.perf_counter()
    try:
        response = await call_next(request)
    except Exception:
        logger.exception(
            'http request_id=%s method=%s path=%s status=500 duration_ms=%.1f',
            request_id, request.method, request.url.path,
            (time.perf_counter() - start) * 1000,
        )
        raise
    duration_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    logger.info(
        'http request_id=%s method=%s path=%s status=%d duration_ms=%.1f',
        request_id, request.method, request.url.path, response.status_code, duration_ms,
    )
    return response


class SecurityHeadersMiddleware:
    """Add security headers to every HTTP response, including 404/413/422."""

    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send) -> None:
        if scope.get("type") != "http":
            await self.app(scope, receive, send)
            return

        headers = headers_for_path(scope.get("path") or "")
        encoded = [
            (name.lower().encode("ascii"), value.encode("ascii"))
            for name, value in headers.items()
        ]

        async def send_with_headers(message):
            if message.get("type") == "http.response.start":
                existing = list(message.get("headers") or [])
                present = {name.lower() for name, _ in existing}
                for name, value in encoded:
                    if name not in present:
                        existing.append((name, value))
                message = {**message, "headers": existing}
            await send(message)

        await self.app(scope, receive, send_with_headers)


# Body guard sits inside CORS so its 413 responses still get CORS headers.
app.add_middleware(
    UploadBodyLimitMiddleware,
    max_body_size=settings.MAX_UPLOAD_SIZE + 64 * 1024,
    json_max_body_size=settings.MAX_JSON_BODY_SIZE,
)

# Explicit origins only: a wildcard is incompatible with allow_credentials
# (browsers reject "Access-Control-Allow-Origin: *" on credentialed requests).
# Added last so CORS is the outermost middleware and also covers 413 responses.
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
# Added last so it is the outermost user middleware and covers 413/404/422.
app.add_middleware(SecurityHeadersMiddleware)


def _cors_headers_for(request: Request) -> dict:
    """CORS headers for responses sent outside CORSMiddleware (500 handler)."""
    origin = request.headers.get("origin")
    if not origin:
        return {}
    allowed = origin in settings.allowed_origins
    if not allowed and settings.CORS_ORIGIN_REGEX:
        try:
            allowed = re.fullmatch(settings.CORS_ORIGIN_REGEX, origin) is not None
        except re.error:
            allowed = False
    if not allowed:
        return {}
    return {
        "Access-Control-Allow-Origin": origin,
        "Access-Control-Allow-Credentials": "true",
        "Vary": "Origin",
    }


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    # ServerErrorMiddleware runs outside user middleware, so this response
    # needs the security and CORS headers itself.
    headers = {
        "Cache-Control": "no-store",
        **headers_for_path(request.url.path),
        **_cors_headers_for(request),
    }
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error"},
        headers=headers,
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError):
    """Return validation errors without echoing submitted values."""
    errors = []
    for error in exc.errors():
        errors.append({
            "type": error.get("type", "value_error"),
            "loc": list(error.get("loc", ())),
            "msg": error.get("msg", "Invalid value"),
        })
    return JSONResponse(
        status_code=422,
        content={"detail": errors},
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
    (chat.router, "Disease Advisor"),
]:
    app.include_router(router, prefix=PREFIX, tags=[tag])


@app.get("/")
async def root():
    return {
        "message": "AgriScan 3D API",
        "status": "running",
        "version": settings.APP_VERSION,
    }