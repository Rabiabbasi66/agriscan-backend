from fastapi import FastAPI, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import JSONResponse
from contextlib import asynccontextmanager
from pathlib import Path
from fastapi.staticfiles import StaticFiles
import asyncio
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
_test_images_dir = Path(__file__).resolve().parents[1] / "test_images"
if _test_images_dir.is_dir():
    app.mount(
        "/test_images",
        StaticFiles(directory=_test_images_dir),
        name="test_images"
    )


@app.middleware("http")
async def add_process_time_header(request: Request, call_next):
    start = time.perf_counter()
    response = await call_next(request)
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    response.headers["X-Process-Time-Ms"] = str(elapsed)
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    logger.exception("Unhandled error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={"detail": "Internal server error", "type": type(exc).__name__},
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