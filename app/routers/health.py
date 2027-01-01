import asyncio
import logging
import time

from fastapi import APIRouter
from fastapi.responses import JSONResponse
from starlette.concurrency import run_in_threadpool
from app.database import get_client
from app.config import settings

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/health")
_start_time = time.time()
# Public probe: never let a stalled database hold the request open for the
# full server-selection timeout (20 s).
_DB_PING_TIMEOUT_SECONDS = 3.0


@router.get("", summary="Health check")
async def health():
    return {
        "status": "ok",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "uptime_s": round(time.time() - _start_time),
    }


@router.get("/full", summary="Detailed health check (DB only)")
async def health_full():
    client = get_client()
    db_ok = False
    if client is None:
        logger.warning("Health check: MongoDB is not connected")
    else:
        try:
            await asyncio.wait_for(
                client.admin.command("ping"),
                timeout=_DB_PING_TIMEOUT_SECONDS,
            )
            db_ok = True
        except asyncio.TimeoutError:
            logger.warning("Health check: MongoDB ping timed out")
        except Exception:
            logger.warning("Health check: MongoDB ping failed", exc_info=True)

    # Public probe: report service and database state only. Host resource
    # metrics (CPU, memory) are not exposed on this unauthenticated endpoint.
    return {
        "status": "ok" if db_ok else "degraded",
        "app": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "uptime_s": round(time.time() - _start_time),
        "database": "connected" if db_ok else "unreachable",
    }


@router.get("/ready", summary="Readiness probe (DB + model)")
async def ready():
    """503 until MongoDB answers a ping AND the YOLO weights are loaded.

    The model is loaded once at startup (lifespan); get_predictor() returns
    the cached singleton, so this is cheap after boot. The first call on a
    cold container may be slow — callers should use a generous timeout.
    """
    checks = {"database": "unreachable", "model": "not_loaded"}

    client = get_client()
    if client is not None:
        try:
            await asyncio.wait_for(
                client.admin.command("ping"),
                timeout=_DB_PING_TIMEOUT_SECONDS,
            )
            checks["database"] = "connected"
        except Exception:
            logger.warning("Readiness: MongoDB ping failed", exc_info=True)

    try:
        from app.services.disease_predictor import get_predictor
        predictor = await asyncio.wait_for(
            run_in_threadpool(get_predictor), timeout=60
        )
        checks["model"] = "loaded" if getattr(predictor, "model", None) is not None else "not_loaded"
    except Exception:
        logger.warning("Readiness: model not available", exc_info=True)

    ok = checks["database"] == "connected" and checks["model"] == "loaded"
    return JSONResponse(
        status_code=200 if ok else 503,
        content={
            "status": "ready" if ok else "not_ready",
            "checks": checks,
            "uptime_s": round(time.time() - _start_time),
        },
    )
