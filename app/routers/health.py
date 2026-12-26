import asyncio
import logging
import time

from fastapi import APIRouter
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
