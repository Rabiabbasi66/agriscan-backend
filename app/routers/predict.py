# Single-image prediction endpoint for the frontend scanner.
# Flow: validate upload → trained YOLOv8 inference (backend/models/best.pt) →
# persist to MongoDB → respond.
# Contract: {success, data, inference_time_ms, saved_to_db, prediction_id}.
import logging
import time
from datetime import datetime, timezone

from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.database import db
from app.config import get_settings, settings as app_settings
from app.dependencies import get_optional_current_user
from app.utils.ratelimit import rate_limit
from app.services.disease_predictor import (
    DomainGuardUnavailableError,
    InvalidImageError,
    ModelNotReadyError,
    UnsupportedImageError,
    get_predictor,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _run_inference(image_bytes: bytes) -> dict:
    """Blocking model call, always executed in the threadpool."""
    return get_predictor().predict(image_bytes)


# Magic-byte signatures for the only accepted upload types. Content-Type is
# client-controlled and never trusted on its own.
_IMAGE_SIGNATURES = (
    b"\xff\xd8\xff",                    # JPEG
    b"\x89PNG\r\n\x1a\n",               # PNG
)


def _has_allowed_signature(image_bytes: bytes) -> bool:
    if image_bytes.startswith(_IMAGE_SIGNATURES):
        return True
    # WebP: "RIFF" <size:4> "WEBP"
    return (
        len(image_bytes) >= 12
        and image_bytes[:4] == b"RIFF"
        and image_bytes[8:12] == b"WEBP"
    )


@router.post(
    "/predict",
    dependencies=[Depends(rate_limit(
        app_settings.PREDICT_RATE_LIMIT,
        app_settings.RATE_LIMIT_WINDOW_SECONDS,
        "predict",
    ))],
)
async def predict_disease(
    file: UploadFile = File(...),
    current_user=Depends(get_optional_current_user),
):
    settings = get_settings()

    if not file.content_type or not file.content_type.startswith("image/"):
        raise HTTPException(415, "Only image files allowed")

    # Enforce the configured size limit before reading the whole body into
    # memory (DoS guard). Content-Length is a first check; the streamed read
    # below is the authoritative one.
    declared_size = file.size if getattr(file, "size", None) is not None else None
    if declared_size is not None and declared_size > settings.MAX_UPLOAD_SIZE:
        raise HTTPException(413, "Image too large")

    if declared_size is None:
        # Chunked/unknown-length upload: stream at most MAX_UPLOAD_SIZE + 1
        # byte so an unbounded body can't fill RAM before the size check.
        chunks = []
        total = 0
        while chunk := await file.read(1024 * 1024):
            total += len(chunk)
            if total > settings.MAX_UPLOAD_SIZE:
                raise HTTPException(413, "Image too large")
            chunks.append(chunk)
        image_bytes = b"".join(chunks)
    else:
        image_bytes = await file.read()
        if len(image_bytes) > settings.MAX_UPLOAD_SIZE:
            raise HTTPException(413, "Image too large")
    if not image_bytes:
        raise HTTPException(400, "Empty upload")
    if not _has_allowed_signature(image_bytes):
        raise HTTPException(415, "Only JPEG, PNG or WebP images are allowed")

    # Inference runs off the event loop.
    start_time = time.perf_counter()
    try:
        result = await run_in_threadpool(_run_inference, image_bytes)
    except InvalidImageError as exc:
        logger.info("Rejected upload: %s", exc)
        raise HTTPException(400, str(exc))
    except UnsupportedImageError as exc:
        # Decodable image, but not a supported plant leaf: no disease is
        # reported and nothing is persisted.
        logger.info("Unsupported image: %s", exc)
        raise HTTPException(415, str(exc))
    except DomainGuardUnavailableError as exc:
        # Validation cannot run, so the image cannot be proven supported. No
        # disease is produced and nothing is persisted.
        logger.error("Plant-domain validation unavailable: %s", exc)
        raise HTTPException(
            503,
            "AI image validation is temporarily unavailable, so this image "
            "cannot be verified as a supported plant leaf. Nothing was "
            "analysed — please try again shortly.",
        )
    except ModelNotReadyError as exc:
        logger.error("AI model unavailable: %s", exc)
        raise HTTPException(503, "AI model unavailable")
    except Exception:
        logger.exception("Prediction failed")
        raise HTTPException(500, "Prediction failed")

    inference_time = round((time.perf_counter() - start_time) * 1000, 2)

    logger.info(
        "Prediction ok: crop=%s disease=%s confidence=%.2f detected=%s in %sms",
        result.get("crop"), result.get("disease"),
        result.get("confidence", 0.0), result.get("detected"), inference_time,
    )

    # Persistence is non-fatal: the inference result is returned either way.
    # Only authenticated scans are persisted — anonymous requests are
    # inference-only so unauthenticated traffic can't grow the collection.
    prediction_data = {
        # Only reached for authenticated scans (anonymous returns above).
        "user_id": str(current_user["_id"]) if current_user else "anonymous",
        # The upload is not retained, so there is no image URL to claim.
        "image_url": None,
        "detected": bool(result.get("detected", False)),
        "crop": result.get("crop", "unknown"),
        "disease": result.get("disease", "unknown"),
        "confidence": result.get("confidence", 0.0),
        "is_healthy": result.get("is_healthy", False),
        "class_name": result.get("class_name", "unknown"),
        "class_index": result.get("class_index"),
        "top_k": result.get("top_k", []),
        "inference_time_ms": result.get("inference_time_ms", inference_time),
        "preprocess_time_ms": result.get("preprocess_time_ms"),
        "created_at": datetime.now(timezone.utc),
    }

    prediction_id = None
    if current_user is None:
        # Anonymous scans are inference-only: the result is returned but
        # never written to MongoDB — prevents unbounded "anonymous"
        # document growth from unauthenticated traffic.
        logger.info("Anonymous prediction not persisted")
    elif db.database is None:
        logger.warning("Prediction not persisted: MongoDB is unavailable")
    else:
        try:
            collection = db.database["predictions"]
            inserted = await collection.insert_one(prediction_data)
            prediction_id = str(inserted.inserted_id)
            logger.info("Prediction saved to MongoDB: %s", prediction_id)
        except Exception:
            logger.exception("MongoDB save failed for prediction")

    return {
        "success": True,
        "data": result,
        "inference_time_ms": inference_time,
        "saved_to_db": prediction_id is not None,
        "prediction_id": prediction_id,
    }
