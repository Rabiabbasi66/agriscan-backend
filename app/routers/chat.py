# Disease Advisor chat endpoint (RAG over kb_chunks).
#
# Contract: POST /api/v1/chat  (JWT login required)
#   body: {message, prediction_id?, history?: [{role, content}]}
#   response: {answer, sources: [{title, url}], used_prediction}
#
# The route only adds to the API. Existing routers are unchanged.
from bson import ObjectId
from fastapi import APIRouter, Depends, HTTPException
from motor.motor_asyncio import AsyncIOMotorDatabase

from app.config import settings
from app.dependencies import get_current_active_user, get_db
from app.schemas.chat import ChatRequest, ChatResponse, ChatSource
from app.services.chat_service import ChatUnavailableError, _fixed, answer_question
from app.utils.ratelimit import check_user_rate_limit

router = APIRouter()


@router.post(
    "/chat",
    response_model=ChatResponse,
    summary="Ask the Disease Advisor (login required)",
)
async def chat(
    payload: ChatRequest,
    current_user=Depends(get_current_active_user),
    db: AsyncIOMotorDatabase = Depends(get_db),
):
    # Per-account limit: the chat calls a paid model and each user has their
    # own budget of CHAT_RATE_LIMIT messages per window.
    check_user_rate_limit(
        str(current_user["_id"]),
        limit=settings.CHAT_RATE_LIMIT,
        window_seconds=settings.RATE_LIMIT_WINDOW_SECONDS,
        scope="chat",
    )

    if settings.LLM_PROVIDER.lower() != "gemini" or not settings.LLM_API_KEY:
        raise HTTPException(503, _fixed(payload.language, "busy"))

    prediction = None
    if payload.prediction_id:
        if not ObjectId.is_valid(payload.prediction_id):
            raise HTTPException(422, "Invalid prediction id")
        # Owner-scoped, like GET /predictions/{id}: someone else's scan is a 404.
        prediction = await db.predictions.find_one(
            {
                "_id": ObjectId(payload.prediction_id),
                "user_id": str(current_user["_id"]),
            }
        )
        if not prediction:
            raise HTTPException(404, "Prediction not found")

    try:
        result = await answer_question(
            db,
            message=payload.message,
            history=payload.history,
            prediction=prediction,
            language=payload.language,
        )
    except ChatUnavailableError as exc:
        headers = {"Retry-After": str(exc.retry_after)} if exc.retry_after else None
        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc) or "Disease Advisor is temporarily unavailable.",
            headers=headers,
        )

    return ChatResponse(
        answer=result["answer"],
        sources=[ChatSource(**src) for src in result["sources"]],
        used_prediction=result["used_prediction"],
    )
