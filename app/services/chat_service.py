"""Disease Advisor chat: retrieval over kb_chunks plus a grounded Gemini answer.

Flow:
  1. Embed the user's question (query task type) with the same embedding model
     that built kb_chunks.
  2. Run $vectorSearch on kb_chunks. When a saved scan is attached, prefer its
     class, its crop, and the app FAQ chunks; otherwise search everything.
  3. Ask Gemini to answer ONLY from the retrieved passages, under a strict
     system prompt. The answer is post-checked for pesticide doses.
  4. Return the answer with the sources of the passages that were used.

Message text is never logged. Only counts and failure reasons are logged.
"""
from __future__ import annotations

import logging
import re
from datetime import datetime, timezone

from starlette.concurrency import run_in_threadpool

from app.config import settings as app_settings
from app.services.llm import LLMError, generate_text
from rag.embeddings import EmbeddingError, embed_query

logger = logging.getLogger(__name__)

KB_COLLECTION = "kb_chunks"

# Confidence under this percent is shown to the user as uncertain.
LOW_CONFIDENCE_PERCENT = 60
# Number of candidate vectors considered before the top-K cut.
NUM_CANDIDATES = 60
# Maximum sources returned with one answer.
MAX_SOURCES = 6


class ChatUnavailableError(RuntimeError):
    """The advisor cannot answer right now (retrieval or model failure).

    status_code and retry_after let the route return a friendly JSON error.
    """

    def __init__(self, message: str, *, status_code: int = 503, retry_after: int | None = None):
        super().__init__(message)
        self.status_code = status_code
        self.retry_after = retry_after


QUOTA_MESSAGE = (
    "The Disease Advisor has reached its request limit for now. "
    "Please try again later."
)
BUSY_MESSAGE = "The Disease Advisor is busy right now. Please try again in a minute."
RETRIEVAL_MESSAGE = "Disease Advisor is temporarily unavailable. Please try again shortly."


SYSTEM_PROMPT = """You are the Disease Advisor in AgriScan 3D, a crop leaf scanning app.

STRICT RULES:
1. Answer ONLY from the KNOWLEDGE BASE CONTEXT in the first user message. Do not use outside knowledge. If the context does not contain the answer, say that you cannot answer this from your knowledge base, and tell the user to ask a local agriculture officer or extension service. Do not guess.
2. AgriScan uses an image classifier (YOLOv8n-cls) trained on the PlantVillage dataset. It gives one label for the whole image. Never mention bounding boxes, object detection, "detections", or affected leaf area.
3. A scan is a first opinion, not a diagnosis. Say this when it matters. If the scan confidence is below 60 percent, say the result is uncertain and ask for a clearer photo of one leaf in good light.
4. Never give pesticide or fertiliser doses, mixing rates, or product quantities. Say: "Follow the product label and ask a local agriculture officer."
5. Stay in scope: crop diseases, pests, symptoms, prevention, and how to use AgriScan 3D. Politely refuse other topics.
6. Reply in the same language the user writes in: English, Urdu script, or Roman Urdu.
7. Keep the answer short and practical: 2 to 6 short sentences or a short list. Plain text only, no markdown headings.
8. Do not invent sources, products, or facts that are not in the context."""

DOSE_PATTERNS = [
    re.compile(
        r"(?i)\b\d+(?:\.\d+)?\s*(?:ml|millilit(?:er|re)s?|l|lit(?:er|re)s?|g|grams?|kg|kilograms?|oz|ounces?|tbsp|tsp|cups?)\s*"
        r"(?:/|per|in|to)\s*(?:l|lit(?:er|re)s?|gallon|gal|ha|hectares?|acres?|\d+\s*(?:l|lit(?:er|re)s?|gallon|gal))\b"
    ),
    re.compile(
        r"(?i)\b(?:ml|millilit(?:er|re)s?|g|grams?|kg|kilograms?|oz|ounces?)\s*/\s*"
        r"(?:l|lit(?:er|re)s?|ha|hectares?|acres?|gallon|gal)\b"
    ),
    re.compile(r"(?i)\b(?:parts\s+per\s+(?:million|billion)|ppm)\b"),
    re.compile(
        r"(?i)\b(?:tablespoons?|teaspoons?|tbsp|tsp)\s+(?:of\s+\w+\s+)?per\s+(?:gallon|lit(?:er|re))\b"
    ),
    re.compile(r"(?i)\b(?:mix|dilute|apply)\s+\d+(?:\.\d+)?\s*(?:ml|g|kg|oz)\b"),
]

DOSE_REFUSAL = (
    "I cannot give product doses or mixing rates. "
    "Follow the product label and ask a local agriculture officer."
)

NO_CONTEXT_ANSWER = (
    "I could not find anything about this in my knowledge base. "
    "Please ask a local agriculture officer or your extension service. "
    "You can also try rephrasing the question."
)


def _contains_dose(text: str) -> bool:
    return any(pattern.search(text) for pattern in DOSE_PATTERNS)


def _normalise_history(history, max_turns: int = 0) -> list[tuple[str, str]]:
    """Return (role, content) pairs, last max_turns kept, alternating roles."""
    max_turns = max_turns or app_settings.CHAT_MAX_HISTORY_TURNS
    turns: list[tuple[str, str]] = []
    for item in history or []:
        role = getattr(item, "role", None) or (item.get("role") if isinstance(item, dict) else None)
        content = getattr(item, "content", None) or (item.get("content") if isinstance(item, dict) else None)
        if role not in ("user", "assistant") or not content:
            continue
        content = str(content).strip()
        if not content:
            continue
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + "\n" + content)
        else:
            turns.append((role, content))
    # Drop a leading assistant turn: the model conversation must start with
    # the user.
    while turns and turns[0][0] == "assistant":
        turns.pop(0)
    return turns[-max_turns:]


def _prediction_context(prediction: dict | None) -> str:
    if not prediction:
        return ""
    lines = [
        "A saved AgriScan scan by this user is attached to this chat.",
        f"- Crop: {prediction.get('crop', 'unknown')}",
        f"- Predicted label: {prediction.get('disease', 'unknown')}",
        f"- Class name: {prediction.get('class_name', 'unknown')}",
        f"- Confidence: {prediction.get('confidence', 'unknown')} percent",
    ]
    if prediction.get("is_healthy"):
        lines.append("- The model matched this photo to a healthy class.")
    try:
        confidence = float(prediction.get("confidence"))
        if confidence < LOW_CONFIDENCE_PERCENT:
            lines.append(
                f"- NOTE: confidence is below {LOW_CONFIDENCE_PERCENT} percent, so the result "
                "is uncertain. Tell the user this and ask for a clearer photo of one leaf in good light."
            )
    except (TypeError, ValueError):
        pass
    lines.append("- The classifier does not see the photo here; treat the label as a first opinion, not a diagnosis.")
    return "\n".join(lines)


def _format_context(chunks: list[dict]) -> str:
    blocks = []
    for index, chunk in enumerate(chunks, start=1):
        title = chunk.get("title") or chunk.get("chunk_id", "")
        meta = []
        if chunk.get("crop"):
            meta.append(f"Crop: {chunk['crop']}")
        if chunk.get("class_name"):
            meta.append(f"Class: {chunk['class_name']}")
        urls = [
            str(src.get("url"))
            for src in (chunk.get("sources") or [])
            if isinstance(src, dict) and src.get("url")
        ]
        header = f"[{index}] {title}" + (f" ({'; '.join(meta)})" if meta else "")
        body = str(chunk.get("text", "")).strip()
        block = f"{header}\n{body}"
        if urls:
            block += "\nSources: " + " ".join(urls)
        blocks.append(block)
    return "\n\n".join(blocks)


def build_contents(
    history,
    message: str,
    chunks: list[dict],
    prediction: dict | None,
) -> list[dict]:
    """Build Gemini `contents`: context preamble on the first user turn."""
    turns = _normalise_history(history) + [("user", message)]
    preamble_parts = []
    context = _format_context(chunks)
    if context:
        preamble_parts.append(
            "KNOWLEDGE BASE CONTEXT (use only this to answer):\n"
            "=== CONTEXT START ===\n"
            f"{context}\n"
            "=== CONTEXT END ==="
        )
    pred_block = _prediction_context(prediction)
    if pred_block:
        preamble_parts.append("SCAN CONTEXT:\n" + pred_block)
    preamble = "\n\n".join(preamble_parts)

    contents: list[dict] = []
    first_user_seen = False
    for role, text in turns:
        if role == "user" and not first_user_seen:
            first_user_seen = True
            text = f"{preamble}\n\nUSER QUESTION:\n{text}" if preamble else text
        contents.append({"role": "model" if role == "assistant" else "user", "parts": [{"text": text}]})
    return contents


async def retrieve_chunks(
    db,
    query_vector: list[float],
    *,
    crop: str | None = None,
    class_name: str | None = None,
    top_k: int = 0,
) -> list[dict]:
    """Run $vectorSearch on kb_chunks. Raises ChatUnavailableError on failure."""
    top_k = top_k or app_settings.RAG_TOP_K
    stage: dict = {
        "index": app_settings.RAG_VECTOR_INDEX,
        "path": "embedding",
        "queryVector": query_vector,
        "numCandidates": NUM_CANDIDATES,
        "limit": top_k,
    }
    if class_name or crop:
        ors: list[dict] = []
        if class_name:
            ors.append({"class_name": class_name})
        if crop:
            ors.append({"crop": crop})
        # App FAQ chunks have class_name = None and apply to every question.
        ors.append({"class_name": None})
        stage["filter"] = {"$or": ors}

    pipeline = [
        {"$vectorSearch": stage},
        {
            "$project": {
                "_id": 0,
                "chunk_id": 1,
                "title": 1,
                "crop": 1,
                "class_name": 1,
                "category": 1,
                "section": 1,
                "text": 1,
                "sources": 1,
                "score": {"$meta": "vectorSearchScore"},
            }
        },
    ]
    try:
        return await db[KB_COLLECTION].aggregate(pipeline).to_list(length=top_k)
    except Exception as exc:  # noqa: BLE001 - PyMongo errors vary by server
        logger.error("chat retrieval failed: %s", type(exc).__name__)
        raise ChatUnavailableError(RETRIEVAL_MESSAGE) from exc


def collect_sources(chunks: list[dict]) -> list[dict]:
    """Unique sources from the retrieved chunks, in retrieval order."""
    seen: set[str] = set()
    sources: list[dict] = []
    for chunk in chunks:
        for src in chunk.get("sources") or []:
            if not isinstance(src, dict):
                continue
            url = str(src.get("url") or "").strip()
            title = str(src.get("title") or "").strip()
            if not url or not title or url in seen:
                continue
            seen.add(url)
            sources.append({"title": title, "url": url})
            if len(sources) >= MAX_SOURCES:
                return sources
    return sources


def _safe_answer(answer: str) -> str:
    answer = (answer or "").strip()
    if not answer:
        return NO_CONTEXT_ANSWER
    if _contains_dose(answer):
        # The prompt forbids doses; this is a hard stop if one slips through.
        return DOSE_REFUSAL
    return answer


async def answer_question(
    db,
    *,
    message: str,
    history,
    prediction: dict | None,
) -> dict:
    """Answer one question. Returns {answer, sources, used_prediction}."""
    if not app_settings.LLM_API_KEY:
        raise ChatUnavailableError("Disease Advisor is not available.")

    try:
        query_vector = await run_in_threadpool(
            embed_query,
            message,
            api_key=app_settings.LLM_API_KEY,
            model=app_settings.EMBEDDING_MODEL,
            dim=app_settings.EMBEDDING_DIM,
            timeout=app_settings.LLM_TIMEOUT_SECONDS,
        )
    except EmbeddingError as exc:
        logger.error("chat embedding failed: %s", exc)
        raise ChatUnavailableError(RETRIEVAL_MESSAGE) from exc

    chunks = await retrieve_chunks(
        db,
        query_vector,
        crop=prediction.get("crop") if prediction else None,
        class_name=prediction.get("class_name") if prediction else None,
    )
    used_prediction = prediction is not None
    if not chunks:
        return {"answer": NO_CONTEXT_ANSWER, "sources": [], "used_prediction": used_prediction}

    contents = build_contents(history, message, chunks, prediction)
    try:
        answer = await run_in_threadpool(
            generate_text,
            system_instruction=SYSTEM_PROMPT,
            contents=contents,
            api_key=app_settings.LLM_API_KEY,
            models=app_settings.llm_models,
            timeout=app_settings.LLM_TIMEOUT_SECONDS,
        )
    except LLMError as exc:
        logger.error("chat generation failed: kind=%s (models tried=%d)", exc.kind, len(app_settings.llm_models))
        if exc.kind == "quota":
            raise ChatUnavailableError(
                QUOTA_MESSAGE, status_code=429, retry_after=exc.retry_after
            ) from exc
        raise ChatUnavailableError(BUSY_MESSAGE, status_code=503) from exc

    sources = collect_sources(chunks)
    answer = _safe_answer(answer)
    logger.info(
        "chat answered (used_prediction=%s, sources=%d, answer_chars=%d)",
        used_prediction,
        len(sources),
        len(answer),
    )
    return {"answer": answer, "sources": sources, "used_prediction": used_prediction}
