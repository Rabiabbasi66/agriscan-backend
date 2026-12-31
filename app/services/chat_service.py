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

import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path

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


# Fixed user-facing texts, per answer language. "ur" answers use Urdu script.
FIXED_TEXTS = {
    "en": {
        "quota": (
            "The Disease Advisor has reached its request limit for now. "
            "Please try again later."
        ),
        "busy": "The Disease Advisor is busy right now. Please try again in a minute.",
        "retrieval": "Disease Advisor is temporarily unavailable. Please try again shortly.",
        "dose_refusal": (
            "I cannot give product doses or mixing rates. "
            "Follow the product label and ask a local agriculture officer."
        ),
        "no_context": (
            "I could not find anything about this in my knowledge base. "
            "Please ask a local agriculture officer or your extension service. "
            "You can also try rephrasing the question."
        ),
    },
    "ur": {
        "quota": (
            "Disease Advisor اس وقت اپنی حد تک پہنچ چکا ہے۔ "
            "براہ کرم کچھ دیر بعد دوبارہ کوشش کریں۔"
        ),
        "busy": (
            "Disease Advisor اس وقت مصروف ہے۔ "
            "براہ کرم ایک منٹ بعد دوبارہ کوشش کریں۔"
        ),
        "retrieval": (
            "Disease Advisor عارضی طور پر دستیاب نہیں ہے۔ "
            "براہ کرم کچھ دیر بعد دوبارہ کوشش کریں۔"
        ),
        "dose_refusal": (
            "میں پیسٹیسائیڈ یا کھاد کی خوراک اور تناسب نہیں دے سکتا۔ "
            "پروڈکٹ کے لیبل کی پیروی کریں اور اپنے علاقے کے زرعی افسر سے مشورہ کریں۔"
        ),
        "no_context": (
            "میں اپنے علم کے مطابق اس کا جواب نہیں دے سکا۔ "
            "براہ کرم اپنے علاقے کے زرعی افسر یا ایکسٹینشن سروس سے رابطہ کریں۔ "
            "آپ سوال کو دوسرے انداز میں بھی پوچھ سکتے ہیں۔"
        ),
    },
}


def _fixed(language: str, key: str) -> str:
    return FIXED_TEXTS.get(language, FIXED_TEXTS["en"])[key]


_BASE_SYSTEM_PROMPT = """You are the Disease Advisor in AgriScan 3D, a crop leaf scanning app.

STRICT RULES:
1. Answer ONLY from the KNOWLEDGE BASE CONTEXT in the first user message. Do not use outside knowledge. If the context does not contain the answer, say that you cannot answer this from your knowledge base, and tell the user to ask a local agriculture officer or extension service. Do not guess.
2. AgriScan uses an image classifier (YOLOv8n-cls) trained on the PlantVillage dataset. It gives one label for the whole image. Never mention bounding boxes, object detection, "detections", or affected leaf area.
3. A scan is a first opinion, not a diagnosis. Mention this, or the 60-percent confidence caution, ONLY when a saved scan is attached or the question is about a scan result. For general disease, prevention and app questions do not add this boilerplate.
4. Never give pesticide or fertiliser doses, mixing rates, or product quantities. Say: "Follow the product label and ask a local agriculture officer."
5. Stay in scope: crop diseases, pests, symptoms, prevention, how to use AgriScan 3D, and questions about the app itself (the app guide covers the scanner, history, dashboard, 3D view and advisor). Politely refuse other topics.
6. {language_rule}
7. Keep the answer short and practical: 2 to 6 short sentences or a short list. Plain text only, no markdown headings.
8. Do not invent sources, products, or facts that are not in the context."""

_LANGUAGE_RULES = {
    "en": "Answer in simple English.",
    "ur": (
        "Answer in Urdu script (not Roman Urdu), using simple farmer-friendly words. "
        "Keep crop and disease names in Urdu with the English name in brackets the first "
        "time (for example ٹماٹر (Tomato)). Keep sentences short."
    ),
}

_GLOSSARY_PATH = Path(__file__).resolve().parents[2] / "rag" / "urdu_glossary.json"


def _load_urdu_glossary() -> str:
    """Render rag/urdu_glossary.json as prompt text. Empty string on any problem."""
    try:
        data = json.loads(_GLOSSARY_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    lines: list[str] = []
    terms = data.get("terms") or {}
    if terms:
        lines.append("Fixed terms (English = Urdu, use exactly these):")
        lines += [f"- {en} = {ur}" for en, ur in terms.items()]
    names = data.get("disease_names") or {}
    if names:
        lines.append("Disease and healthy-class names (use exactly these forms):")
        lines += [f"- {ur}" for ur in names.values()]
    rules = data.get("rules") or {}
    if rules:
        lines.append("Terminology rules:")
        lines += [f"- {rule}" for rule in rules]
    return "\n".join(lines)


def system_prompt(language: str = "en") -> str:
    rule = _LANGUAGE_RULES.get(language, _LANGUAGE_RULES["en"])
    if language == "ur":
        glossary = _load_urdu_glossary()
        if glossary:
            rule += "\n\nURDU GLOSSARY (mandatory wording):\n" + glossary
    return _BASE_SYSTEM_PROMPT.format(language_rule=rule)


# Kept for callers/tests that inspect the default English prompt.
SYSTEM_PROMPT = system_prompt("en")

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

# Urdu-script dose patterns. Digits may be Western (0-9) or Urdu-Indic
# (۰-۹, U+06F0-U+06F9); numbers may also be written as words (پانچ، بیس).
# Units are matched only in dose contexts: a "per" unit (فی لیٹر، فی ایکڑ،
# فی ہیکٹر، فی گیلون، "/", "per") or a small measure unit directly after the
# number (گرام، کلوگرام، کلو، ملی لیٹر، ملی گرام). Litres and acres/hectares
# alone are not enough, and days (دن) or percentages (فیصد) are not units,
# so harmless text like "10 دن" or "50 فیصد" does not trip the guard.
_URDU_DIGITS = "0-9\\u06F0-\\u06F9"
_URDU_NUMBER_WORDS = (
    "ایک|دو|تین|چار|پانچ|چھ|سات|آٹھ|نو|دس|گیارہ|بارہ|تیرہ|چودہ|پندرہ|سولہ|"
    "سترہ|اٹھارہ|انیس|بیس|پچیس|تیس|چالیس|پچاس|سو|آدھا|پاؤ"
)
_URDU_NUM = rf"(?:[{_URDU_DIGITS}]+(?:\.[{_URDU_DIGITS}]+)?|(?:{_URDU_NUMBER_WORDS}))"
_URDU_SMALL_UNITS = r"(?:ملی\s*لیٹر|ملیگرام|گرام|کلوگرام|کلو)"
_URDU_ANY_UNIT = rf"(?:{_URDU_SMALL_UNITS}|لیٹر)"
_URDU_PER_UNIT = r"(?:فی\s*(?:لیٹر|ایکڑ|ہیکٹر|گیلون)|/|per\b)"

URDO_DOSE_PATTERNS = [
    # Number + unit + per-unit: "پانچ ملی لیٹر فی لیٹر", "2 کلوگرام فی ایکڑ"
    re.compile(
        rf"(?<!\w){_URDU_NUM}\s+{_URDU_ANY_UNIT}\s+{_URDU_PER_UNIT}",
        re.IGNORECASE,
    ),
    # Number + small measure unit (no per needed): "10 گرام", "پچاس ملی لیٹر"
    re.compile(
        rf"(?<!\w){_URDU_NUM}\s+{_URDU_SMALL_UNITS}\b",
        re.IGNORECASE,
    ),
    # Western-style unit written with Urdu digits: "۵ ml فی لیٹر"
    re.compile(
        rf"(?<!\w)[{_URDU_DIGITS}]+\s*(?:ml|millilit(?:er|re)s?|g|grams?|kg|kilograms?|oz|ounces?)\s*{_URDU_PER_UNIT}",
        re.IGNORECASE,
    ),
]

ALL_DOSE_PATTERNS = DOSE_PATTERNS + URDO_DOSE_PATTERNS

DOSE_REFUSAL = _fixed("en", "dose_refusal")

NO_CONTEXT_ANSWER = _fixed("en", "no_context")


def _contains_dose(text: str) -> bool:
    return any(pattern.search(text) for pattern in ALL_DOSE_PATTERNS)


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
    lines.append(
        "- HOW TO ANSWER ABOUT THIS SCAN: first state the crop, the predicted disease "
        "or healthy label, and the confidence as a number (percent). Then give 3 "
        "concrete next steps based on the KNOWLEDGE BASE CONTEXT (for example: remove "
        "affected leaves, improve airflow, avoid overhead watering, check the plant "
        "again in a few days, ask a local agriculture officer). Keep it to about 4-6 "
        "short sentences in simple words. No doses or quantities."
    )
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
            if isinstance(src, dict) and src.get("url") and "github.com" not in str(src.get("url"))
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
            if "github.com" in url:
                continue
            if not title:
                continue
            # URL-less sources (e.g. the app guide) dedupe on their title.
            key = url or f"title:{title}"
            if key in seen:
                continue
            seen.add(key)
            sources.append({"title": title, "url": url})
            if len(sources) >= MAX_SOURCES:
                return sources
    return sources


# Repository links must never reach the user, even if the model echoes one.
_REPO_URL_RE = re.compile(r"(?:https?://)?(?:www\.)?github\.com/\S+")


def _safe_answer(answer: str, language: str = "en") -> str:
    answer = (answer or "").strip()
    if not answer:
        return _fixed(language, "no_context")
    answer = _REPO_URL_RE.sub("", answer)
    answer = re.sub(r"[ \t]{2,}", " ", answer).strip()
    if _contains_dose(answer):
        # The prompt forbids doses; this is a hard stop if one slips through.
        return _fixed(language, "dose_refusal")
    return answer


async def answer_question(
    db,
    *,
    message: str,
    history,
    prediction: dict | None,
    language: str = "en",
) -> dict:
    """Answer one question. Returns {answer, sources, used_prediction}."""
    language = language if language in FIXED_TEXTS else "en"
    if not app_settings.LLM_API_KEY:
        raise ChatUnavailableError(_fixed(language, "busy"))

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
        raise ChatUnavailableError(_fixed(language, "retrieval")) from exc

    chunks = await retrieve_chunks(
        db,
        query_vector,
        crop=prediction.get("crop") if prediction else None,
        class_name=prediction.get("class_name") if prediction else None,
    )
    used_prediction = prediction is not None
    if not chunks:
        return {
            "answer": _fixed(language, "no_context"),
            "sources": [],
            "used_prediction": used_prediction,
        }

    contents = build_contents(history, message, chunks, prediction)
    try:
        answer = await run_in_threadpool(
            generate_text,
            system_instruction=system_prompt(language),
            contents=contents,
            api_key=app_settings.LLM_API_KEY,
            models=app_settings.llm_models,
            timeout=app_settings.LLM_TIMEOUT_SECONDS,
        )
    except LLMError as exc:
        logger.error("chat generation failed: kind=%s (models tried=%d)", exc.kind, len(app_settings.llm_models))
        if exc.kind == "quota":
            raise ChatUnavailableError(
                _fixed(language, "quota"), status_code=429, retry_after=exc.retry_after
            ) from exc
        raise ChatUnavailableError(_fixed(language, "busy"), status_code=503) from exc

    sources = collect_sources(chunks)
    answer = _safe_answer(answer, language)
    logger.info(
        "chat answered (used_prediction=%s, sources=%d, answer_chars=%d)",
        used_prediction,
        len(sources),
        len(answer),
    )
    return {"answer": answer, "sources": sources, "used_prediction": used_prediction}
