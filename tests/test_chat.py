"""
Disease Advisor chat tests — mocked MongoDB and mocked LLM.

Covers:
  - JWT required (401 without a token)
  - another user's prediction_id -> 404; invalid id -> 422
  - message validation (too long / blank) -> 422
  - per-user rate limit triggers and resets after the window
  - crop / class_name filter passed to $vectorSearch
  - dose guard replaces real doses, ignores harmless numbers
  - low-confidence (<60%) note is added to the model prompt
  - off-topic refusal rule is in the system prompt
  - quota / busy errors become friendly JSON errors
  - fallback model list is tried in order

Run: pytest tests/test_chat.py -v
"""
import json
import time
from datetime import datetime
from unittest.mock import AsyncMock, MagicMock

import pytest
from bson import ObjectId
from httpx import ASGITransport, AsyncClient

from app.config import settings
from app.dependencies import get_current_active_user, get_db
from app.main import app
from app.services import chat_service
from app.services.llm import LLMError, generate_text
from app.utils import ratelimit

BASE = "/api/v1/chat"

USER_A = {"_id": ObjectId(), "email": "a@agriscan.io", "is_active": True}
USER_B = {"_id": ObjectId(), "email": "b@agriscan.io", "is_active": True}


def _chunk(**over):
    chunk = {
        "chunk_id": "tomato_early_blight#0",
        "title": "Tomato early blight",
        "crop": "Tomato",
        "class_name": "Tomato___Early_blight",
        "category": "fungal",
        "section": "overview",
        "text": (
            "Tomato early blight. Crop: Tomato | Fungal disease. Causal agent: Alternaria solani.\n\n"
            "Overview: A common foliar disease that begins on older lower leaves.\n\n"
            "Symptoms:\n- Brown lesions with concentric rings on older leaves\n"
        ),
        "sources": [
            {"title": "Early Blight / Tomato", "publisher": "UC IPM",
             "url": "https://ipm.ucanr.edu/agriculture/tomato/early-blight/"},
        ],
        "score": 0.9,
    }
    chunk.update(over)
    return chunk


def _prediction(owner, **over):
    doc = {
        "_id": ObjectId(),
        "user_id": str(owner["_id"]),
        "crop": "Tomato",
        "disease": "Early blight",
        "class_name": "Tomato___Early_blight",
        "confidence": 88.0,
        "is_healthy": False,
        "created_at": datetime.utcnow(),
    }
    doc.update(over)
    return doc


class _AggregateCursor:
    def __init__(self, docs):
        self._docs = docs

    async def to_list(self, length):
        return list(self._docs[:length])


class _ChunksCollection:
    def __init__(self, docs):
        self.docs = docs
        self.pipeline = None

    def aggregate(self, pipeline):
        self.pipeline = pipeline
        return _AggregateCursor(self.docs)


class FakeDb:
    """Minimal database stand-in: kb_chunks (vector search) + predictions."""

    def __init__(self, chunks=None, prediction=None):
        self.chunks = _ChunksCollection(list(chunks if chunks is not None else [_chunk()]))
        self._prediction = prediction
        self.predictions = MagicMock()
        self.predictions.find_one = AsyncMock(side_effect=self._find_prediction)

    async def _find_prediction(self, query):
        doc = self._prediction
        if not doc:
            return None
        if query.get("_id") == doc["_id"] and query.get("user_id") == doc["user_id"]:
            return doc
        return None

    def __getitem__(self, name):
        if name == "kb_chunks":
            return self.chunks
        raise KeyError(name)


@pytest.fixture(autouse=True)
def _clean_rate_limits():
    ratelimit._buckets.clear()
    ratelimit._windows.clear()
    yield
    ratelimit._buckets.clear()
    ratelimit._windows.clear()
    app.dependency_overrides.clear()


@pytest.fixture
def fake_llm(monkeypatch):
    """Mock embedding + generation; records prompts passed to the model."""
    calls = {"prompts": [], "models": []}

    def _embed(text, **_):
        calls.setdefault("query", text)
        return [0.1] * 8

    def _generate(*, system_instruction, contents, api_key, models, timeout=0, **_):
        calls["prompts"].append(contents)
        calls["models"].append(list(models))
        return "Early blight is a fungal disease of tomato. This is a first opinion, not a diagnosis."

    monkeypatch.setattr(chat_service, "embed_query", _embed)
    monkeypatch.setattr(chat_service, "generate_text", _generate)
    return calls


def _wire(db, user=USER_A):
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_current_active_user] = lambda: dict(user)


async def _post(payload, **kwargs):
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://test") as c:
        return await c.post(BASE, json=payload, **kwargs)


# ── Auth ──────────────────────────────────────────────────────────────────

async def test_chat_requires_auth(fake_llm):
    """No token -> rejected by the real HTTPBearer dependency."""
    app.dependency_overrides[get_db] = lambda: FakeDb()
    resp = await _post({"message": "What is tomato early blight?"})
    assert resp.status_code == 401
    assert fake_llm["prompts"] == []


# ── Prediction ownership ──────────────────────────────────────────────────

async def test_other_users_prediction_id_returns_404(fake_llm):
    db = FakeDb(prediction=_prediction(USER_B))
    _wire(db, USER_A)
    resp = await _post({
        "message": "Explain my scan result",
        "prediction_id": str(_prediction(USER_B)["_id"]),
    })
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Prediction not found"
    # The query was scoped to the caller, never to the other user.
    db.predictions.find_one.assert_awaited_once()
    query = db.predictions.find_one.call_args.args[0]
    assert query["user_id"] == str(USER_A["_id"])
    assert fake_llm["prompts"] == []
    assert db.chunks.pipeline is None


async def test_invalid_prediction_id_returns_422(fake_llm):
    _wire(FakeDb())
    resp = await _post({"message": "Explain my scan", "prediction_id": "not-an-object-id"})
    assert resp.status_code == 422
    assert resp.json()["detail"] == "Invalid prediction id"


# ── Input validation ──────────────────────────────────────────────────────

async def test_message_too_long_returns_422(fake_llm):
    _wire(FakeDb())
    resp = await _post({"message": "x" * (settings.CHAT_MAX_MESSAGE_CHARS + 1)})
    assert resp.status_code == 422
    assert fake_llm["prompts"] == []


async def test_blank_message_returns_422(fake_llm):
    _wire(FakeDb())
    resp = await _post({"message": "    "})
    assert resp.status_code == 422


async def test_history_longer_than_limit_returns_422(fake_llm):
    _wire(FakeDb())
    history = [{"role": "user", "content": "hi"}] * 13
    resp = await _post({"message": "hello", "history": history})
    assert resp.status_code == 422


# ── Rate limit ────────────────────────────────────────────────────────────

async def test_per_user_rate_limit_triggers_and_resets(fake_llm, monkeypatch):
    monkeypatch.setattr(settings, "CHAT_RATE_LIMIT", 2)
    monkeypatch.setattr(settings, "RATE_LIMIT_WINDOW_SECONDS", 60)
    _wire(FakeDb())

    first = await _post({"message": "What is early blight?"})
    second = await _post({"message": "How do I prevent it?"})
    third = await _post({"message": "And what about late blight?"})
    assert first.status_code == 200
    assert second.status_code == 200
    assert third.status_code == 429
    assert "Too many requests" in third.json()["detail"]
    assert int(third.headers["Retry-After"]) >= 1
    assert len(fake_llm["prompts"]) == 2

    # Another user still has their own budget.
    app.dependency_overrides[get_current_active_user] = lambda: dict(USER_B)
    other = await _post({"message": "What is early blight?"})
    assert other.status_code == 200

    # After the window passes, the first user can ask again.
    real_monotonic = time.monotonic
    future = real_monotonic() + 61
    monkeypatch.setattr(ratelimit.time, "monotonic", lambda: future)
    app.dependency_overrides[get_current_active_user] = lambda: dict(USER_A)
    again = await _post({"message": "Is it spread by rain?"})
    assert again.status_code == 200


# ── Retrieval filter ──────────────────────────────────────────────────────

async def test_vector_search_without_prediction_has_no_filter(fake_llm):
    db = FakeDb()
    _wire(db)
    resp = await _post({"message": "How do I prevent tomato blight?"})
    assert resp.status_code == 200
    stage = db.chunks.pipeline[0]["$vectorSearch"]
    assert stage["index"] == settings.RAG_VECTOR_INDEX
    assert stage["path"] == "embedding"
    assert "filter" not in stage


async def test_vector_search_filter_uses_crop_and_class_name(fake_llm):
    prediction = _prediction(USER_A)
    db = FakeDb(prediction=prediction)
    _wire(db)
    resp = await _post({
        "message": "What should I do for my plant?",
        "prediction_id": str(prediction["_id"]),
    })
    assert resp.status_code == 200
    body = resp.json()
    assert body["used_prediction"] is True
    assert resp.json()["sources"] == [
        {"title": "Early Blight / Tomato", "url": "https://ipm.ucanr.edu/agriculture/tomato/early-blight/"}
    ]

    stage = db.chunks.pipeline[0]["$vectorSearch"]
    ors = stage["filter"]["$or"]
    assert {"class_name": "Tomato___Early_blight"} in ors
    assert {"crop": "Tomato"} in ors
    assert {"class_name": None} in ors  # app FAQ chunks always included


# ── Dose guard ────────────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [
    "Apply 5 ml per litre of fungicide.",
    "Use 2 g/L of copper spray every week.",
    "Spray 2 kg per hectare before rain.",
    "Mix 10 ml in 1 litre of water.",
])
def test_dose_guard_replaces_answers_with_real_doses(bad):
    assert chat_service._safe_answer(bad) == chat_service.DOSE_REFUSAL


@pytest.mark.parametrize("safe", [
    "Water the plant for 10 days and keep humidity at 20%.",
    "Scout the field for 7 days after rain; 20% humidity is fine.",
    "Rotate crops for two to three years.",
    "The scan confidence is 45 percent, so it is uncertain.",
])
def test_dose_guard_does_not_fire_on_harmless_text(safe):
    assert chat_service._safe_answer(safe) == safe


async def test_dose_answer_is_replaced_end_to_end(fake_llm, monkeypatch):
    monkeypatch.setattr(
        chat_service, "generate_text",
        lambda **_kw: "Spray 5 ml per litre of the fungicide on every leaf.",
    )
    _wire(FakeDb())
    resp = await _post({"message": "How much fungicide should I mix?"})
    assert resp.status_code == 200
    assert resp.json()["answer"] == chat_service.DOSE_REFUSAL


# ── Low confidence path ───────────────────────────────────────────────────

async def test_low_confidence_adds_uncertainty_note_to_prompt(fake_llm):
    prediction = _prediction(USER_A, confidence=45.0)
    db = FakeDb(prediction=prediction)
    _wire(db)
    resp = await _post({
        "message": "What is wrong with my tomato plant?",
        "prediction_id": str(prediction["_id"]),
    })
    assert resp.status_code == 200
    prompt_text = fake_llm["prompts"][0][0]["parts"][0]["text"]
    assert "confidence is below 60 percent" in prompt_text
    assert "Confidence: 45.0 percent" in prompt_text
    assert "used_prediction" not in prompt_text  # no stray debug markers


async def test_high_confidence_has_no_uncertainty_note(fake_llm):
    prediction = _prediction(USER_A, confidence=88.0)
    db = FakeDb(prediction=prediction)
    _wire(db)
    resp = await _post({
        "message": "What is wrong with my tomato plant?",
        "prediction_id": str(prediction["_id"]),
    })
    assert resp.status_code == 200
    prompt_text = fake_llm["prompts"][0][0]["parts"][0]["text"]
    assert "confidence is below 60 percent" not in prompt_text
    assert "Confidence: 88.0 percent" in prompt_text


# ── Scope rules ───────────────────────────────────────────────────────────

def test_system_prompt_has_strict_rules():
    prompt = chat_service.SYSTEM_PROMPT
    assert "ONLY from the KNOWLEDGE BASE CONTEXT" in prompt
    assert "Never mention bounding boxes" in prompt
    assert "60-percent confidence caution" in prompt
    assert "ONLY when a saved scan is attached" in prompt
    assert "Never give pesticide or fertiliser doses" in prompt
    assert "Stay in scope" in prompt
    assert "app guide" in prompt


def test_system_prompt_urdu_rule():
    prompt = chat_service.system_prompt("ur")
    assert "Urdu script" in prompt
    assert "not Roman Urdu" in prompt
    assert "ٹماٹر (Tomato)" in prompt
    # English prompt stays English-only.
    assert "Urdu script" not in chat_service.SYSTEM_PROMPT


async def test_out_of_scope_answer_is_returned_unchanged(fake_llm, monkeypatch):
    refusal = ("I cannot answer this from your knowledge base. "
               "Please ask a local agriculture officer or extension service.")
    monkeypatch.setattr(chat_service, "generate_text", lambda **_kw: refusal)
    _wire(FakeDb())
    resp = await _post({"message": "Who won the cricket world cup?"})
    assert resp.status_code == 200
    body = resp.json()
    assert body["answer"] == refusal
    # The refusal still carries the context sources it was given, never invented ones.
    assert all(s["url"].startswith("https://") for s in body["sources"])


# ── Friendly quota / busy errors ──────────────────────────────────────────

async def test_quota_error_returns_friendly_429_json(fake_llm, monkeypatch):
    def _boom(**_kw):
        raise LLMError("all models are out of quota", kind="quota", retry_after=120)

    monkeypatch.setattr(chat_service, "generate_text", _boom)
    _wire(FakeDb())
    resp = await _post({"message": "What is early blight?"})
    assert resp.status_code == 429
    body = resp.json()
    assert set(body) == {"detail"}
    assert "request limit" in body["detail"]
    assert resp.headers.get("Retry-After") == "120"


async def test_busy_error_returns_friendly_503_json(fake_llm, monkeypatch):
    def _boom(**_kw):
        raise LLMError("model API failed: HTTP 503", kind="busy")

    monkeypatch.setattr(chat_service, "generate_text", _boom)
    _wire(FakeDb())
    resp = await _post({"message": "What is early blight?"})
    assert resp.status_code == 503
    body = resp.json()
    assert set(body) == {"detail"}
    assert "busy" in body["detail"]


# ── Language option ───────────────────────────────────────────────────────

async def test_invalid_language_returns_422(fake_llm):
    _wire(FakeDb())
    resp = await _post({"message": "hello", "language": "fr"})
    assert resp.status_code == 422
    assert fake_llm["prompts"] == []


async def test_urdu_language_is_accepted(fake_llm):
    _wire(FakeDb())
    question = "ٹماٹر کی فصل کیسے بچائیں؟"
    resp = await _post({"message": question, "language": "ur"})
    assert resp.status_code == 200
    # Retrieval embedded the Urdu question itself (multilingual embedding model).
    assert fake_llm["query"] == question


async def test_urdu_prompt_and_localised_texts(fake_llm, monkeypatch):
    seen = {}

    def _generate(*, system_instruction, contents, **_kw):
        seen["system"] = system_instruction
        return "ٹماٹر (Tomato) کی جلدی بلیائٹ ایک فنگس کی بیماری ہے۔"

    monkeypatch.setattr(chat_service, "generate_text", _generate)
    _wire(FakeDb())
    resp = await _post({"message": "tell me about early blight", "language": "ur"})
    assert resp.status_code == 200
    assert "Urdu script" in seen["system"]


async def test_urdu_quota_error_is_localised(fake_llm, monkeypatch):
    def _boom(**_kw):
        raise LLMError("all models are out of quota", kind="quota", retry_after=30)

    monkeypatch.setattr(chat_service, "generate_text", _boom)
    _wire(FakeDb())
    resp = await _post({"message": "hi", "language": "ur"})
    assert resp.status_code == 429
    detail = resp.json()["detail"]
    assert any("\u0600" <= ch <= "\u06FF" for ch in detail)


def test_localised_fixed_texts():
    ur_dose = chat_service._fixed("ur", "dose_refusal")
    assert any("\u0600" <= ch <= "\u06FF" for ch in ur_dose)
    assert chat_service._safe_answer("Spray 5 ml per litre.", "ur") == ur_dose
    en_dose = chat_service._fixed("en", "dose_refusal")
    assert chat_service._safe_answer("Spray 5 ml per litre.", "en") == en_dose
    assert chat_service._safe_answer("Spray 5 ml per litre.") == chat_service.DOSE_REFUSAL


# ── Urdu dose guard ───────────────────────────────────────────────────────

@pytest.mark.parametrize("bad", [
    "پانی میں پانچ ملی لیٹر فی لیٹر سپرے ملائیں۔",
    "10 گرام فی ایکڑ کھاد ڈالیں۔",
    "پچاس ملی لیٹر پانی میں شامل کریں۔",
    "۲ کلوگرام فی ہیکٹر استعمال کریں۔",
    "5 ملی لیٹر فی لیٹر پانی میں ملائیں۔",
])
def test_urdu_dose_guard_blocks_doses(bad):
    assert chat_service._contains_dose(bad)
    assert chat_service._safe_answer(bad, "ur") == chat_service._fixed("ur", "dose_refusal")


@pytest.mark.parametrize("safe", [
    "پودے کو 10 دن تک پانی دیتے رہیں۔",
    "نمی 50 فیصد رکھیں۔",
    "یہ پودا 2 سال میں بڑا ہو جائے گا۔",
    "کاشت کے بعد 15 دن انتظار کریں۔",
    "Keep humidity near 60 percent for 10 days.",
])
def test_urdu_dose_guard_ignores_harmless_text(safe):
    assert not chat_service._contains_dose(safe)
    assert chat_service._safe_answer(safe, "ur") == safe


# ── Fallback model list ───────────────────────────────────────────────────

def test_llm_models_parses_primary_and_fallbacks(monkeypatch):
    monkeypatch.setattr(settings, "LLM_MODEL", "primary-model")
    monkeypatch.setattr(settings, "LLM_FALLBACK_MODEL", " fallback-a , fallback-b,primary-model, ")
    assert settings.llm_models == ["primary-model", "fallback-a", "fallback-b"]


class _FakeResponse:
    def __init__(self, status_code, payload):
        self.status_code = status_code
        self._payload = payload
        self.text = json.dumps(payload)

    def json(self):
        return self._payload


class _FakeClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.urls = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def post(self, url, json=None, headers=None, timeout=None):
        self.urls.append(url)
        return self._responses.pop(0)


def _ok(text):
    return _FakeResponse(200, {"candidates": [{"content": {"parts": [{"text": text}]}}]})


def _quota():
    return _FakeResponse(429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED",
                                         "message": "quota exceeded",
                                         "details": [{"retryDelay": "45s"}]}})


def test_generate_text_falls_back_to_next_model_on_quota(monkeypatch):
    import app.services.llm as llm

    fake = _FakeClient([_quota(), _ok("fallback answer")])
    monkeypatch.setattr(llm.httpx, "Client", lambda: fake)
    answer = generate_text(
        system_instruction="sys",
        contents=[{"role": "user", "parts": [{"text": "hi"}]}],
        api_key="test-key",
        models=["primary", "fallback"],
    )
    assert answer == "fallback answer"
    assert len(fake.urls) == 2
    assert "models/primary:generateContent" in fake.urls[0]
    assert "models/fallback:generateContent" in fake.urls[1]


def test_generate_text_raises_quota_error_when_all_models_exhausted(monkeypatch):
    import app.services.llm as llm

    fake = _FakeClient([_quota(), _quota()])
    monkeypatch.setattr(llm.httpx, "Client", lambda: fake)
    with pytest.raises(LLMError) as exc_info:
        generate_text(
            system_instruction="sys",
            contents=[{"role": "user", "parts": [{"text": "hi"}]}],
            api_key="test-key",
            models=["primary", "fallback"],
        )
    assert exc_info.value.kind == "quota"
    assert exc_info.value.retry_after == 46


def test_generate_text_skips_unknown_model(monkeypatch):
    import app.services.llm as llm

    not_found = _FakeResponse(404, {"error": {"code": 404, "status": "NOT_FOUND",
                                              "message": "model not found"}})
    fake = _FakeClient([not_found, _ok("second model answer")])
    monkeypatch.setattr(llm.httpx, "Client", lambda: fake)
    answer = generate_text(
        system_instruction="sys",
        contents=[{"role": "user", "parts": [{"text": "hi"}]}],
        api_key="test-key",
        models=["gone", "alive"],
    )
    assert answer == "second model answer"


def test_generate_text_never_logs_api_key(monkeypatch, caplog):
    import app.services.llm as llm

    fake = _FakeClient([_quota()])
    monkeypatch.setattr(llm.httpx, "Client", lambda: fake)
    with caplog.at_level("WARNING"):
        with pytest.raises(LLMError):
            generate_text(
                system_instruction="sys",
                contents=[{"role": "user", "parts": [{"text": "hi"}]}],
                api_key="SUPER-SECRET-KEY-VALUE",
                models=["primary"],
            )
    assert "SUPER-SECRET-KEY-VALUE" not in caplog.text
