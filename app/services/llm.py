"""Gemini generateContent client for the Disease Advisor.

The API key travels in the `x-goog-api-key` header, never in the URL, so it
cannot leak into logs or exception text. Request and answer text are never
logged here; only model names and HTTP status codes are logged.

Models are tried in order (settings.llm_models: LLM_MODEL then each entry in
LLM_FALLBACK_MODEL). A daily/per-minute quota error (429 / RESOURCE_EXHAUSTED)
or an unknown model moves straight to the next model. Busy / network errors
are retried once on the same model before moving on.
"""
from __future__ import annotations

import logging
import re
import time

import httpx

logger = logging.getLogger(__name__)

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
MAX_ATTEMPTS_PER_MODEL = 2
RETRYABLE_STATUS = {500, 502, 503, 504}

_RETRY_DELAY_RE = re.compile(r"^(\d+(?:\.\d+)?)s$")


class LLMError(RuntimeError):
    """Raised when the model call fails or returns no usable answer.

    kind: "quota"  - every model is out of quota (429); retry later
          "busy"   - every model is unavailable/busy (503, timeout, network)
          "error"  - a non-retryable API error or bad response
    """

    def __init__(self, message: str, *, kind: str = "busy", retry_after: int | None = None):
        super().__init__(message)
        self.kind = kind
        self.retry_after = retry_after


def _extract_text(data: dict) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        raise LLMError("model returned no candidates", kind="error")
    candidate = candidates[0]
    parts = (candidate.get("content") or {}).get("parts") or []
    # Gemini 3 models may return internal "thought" parts; only the visible
    # answer text belongs in the reply.
    texts = [
        part.get("text", "")
        for part in parts
        if isinstance(part, dict) and not part.get("thought")
    ]
    answer = "".join(texts).strip()
    if not answer:
        finish = candidate.get("finishReason") or "unknown"
        raise LLMError(f"model returned no answer text (finishReason={finish})", kind="error")
    return answer


def _without_thinking_config(payload: dict) -> dict:
    generation = dict(payload.get("generationConfig") or {})
    generation.pop("thinkingConfig", None)
    return {**payload, "generationConfig": generation}


def _error_info(response: httpx.Response) -> tuple[str, str, int | None]:
    """Return (status, message, retry_after_seconds) from an error response."""
    status = ""
    message = ""
    retry_after = None
    try:
        error = response.json().get("error", {}) or {}
        status = str(error.get("status") or "")
        message = str(error.get("message") or "")[:200]
        for detail in error.get("details") or []:
            if not isinstance(detail, dict):
                continue
            delay = detail.get("retryDelay")
            if isinstance(delay, str):
                match = _RETRY_DELAY_RE.match(delay.strip())
                if match:
                    retry_after = int(float(match.group(1))) + 1
    except (ValueError, AttributeError):
        pass
    return status, message, retry_after


def generate_text(
    *,
    system_instruction: str,
    contents: list[dict],
    api_key: str,
    models: list[str],
    timeout: float = 40.0,
    temperature: float = 0.2,
    max_output_tokens: int = 900,
) -> str:
    """Call generateContent across the model list and return the answer text."""
    if not api_key:
        raise LLMError("LLM_API_KEY is not set", kind="error")
    models = [m for m in models if m]
    if not models:
        raise LLMError("no LLM model configured", kind="error")

    headers = {"x-goog-api-key": api_key, "content-type": "application/json"}
    quota_hit = False
    retry_after: int | None = None
    last_error = ""
    last_kind = "busy"

    with httpx.Client() as client:
        for model in models:
            url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
            payload = {
                "systemInstruction": {"parts": [{"text": system_instruction}]},
                "contents": contents,
                "generationConfig": {
                    "temperature": temperature,
                    "maxOutputTokens": max_output_tokens,
                    # Keep thinking off for short, grounded answers (lower latency).
                    "thinkingConfig": {"thinkingBudget": 0},
                },
            }
            for attempt in range(MAX_ATTEMPTS_PER_MODEL):
                try:
                    response = client.post(url, json=payload, headers=headers, timeout=timeout)
                except httpx.HTTPError as exc:
                    last_error = f"network error ({type(exc).__name__})"
                    last_kind = "busy"
                    logger.warning("LLM %s: %s", model, last_error)
                else:
                    if response.status_code == 200:
                        try:
                            return _extract_text(response.json())
                        except (ValueError, TypeError) as exc:
                            raise LLMError("model returned malformed data", kind="error") from exc
                    if response.status_code == 400 and "thinkingConfig" in response.text:
                        # Model does not accept thinkingConfig: retry without it.
                        payload = _without_thinking_config(payload)
                        continue
                    status, message, delay = _error_info(response)
                    if response.status_code == 429 or status == "RESOURCE_EXHAUSTED":
                        quota_hit = True
                        last_kind = "quota"
                        retry_after = delay or retry_after
                        last_error = "quota exceeded"
                        logger.warning("LLM %s: quota exhausted (HTTP 429)", model)
                        break  # try the next model
                    if response.status_code == 404 or status == "NOT_FOUND":
                        last_error = f"model {model} not available"
                        last_kind = "quota"
                        logger.warning("LLM %s: not available (HTTP 404)", model)
                        break  # try the next model
                    if response.status_code in RETRYABLE_STATUS:
                        last_error = f"HTTP {response.status_code}"
                        last_kind = "busy"
                        logger.warning("LLM %s: %s", model, last_error)
                    else:
                        raise LLMError(
                            f"model API rejected the request: HTTP {response.status_code}"
                            + (f" ({message})" if message else ""),
                            kind="error",
                        )
                if attempt < MAX_ATTEMPTS_PER_MODEL - 1:
                    time.sleep(1.5)

    # Every model failed. Report the most useful reason.
    if last_kind == "quota" or quota_hit:
        raise LLMError("all models are out of quota", kind="quota", retry_after=retry_after)
    raise LLMError(f"model API failed: {last_error}", kind="busy")
