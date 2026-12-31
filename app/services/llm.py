"""Gemini generateContent client for the Disease Advisor.

The API key travels in the `x-goog-api-key` header, never in the URL, so it
cannot leak into logs or exception text. Request and answer text are never
logged here.
"""
from __future__ import annotations

import time

import httpx

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
MAX_ATTEMPTS = 2
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class LLMError(RuntimeError):
    """Raised when the model call fails or returns no usable answer."""


def _extract_text(data: dict) -> str:
    candidates = data.get("candidates") or []
    if not candidates:
        raise LLMError("model returned no candidates")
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
        raise LLMError(f"model returned no answer text (finishReason={finish})")
    return answer


def _without_thinking_config(payload: dict) -> dict:
    generation = dict(payload.get("generationConfig") or {})
    generation.pop("thinkingConfig", None)
    return {**payload, "generationConfig": generation}


def generate_text(
    *,
    system_instruction: str,
    contents: list[dict],
    api_key: str,
    model: str,
    timeout: float = 30.0,
    temperature: float = 0.2,
    max_output_tokens: int = 900,
) -> str:
    """Call generateContent and return the visible answer text."""
    if not api_key:
        raise LLMError("LLM_API_KEY is not set")

    url = f"{GEMINI_API_BASE}/models/{model}:generateContent"
    headers = {"x-goog-api-key": api_key, "content-type": "application/json"}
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

    last_error = ""
    with httpx.Client() as client:
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = client.post(url, json=payload, headers=headers, timeout=timeout)
            except httpx.HTTPError as exc:
                last_error = f"network error ({type(exc).__name__})"
            else:
                if response.status_code == 200:
                    try:
                        return _extract_text(response.json())
                    except (ValueError, TypeError) as exc:
                        raise LLMError("model returned malformed data") from exc
                if response.status_code == 400 and "thinkingConfig" in response.text:
                    # Model does not accept thinkingConfig: retry without it.
                    payload = _without_thinking_config(payload)
                    continue
                if response.status_code in RETRYABLE_STATUS:
                    last_error = f"HTTP {response.status_code}"
                else:
                    message = ""
                    try:
                        message = str(response.json().get("error", {}).get("message", ""))[:200]
                    except ValueError:
                        pass
                    raise LLMError(
                        f"model API rejected the request: HTTP {response.status_code}"
                        + (f" ({message})" if message else "")
                    )
            if attempt < MAX_ATTEMPTS - 1:
                time.sleep(1.5)
    raise LLMError(f"model API failed: {last_error}")
