"""Gemini embedding API client for the RAG knowledge base.

Uses the public Gemini REST endpoint with the API key in the
`x-goog-api-key` header (never in the URL, so it cannot leak into logs or
exception messages). Documents and queries use different task types so the
retrieval model can tell the two apart.

Model and size come from settings:
  EMBEDDING_MODEL (default gemini-embedding-001)
  EMBEDDING_DIM   (default 768; must match the Atlas vector index)
"""
from __future__ import annotations

import time

import httpx

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta"
TASK_DOCUMENT = "RETRIEVAL_DOCUMENT"
TASK_QUERY = "RETRIEVAL_QUERY"

# The batch endpoint accepts up to 100 requests. 64 keeps each call small and
# predictable if one batch has to be retried.
BATCH_SIZE = 64
MAX_RETRIES = 3
RETRYABLE_STATUS = {429, 500, 502, 503, 504}


class EmbeddingError(RuntimeError):
    """Raised when the embedding API fails or returns malformed data."""


def _post_batch(
    texts: list[str],
    *,
    task_type: str,
    api_key: str,
    model: str,
    dim: int,
    timeout: float,
    client: httpx.Client,
) -> list[list[float]]:
    url = f"{GEMINI_API_BASE}/models/{model}:batchEmbedContents"
    payload = {
        "requests": [
            {
                "model": f"models/{model}",
                "content": {"parts": [{"text": text}]},
                "taskType": task_type,
                "outputDimensionality": dim,
            }
            for text in texts
        ]
    }
    headers = {"x-goog-api-key": api_key, "content-type": "application/json"}

    last_error = ""
    for attempt in range(MAX_RETRIES):
        try:
            response = client.post(url, json=payload, headers=headers, timeout=timeout)
        except httpx.HTTPError as exc:
            last_error = f"network error ({type(exc).__name__})"
        else:
            if response.status_code == 200:
                try:
                    data = response.json()
                    embeddings = [item["values"] for item in data["embeddings"]]
                except (KeyError, TypeError, ValueError) as exc:
                    raise EmbeddingError("embedding API returned malformed data") from exc
                if len(embeddings) != len(texts):
                    raise EmbeddingError(
                        f"embedding API returned {len(embeddings)} vectors for {len(texts)} texts"
                    )
                return embeddings
            if response.status_code in RETRYABLE_STATUS:
                last_error = f"HTTP {response.status_code}"
            else:
                message = ""
                try:
                    message = str(response.json().get("error", {}).get("message", ""))[:200]
                except ValueError:
                    pass
                raise EmbeddingError(
                    f"embedding API rejected the request: HTTP {response.status_code}"
                    + (f" ({message})" if message else "")
                )
        if attempt < MAX_RETRIES - 1:
            time.sleep(2 ** attempt)
    raise EmbeddingError(f"embedding API failed after {MAX_RETRIES} attempts: {last_error}")


def embed_texts(
    texts: list[str],
    *,
    task_type: str,
    api_key: str,
    model: str,
    dim: int,
    timeout: float = 30.0,
) -> list[list[float]]:
    """Embed a list of texts in batches. Order matches the input order."""
    if not texts:
        return []
    if not api_key:
        raise EmbeddingError("LLM_API_KEY is not set; cannot call the embedding API")
    vectors: list[list[float]] = []
    with httpx.Client() as client:
        for start in range(0, len(texts), BATCH_SIZE):
            batch = texts[start:start + BATCH_SIZE]
            batch_vectors = _post_batch(
                batch,
                task_type=task_type,
                api_key=api_key,
                model=model,
                dim=dim,
                timeout=timeout,
                client=client,
            )
            for vector in batch_vectors:
                if len(vector) != dim:
                    raise EmbeddingError(
                        f"embedding API returned {len(vector)} values, expected {dim}"
                    )
            vectors.extend(batch_vectors)
    return vectors


def embed_documents(
    texts: list[str], *, api_key: str, model: str, dim: int, timeout: float = 30.0
) -> list[list[float]]:
    return embed_texts(
        texts,
        task_type=TASK_DOCUMENT,
        api_key=api_key,
        model=model,
        dim=dim,
        timeout=timeout,
    )


def embed_query(
    text: str, *, api_key: str, model: str, dim: int, timeout: float = 30.0
) -> list[float]:
    vectors = embed_texts(
        [text],
        task_type=TASK_QUERY,
        api_key=api_key,
        model=model,
        dim=dim,
        timeout=timeout,
    )
    return vectors[0]
