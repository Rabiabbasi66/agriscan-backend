#!/usr/bin/env python
"""Embed the RAG knowledge base and store it in MongoDB (kb_chunks).

Idempotent: every chunk has a stable chunk_id and a content hash. On a rerun,
unchanged chunks are not sent to the embedding API again; only new or changed
chunks are re-embedded and upserted. Chunks that no longer exist in the
knowledge base are deleted from kb_chunks.

Run from backend/ (after rag/create_index.py):
    python rag/ingest.py            # embed + upsert
    python rag/ingest.py --dry-run  # print the chunk plan, no API, no writes

Needs MONGODB_URI / MONGODB_DB_NAME and LLM_API_KEY in the environment or .env.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pymongo import MongoClient, ReplaceOne, errors  # noqa: E402

from app.config import get_settings  # noqa: E402
from rag.chunker import build_chunks  # noqa: E402
from rag.create_index import KB_COLLECTION, ensure_plain_indexes  # noqa: E402
from rag.embeddings import EmbeddingError, embed_documents  # noqa: E402


def content_hash(chunk: dict, model: str, dim: int) -> str:
    """Hash everything that is stored, so any edit triggers a re-embed."""
    payload = json.dumps(
        {
            "text": chunk["text"],
            "title": chunk["title"],
            "crop": chunk["crop"],
            "class_name": chunk["class_name"],
            "category": chunk["category"],
            "section": chunk["section"],
            "sources": chunk["sources"],
            "model": model,
            "dim": dim,
        },
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def build_documents(chunks: list[dict], settings) -> list[dict]:
    docs = []
    for chunk in chunks:
        doc = dict(chunk)
        doc["text_sha256"] = content_hash(chunk, settings.EMBEDDING_MODEL, settings.EMBEDDING_DIM)
        doc["embedding_model"] = settings.EMBEDDING_MODEL
        doc["embedding_dim"] = settings.EMBEDDING_DIM
        docs.append(doc)
    return docs


def main() -> int:
    parser = argparse.ArgumentParser(description="Ingest the RAG knowledge base")
    parser.add_argument("--dry-run", action="store_true", help="show the plan, do not call APIs or write")
    args = parser.parse_args()

    settings = get_settings()
    chunks = build_chunks()
    if not chunks:
        print("FAIL: no chunks built from rag/knowledge")
        return 1
    docs = build_documents(chunks, settings)

    tokens = [doc["tokens"] for doc in docs]
    print(
        f"Chunks: {len(docs)}  tokens min/avg/max: {min(tokens)}/{sum(tokens)//len(tokens)}/{max(tokens)}"
    )
    if args.dry_run:
        for doc in docs:
            print(f"  {doc['chunk_id']:<48} {doc['tokens']:>4} tokens  {doc['section']}")
        return 0

    if not settings.LLM_API_KEY:
        print("FAIL: LLM_API_KEY is not set; cannot call the embedding API")
        return 1

    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=15000)
    try:
        client.admin.command("ping")
        db = client[settings.mongodb_db_name]
        ensure_plain_indexes(db)
        collection = db[KB_COLLECTION]

        existing = {
            doc["chunk_id"]: doc.get("text_sha256")
            for doc in collection.find({}, {"chunk_id": 1, "text_sha256": 1})
        }
        to_embed = [doc for doc in docs if existing.get(doc["chunk_id"]) != doc["text_sha256"]]
        skipped = len(docs) - len(to_embed)
        print(f"To embed: {len(to_embed)}  unchanged (skipped): {skipped}")

        if to_embed:
            vectors = embed_documents(
                [doc["text"] for doc in to_embed],
                api_key=settings.LLM_API_KEY,
                model=settings.EMBEDDING_MODEL,
                dim=settings.EMBEDDING_DIM,
                timeout=settings.LLM_TIMEOUT_SECONDS,
            )
            now = datetime.now(timezone.utc)
            operations = []
            for doc, vector in zip(to_embed, vectors):
                doc["embedding"] = vector
                doc["updated_at"] = now
                operations.append(ReplaceOne({"chunk_id": doc["chunk_id"]}, doc, upsert=True))

            result = collection.bulk_write(operations, ordered=False)
            print(
                f"Upserted: {result.upserted_count} new, {result.modified_count} updated"
            )

        keep = {doc["chunk_id"] for doc in docs}
        stale = [cid for cid in existing if cid not in keep]
        if stale:
            deleted = collection.delete_many({"chunk_id": {"$nin": sorted(keep)}})
            print(f"Deleted stale chunks: {deleted.deleted_count}")

        total = collection.count_documents({})
        with_embedding = collection.count_documents({"embedding": {"$exists": True}})
        print(f"kb_chunks now holds {total} chunks ({with_embedding} with embeddings)")
        if total != len(docs):
            print("WARN: kb_chunks count differs from the knowledge base chunk count")
        return 0
    except EmbeddingError as exc:
        print(f"FAIL: {exc}")
        return 1
    except errors.PyMongoError as exc:
        print(f"FAIL: MongoDB error: {exc}")
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
