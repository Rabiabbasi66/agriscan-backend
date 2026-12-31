#!/usr/bin/env python
"""Create indexes for the RAG kb_chunks collection.

1. Regular MongoDB indexes: unique chunk_id, plus crop / class_name / category
   (used for filtering).
2. One Atlas Vector Search index on the `embedding` field (cosine similarity)
   with filter fields for `crop` and `class_name`.

Run from backend/:
    python rag/create_index.py            # create what is missing
    python rag/create_index.py --recreate # drop and recreate the vector index

Atlas Vector Search needs a MongoDB Atlas cluster (M0 free tier or higher).
On a local MongoDB server the regular indexes are still created and the script
prints why the vector index was skipped.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from pymongo import ASCENDING, MongoClient, errors  # noqa: E402

from app.config import get_settings  # noqa: E402

KB_COLLECTION = "kb_chunks"

# Plain indexes are safe to ensure on every run (MongoDB is idempotent here).
PLAIN_INDEXES = [
    ([("chunk_id", ASCENDING)], {"unique": True, "name": "uniq_chunk_id"}),
    ([("crop", ASCENDING)], {"name": "crop"}),
    ([("class_name", ASCENDING)], {"name": "class_name"}),
    ([("category", ASCENDING)], {"name": "category"}),
]


def ensure_plain_indexes(db) -> None:
    """Create the regular kb_chunks indexes (idempotent)."""
    collection = db[KB_COLLECTION]
    for keys, options in PLAIN_INDEXES:
        collection.create_index(list(keys), **options)
    print(f"Plain indexes ensured on {KB_COLLECTION}")


def _vector_index_definition(settings) -> dict:
    return {
        "name": settings.RAG_VECTOR_INDEX,
        "type": "vectorSearch",
        "definition": {
            "fields": [
                {
                    "type": "vector",
                    "path": "embedding",
                    "numDimensions": settings.EMBEDDING_DIM,
                    "similarity": "cosine",
                },
                {"type": "filter", "path": "crop"},
                {"type": "filter", "path": "class_name"},
            ]
        },
    }


def _existing_search_indexes(db) -> dict[str, dict]:
    """Return {name: info} for kb_chunks search indexes; {} if unsupported."""
    try:
        return {idx["name"]: idx for idx in db[KB_COLLECTION].list_search_indexes()}
    except (errors.OperationFailure, AttributeError) as exc:
        print(f"NOTE: cannot list search indexes: {exc}")
        return {}


def ensure_vector_index(db, settings, *, recreate: bool = False) -> int:
    """Create the Atlas Vector Search index. Returns a process exit code."""
    name = settings.RAG_VECTOR_INDEX
    existing = _existing_search_indexes(db)

    if recreate and name in existing:
        db.command({"dropSearchIndex": KB_COLLECTION, "name": name})
        print(f"Dropped existing search index: {name}")
        existing.pop(name, None)

    if name in existing:
        print(f"Vector search index already exists: {name}")
        return 0

    try:
        db.command({
            "createSearchIndexes": KB_COLLECTION,
            "indexes": [_vector_index_definition(settings)],
        })
    except errors.OperationFailure as exc:
        code = exc.code
        message = str(exc)[:300]
        print(f"FAIL: could not create vector search index ({name}): {message}")
        if code in (59, 115, 8000) or "vectorSearch" in message or "not supported" in message:
            print(
                "Atlas Vector Search is not available on this deployment.\n"
                "- It needs a MongoDB Atlas cluster (M0 free tier or higher).\n"
                "- A local mongod or a non-Atlas host cannot run $vectorSearch.\n"
                "- After the cluster is ready, run this script again and then rag/ingest.py."
            )
        return 1

    print(
        f"Created vector search index {name} on {KB_COLLECTION}"
        f" (dim {settings.EMBEDDING_DIM}, cosine, filters: crop, class_name)"
    )
    print("Search indexes are built in the background; wait until status is READY.")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Create kb_chunks indexes")
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="drop and recreate the Atlas Vector Search index",
    )
    args = parser.parse_args()

    settings = get_settings()
    client = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=15000)
    try:
        client.admin.command("ping")
        db = client[settings.mongodb_db_name]
        ensure_plain_indexes(db)
        return ensure_vector_index(db, settings, recreate=args.recreate)
    except errors.PyMongoError as exc:
        print(f"FAIL: MongoDB error: {exc}")
        return 1
    finally:
        client.close()


if __name__ == "__main__":
    sys.exit(main())
