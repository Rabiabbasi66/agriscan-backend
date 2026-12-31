"""RAG (retrieval-augmented generation) support for the Disease Advisor chat.

Contents:
  knowledge/      curated JSON knowledge base (one entry per classifier class + FAQ)
  chunker.py      split knowledge entries into retrieval chunks
  embeddings.py   Gemini embedding API client (documents and queries)
  create_index.py create the kb_chunks collection indexes and the Atlas Vector Search index
  ingest.py       embed chunks and upsert them into MongoDB (idempotent)
  validate_kb.py  static checks on the knowledge base files
"""
