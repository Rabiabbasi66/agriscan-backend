"""Split the RAG knowledge base into retrieval chunks.

Each knowledge entry (a disease page, a healthy-crop care page, or an app FAQ)
becomes one or more chunks. A chunk carries:

  chunk_id       stable id: "<entry id>#<n>"
  entry_id       id of the knowledge entry
  source_file    JSON file the entry came from
  title          entry title
  crop           crop label (None for app FAQ)
  class_name     classifier class name (None for app FAQ)
  category       fungal | oomycete | bacterial | viral | pest | healthy | app
  section        overview | symptoms | management | care | faq
  text           heading line + body text handed to the embedding model and LLM
  tokens         rough token estimate (characters / 4)
  sources        list of {title, publisher, url}

Chunks target at most MAX_CHUNK_TOKENS tokens (~500). Short entries stay as one
chunk; long entries are split on section and list-item boundaries.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

RAG_DIR = Path(__file__).resolve().parent
KB_DIR = RAG_DIR / "knowledge"

# ~500 tokens is about 2000 characters of English text.
MAX_CHUNK_TOKENS = 500
CHARS_PER_TOKEN = 4

CATEGORY_LABELS = {
    "fungal": "Fungal disease",
    "oomycete": "Oomycete disease",
    "bacterial": "Bacterial disease",
    "viral": "Viral disease",
    "pest": "Arthropod pest",
    "healthy": "Healthy plant",
    "app": "AgriScan app",
}

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def estimate_tokens(text: str) -> int:
    return max(1, (len(text) + CHARS_PER_TOKEN - 1) // CHARS_PER_TOKEN)


def load_entries(kb_dir: Path = KB_DIR) -> list[tuple[str, dict]]:
    """Return (source_file, entry) pairs from every JSON file in kb_dir."""
    entries: list[tuple[str, dict]] = []
    for path in sorted(Path(kb_dir).glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = [data]
        for entry in data:
            entries.append((path.name, entry))
    return entries


def _header_line(entry: dict) -> str:
    parts = [str(entry.get("title", "")).strip()]
    meta = []
    crop = entry.get("crop")
    if crop:
        meta.append(f"Crop: {crop}")
    label = CATEGORY_LABELS.get(entry.get("category") or "")
    if label:
        meta.append(label)
    agent = entry.get("agent")
    if agent:
        meta.append(f"Causal agent: {agent}")
    if meta:
        parts.append(" | ".join(meta))
    return ". ".join(p for p in parts if p)


def _split_long_text(text: str, max_tokens: int) -> list[str]:
    """Split a long paragraph into sentence groups that fit max_tokens."""
    if estimate_tokens(text) <= max_tokens:
        return [text]
    parts: list[str] = []
    current = ""
    for sentence in _SENTENCE_SPLIT.split(text):
        candidate = f"{current} {sentence}".strip()
        if current and estimate_tokens(candidate) > max_tokens:
            parts.append(current)
            current = sentence
        else:
            current = candidate
    if current:
        parts.append(current)
    return parts or [text]


def _split_list_block(label: str, items: list[str], max_tokens: int) -> list[str]:
    """Split a bulleted list block into pieces that fit max_tokens."""
    lines = [f"- {str(item).strip()}" for item in items if str(item).strip()]
    if not lines:
        return []
    pieces: list[str] = []
    current: list[str] = []
    for line in lines:
        candidate = "\n".join(current + [line])
        if current and estimate_tokens(candidate) > max_tokens:
            pieces.append(f"{label}:\n" + "\n".join(current))
            current = [line]
        else:
            current.append(line)
    if current:
        pieces.append(f"{label}:\n" + "\n".join(current))
    return pieces


def _entry_blocks(entry: dict, max_tokens: int) -> list[tuple[str, list[str]]]:
    """Return [(section, [text piece, ...]), ...] for one entry."""
    blocks: list[tuple[str, list[str]]] = []

    overview = (entry.get("overview") or "").strip()
    body = (entry.get("body") or "").strip()
    if overview:
        blocks.append(("overview", _split_long_text(overview, max_tokens)))
    if body:
        blocks.append(("faq", _split_long_text(body, max_tokens)))

    symptoms = entry.get("symptoms") or []
    if symptoms:
        blocks.append(("symptoms", _split_list_block("Symptoms", symptoms, max_tokens)))

    management = entry.get("management") or []
    if management:
        blocks.append(("management", _split_list_block("Management", management, max_tokens)))

    care = entry.get("care") or []
    if care:
        blocks.append(("care", _split_list_block("Care", care, max_tokens)))

    return blocks


def chunk_entry(entry: dict, source_file: str) -> list[dict]:
    entry_id = str(entry.get("id", "")).strip()
    if not entry_id:
        raise ValueError(f"entry without id in {source_file}")

    header = _header_line(entry)
    header_tokens = estimate_tokens(header) + 2  # blank line after header
    budget = max(80, MAX_CHUNK_TOKENS - header_tokens)

    pieces: list[tuple[str, str]] = []
    for section, texts in _entry_blocks(entry, budget):
        for text in texts:
            pieces.append((section, text))

    if not pieces:
        return []

    chunks: list[dict] = []
    current: list[tuple[str, str]] = []
    current_tokens = 0
    for section, text in pieces:
        piece_tokens = estimate_tokens(text)
        if current and current_tokens + piece_tokens > budget:
            chunks.append(_make_chunk(entry, source_file, entry_id, header, current, len(chunks)))
            current = []
            current_tokens = 0
        current.append((section, text))
        current_tokens += piece_tokens
    if current:
        chunks.append(_make_chunk(entry, source_file, entry_id, header, current, len(chunks)))
    return chunks


def _make_chunk(entry, source_file, entry_id, header, pieces, index) -> dict:
    body = "\n\n".join(text for _, text in pieces)
    text = f"{header}\n\n{body}"
    # A chunk that mixes sections is labelled by its first section.
    section = pieces[0][0]
    return {
        "chunk_id": f"{entry_id}#{index}",
        "entry_id": entry_id,
        "source_file": source_file,
        "title": entry.get("title", ""),
        "crop": entry.get("crop"),
        "class_name": entry.get("class_name"),
        "category": entry.get("category"),
        "section": section,
        "text": text,
        "tokens": estimate_tokens(text),
        "sources": entry.get("sources") or [],
    }


def build_chunks(kb_dir: Path = KB_DIR) -> list[dict]:
    """Chunk every knowledge entry in kb_dir."""
    chunks: list[dict] = []
    for source_file, entry in load_entries(kb_dir):
        chunks.extend(chunk_entry(entry, source_file))
    return chunks
