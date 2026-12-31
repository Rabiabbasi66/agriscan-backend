#!/usr/bin/env python
"""Validate the RAG knowledge base under backend/rag/knowledge/.

Checks:
  1. Every JSON file parses and every entry has the required fields.
  2. Every entry has at least one source with a valid http(s) URL, and no
     source URL is the placeholder TODO_SOURCE.
  3. No entry contains a pesticide dose or mixing rate (ml/L, g/L, kg/ha, ...).
  4. All 38 classifier classes from models/best.pt have a knowledge-base entry
     and no entry names a class the model cannot output.

Run from backend/:
    python rag/validate_kb.py
Exit code 0 = pass, 1 = validation errors.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

RAG_DIR = Path(__file__).resolve().parent
KB_DIR = RAG_DIR / "knowledge"
BACKEND_DIR = RAG_DIR.parent
MODEL_PATH = BACKEND_DIR / "models" / "best.pt"

REQUIRED_FIELDS = ("id", "title", "category", "sources")

# Dose / mixing-rate patterns. The advisor must never give a product rate;
# it must say "follow the product label and ask a local agriculture officer".
DOSE_PATTERNS = [
    re.compile(
        r"(?i)\b\d+(?:\.\d+)?\s*(?:ml|millilit(?:er|re)s?|l|lit(?:er|re)s?|g|grams?|kg|kilograms?|oz|ounces?|tbsp|tbsp\.|tsp|cups?)\s*"
        r"(?:/|per|in|to)\s*(?:l|lit(?:er|re)s?|gallon|gal|ha|hectares?|acres?|\d+\s*(?:l|lit(?:er|re)s?|gallon|gal))\b"
    ),
    re.compile(r"(?i)\b(?:ml|millilit(?:er|re)s?|g|grams?|kg|kilograms?|oz|ounces?)\s*/\s*(?:l|lit(?:er|re)s?|ha|hectares?|acres?|gallon|gal)\b"),
    re.compile(r"(?i)\b(?:parts\s+per\s+(?:million|billion)|ppm)\b"),
    re.compile(r"(?i)\b(?:tablespoons?|teaspoons?|tbsp|tsp)\s+(?:of\s+\w+\s+)?per\s+(?:gallon|lit(?:er|re))\b"),
    re.compile(r"(?i)\b(?:mix|dilute|apply)\s+\d+(?:\.\d+)?\s*(?:ml|g|kg|oz)\b"),
]


def _text(entry: dict) -> str:
    parts = []
    for key in ("title", "overview", "body", "agent"):
        value = entry.get(key)
        if isinstance(value, str):
            parts.append(value)
    for key in ("symptoms", "management", "care"):
        value = entry.get(key)
        if isinstance(value, list):
            parts.extend(str(item) for item in value)
    return "\n".join(parts)


def _model_classes() -> list[str] | None:
    """Class names from the checkpoint, or None when it cannot be read."""
    if not MODEL_PATH.is_file():
        return None
    try:
        from ultralytics import YOLO

        model = YOLO(str(MODEL_PATH))
        names = model.names
        if isinstance(names, dict):
            return [str(names[k]) for k in sorted(names, key=lambda k: int(k))]
        return [str(n) for n in names]
    except Exception as exc:  # pragma: no cover - depends on local install
        print(f"WARN: could not read classes from {MODEL_PATH}: {exc}")
        return None


def validate() -> int:
    errors: list[str] = []
    warnings: list[str] = []

    if not KB_DIR.is_dir():
        print(f"FAIL: knowledge directory not found: {KB_DIR}")
        return 1

    files = sorted(KB_DIR.glob("*.json"))
    if not files:
        print(f"FAIL: no JSON files in {KB_DIR}")
        return 1

    seen_ids: dict[str, str] = {}
    class_names: set[str] = set()
    source_urls: set[str] = set()
    entry_count = 0

    for path in files:
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            errors.append(f"{path.name}: invalid JSON: {exc}")
            continue
        if isinstance(data, dict):
            data = [data]
        if not isinstance(data, list):
            errors.append(f"{path.name}: top level must be a list of entries")
            continue

        for entry in data:
            entry_count += 1
            if not isinstance(entry, dict):
                errors.append(f"{path.name}: entry is not an object")
                continue
            eid = entry.get("id", "<no id>")
            label = f"{path.name}:{eid}"

            for field in REQUIRED_FIELDS:
                if not entry.get(field):
                    errors.append(f"{label}: missing required field '{field}'")

            if eid in seen_ids:
                errors.append(f"{label}: duplicate id (also in {seen_ids[eid]})")
            else:
                seen_ids[eid] = path.name

            sources = entry.get("sources") or []
            if not isinstance(sources, list) or not sources:
                errors.append(f"{label}: needs at least one source")
            for src in sources:
                if not isinstance(src, dict):
                    errors.append(f"{label}: source must be an object")
                    continue
                url = str(src.get("url", ""))
                if not src.get("title"):
                    errors.append(f"{label}: source is missing a title")
                if "TODO_SOURCE" in url:
                    errors.append(f"{label}: source URL is TODO_SOURCE (needs a real URL)")
                elif not re.match(r"^https?://[^\s]+$", url):
                    errors.append(f"{label}: source URL is not http(s): {url!r}")
                else:
                    source_urls.add(url)

            cls = entry.get("class_name")
            if cls:
                class_names.add(cls)
                if "___" not in cls:
                    errors.append(f"{label}: class_name is not a checkpoint class: {cls}")
                crop = entry.get("crop")
                if not crop:
                    errors.append(f"{label}: crop is required when class_name is set")

            text = _text(entry)
            for pattern in DOSE_PATTERNS:
                match = pattern.search(text)
                if match:
                    errors.append(
                        f"{label}: looks like a dose or mixing rate: {match.group(0)!r}"
                    )
                    break

    expected = _model_classes()
    if expected is None:
        warnings.append("model class list unavailable; skipped coverage check")
    else:
        missing = [c for c in expected if c not in class_names]
        extra = [c for c in class_names if c not in expected]
        if missing:
            errors.append(f"classes with no knowledge-base entry: {missing}")
        if extra:
            errors.append(f"knowledge-base entries for unknown classes: {extra}")

    print(f"Files: {len(files)}  Entries: {entry_count}  Classes covered: {len(class_names)}")
    if expected is not None:
        print(f"Model classes: {len(expected)}")
    print(f"Distinct source URLs: {len(source_urls)}")
    for warning in warnings:
        print(f"WARN: {warning}")
    if errors:
        print(f"\nFAIL: {len(errors)} error(s)")
        for err in errors:
            print(f"  - {err}")
        return 1
    print("\nOK: knowledge base is valid")
    return 0


if __name__ == "__main__":
    sys.exit(validate())
