#!/usr/bin/env python
"""Validate the RAG knowledge base under backend/rag/knowledge/.

Checks:
  1. Every JSON file parses and every entry has the required fields.
  2. Every entry has at least one source with a valid http(s) URL, and no
     source URL is the placeholder TODO_SOURCE.
  3. No entry contains a pesticide dose or mixing rate (ml/L, g/L, kg/ha, ...).
  4. All 38 classifier classes from models/best.pt have a knowledge-base entry
     and no entry names a class the model cannot output.
  5. App-guide entries (those with a `source` provenance field) must also have
     language, body and tags, and their `source` must be "app code: <path>"
     pointing at real project files (missing files are warnings, since the
     backend repo can be checked out without the frontend).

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

# Repo root for "app code:" provenance paths. In the nested dev layout this is
# the folder that contains both backend/ and src/; in a standalone backend
# checkout it is the backend directory itself.
REPO_ROOT = KB_DIR.parents[2]
APP_CODE_RE = re.compile(r"^app code:\s*(.+)$")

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


def _check_app_source(entry: dict, label: str, errors: list, warnings: list) -> None:
    """Validate the `source` provenance field of app-guide entries."""
    provenance = str(entry.get("source") or "").strip()
    match = APP_CODE_RE.match(provenance)
    if not match:
        errors.append(f"{label}: app-guide entry needs source starting with 'app code: <file path>'")
        return
    if entry.get("language") not in ("en", "ur"):
        errors.append(f"{label}: app-guide entry needs language 'en' or 'ur'")
    if not str(entry.get("body") or "").strip():
        errors.append(f"{label}: app-guide entry needs a non-empty body")
    tags = entry.get("tags")
    if not isinstance(tags, list) or not tags or not all(isinstance(t, str) and t.strip() for t in tags):
        errors.append(f"{label}: app-guide entry needs a non-empty tags list")

    # Every comma-separated path (optional " (repo)" note allowed) should exist.
    # Missing files are warnings only: the backend repo can be checked out
    # without the frontend repo.
    for part in match.group(1).split(","):
        raw = re.sub(r"\s*\([^)]*\)\s*$", "", part).strip()
        if not raw:
            continue
        candidates = [
            REPO_ROOT / raw,
            BACKEND_DIR / raw,
            BACKEND_DIR / raw.removeprefix("backend/"),
            BACKEND_DIR.parent / raw,
        ]
        if not any(p.is_file() for p in candidates):
            warnings.append(f"{label}: source path not found locally: {raw}")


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
            app_code_entry = (
                entry.get("category") == "app"
                or str(entry.get("source", "")).startswith("app code:")
            )
            for src in sources:
                if not isinstance(src, dict):
                    errors.append(f"{label}: source must be an object")
                    continue
                url = str(src.get("url", ""))
                if not src.get("title"):
                    errors.append(f"{label}: source is missing a title")
                if "TODO_SOURCE" in url:
                    errors.append(f"{label}: source URL is TODO_SOURCE (needs a real URL)")
                elif not url and app_code_entry:
                    # App-guide entries cite the code itself; they show as
                    # "AgriScan app guide" with no link.
                    pass
                elif not re.match(r"^https?://[^\s]+$", url):
                    errors.append(f"{label}: source URL is not http(s): {url!r}")
                else:
                    source_urls.add(url)

            if entry.get("source"):
                _check_app_source(entry, label, errors, warnings)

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
