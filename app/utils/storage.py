from pathlib import Path
import re
import uuid

UPLOAD_DIR = Path("test_images")

UPLOAD_DIR.mkdir(exist_ok=True)


def sanitize_filename(filename: str, max_length: int = 100) -> str:
    """Return a safe base filename with no path separators or control chars."""
    raw = (filename or "").replace("\x00", "")
    # Treat both / and \ as separators, even on POSIX.
    name = raw.replace("\\", "/").rsplit("/", 1)[-1]
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    name = re.sub(r"_+", "_", name)
    name = name.strip("._") or "upload"

    if len(name) > max_length:
        stem, dot, ext = name.rpartition(".")
        if dot and 0 < len(ext) <= 10:
            name = f"{stem[:max_length - len(ext) - 1]}.{ext}"
        else:
            name = name[:max_length]
    return name


def upload_file_to_s3(content: bytes, filename: str, folder: str = ""):
    safe_name = sanitize_filename(filename)
    file_name = f"{uuid.uuid4()}_{safe_name}"

    folder_path = (UPLOAD_DIR / folder).resolve()
    folder_path.mkdir(parents=True, exist_ok=True)
    file_path = (folder_path / file_name).resolve()
    if folder_path not in file_path.parents:
        raise ValueError("Invalid upload path")

    with open(file_path, "wb") as f:
        f.write(content)

    return str(file_path)
