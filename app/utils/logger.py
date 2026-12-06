import logging
import sys
from pathlib import Path


def setup_logging(log_level: str = "INFO") -> None:
    # Emoji/non-ASCII log messages crash on cp1252 Windows consoles.
    # Reconfigure std streams to UTF-8 with replacement so logging never raises.
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError, OSError):
            pass

    # Resolve logs/ relative to the backend package, not the shell CWD.
    log_dir = Path(__file__).resolve().parents[2] / "logs"
    log_dir.mkdir(exist_ok=True)

    fmt = "%(asctime)s | %(levelname)-8s | %(name)s:%(lineno)d | %(message)s"
    date_fmt = "%Y-%m-%d %H:%M:%S"

    logging.basicConfig(
        level=getattr(logging, log_level.upper(), logging.INFO),
        format=fmt,
        datefmt=date_fmt,
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler(log_dir / "agriscan.log", encoding="utf-8"),
        ],
    )

    # Quiet noisy libs
    for lib in ("motor", "pymongo", "urllib3", "botocore", "boto3", "s3transfer"):
        logging.getLogger(lib).setLevel(logging.WARNING)
