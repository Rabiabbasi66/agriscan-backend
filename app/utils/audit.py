"""Security audit events.

Messages go to the normal application logger, which writes to stdout so
Modal captures them. Passwords and tokens are never accepted as fields.
"""
import logging

logger = logging.getLogger("agriscan.audit")

_FORBIDDEN_FIELDS = {
    "password",
    "new_password",
    "old_password",
    "hashed_password",
    "token",
    "access_token",
    "refresh_token",
    "authorization",
    "jwt",
}


def log_audit(event: str, **fields) -> None:
    safe = []
    for key in sorted(fields):
        value = fields[key]
        if key.lower() in _FORBIDDEN_FIELDS or value is None:
            continue
        # repr() escapes newlines so one event stays on one log line.
        safe.append(f"{key}={value!r}")
    suffix = " " + " ".join(safe) if safe else ""
    logger.info("audit event=%s%s", event, suffix)
