"""Sentry error monitoring — enabled only when SENTRY_DSN is configured.

Privacy rules enforced by ``scrub_sentry_event`` (the ``before_send`` hook):
- send_default_pii is False (no IPs, cookies or user context attached).
- Authorization / Cookie headers and request bodies are removed.
- Keys that look like credentials or chat content (password, token, secret,
  api_key, message, messages, ...) are scrubbed from event data, extras and
  breadcrumb payloads at any depth.
- The raw reset token can never appear: it is only ever sent inside the
  forgot-password email URL, which is never logged or attached to events.
"""
import logging
import re

from app.config import settings

logger = logging.getLogger(__name__)

_SENSITIVE_KEY = re.compile(
    r"pass(word|wd)?|token|secret|api[_-]?key|authorization|cookie|"
    r"credential|message|messages|prompt|content|body",
    re.IGNORECASE,
)
_SENSITIVE_HEADER = re.compile(r"authorization|cookie|set-cookie|x-api-key", re.IGNORECASE)

_SCRUBBED = "[Filtered]"


def _scrub_value(value):
    if isinstance(value, dict):
        return {k: (_SCRUBBED if _SENSITIVE_KEY.search(str(k)) else _scrub_value(v))
                for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_scrub_value(v) for v in value]
    return value


def scrub_sentry_event(event, hint):
    """``before_send`` hook: strip credentials, bodies and chat text."""
    request = event.get("request")
    if isinstance(request, dict):
        headers = request.get("headers")
        if isinstance(headers, dict):
            request["headers"] = {
                k: (_SCRUBBED if _SENSITIVE_HEADER.search(str(k)) else v)
                for k, v in headers.items()
            }
        # Request bodies can contain passwords, chat messages and tokens.
        request.pop("data", None)
        request.pop("body", None)
        request.pop("cookies", None)

    for section in ("extra", "contexts", "tags"):
        if isinstance(event.get(section), dict):
            event[section] = _scrub_value(event[section])

    breadcrumbs = event.get("breadcrumbs")
    if isinstance(breadcrumbs, dict):
        for crumb in breadcrumbs.get("values") or []:
            if isinstance(crumb, dict):
                crumb["data"] = _scrub_value(crumb.get("data"))
                if "message" in crumb:
                    crumb["message"] = _SCRUBBED

    user = event.get("user")
    if isinstance(user, dict):
        # Never attach account identity beyond what Sentry needs for grouping.
        event["user"] = {"id": user.get("id")}

    return event


def init_sentry() -> bool:
    """Initialise the FastAPI integration when SENTRY_DSN is set.

    Returns True when monitoring is active. Never raises — a broken DSN must
    not take the API down.
    """
    dsn = (settings.SENTRY_DSN or "").strip()
    if not dsn:
        return False
    try:
        import sentry_sdk

        # sentry-sdk 3.x replaced send_default_pii with data_collection.
        # Everything that could carry PII or user content is off; the
        # before_send scrubber is the second line of defence.
        sentry_sdk.init(
            dsn=dsn,
            environment=settings.SENTRY_ENVIRONMENT or settings.ENV,
            traces_sample_rate=min(float(settings.SENTRY_TRACES_SAMPLE_RATE), 0.1),
            data_collection={
                "user_info": False,
                "cookies": {"mode": "off"},
                "http_headers": {"request": {"mode": "off"}},
                "http_bodies": [],
                "url_query_params": {"mode": "off"},
                "database_query_data": False,
                "queues": False,
                "stack_frame_variables": False,
                "frame_context_lines": 0,
                "gen_ai": {"inputs": False, "outputs": False},
            },
            before_send=scrub_sentry_event,
        )
        logger.info("Sentry error monitoring enabled (env=%s)", settings.ENV)
        return True
    except Exception:
        logger.warning("Sentry initialisation failed; continuing without it", exc_info=True)
        return False
