"""Outbound email via SMTP (STARTTLS on port 587 by default).

Security notes:
- Never log the message body, reset tokens or passwords — only generic
  status lines. Callers must not pass secrets into log calls either.
- Sending is synchronous (smtplib); FastAPI runs it in a background task /
  threadpool so request latency is unaffected.
- When SMTP is not fully configured the sender is a no-op that logs ONE
  generic warning per call — the forgot-password endpoint still returns its
  generic 200 so behaviour does not leak configuration state.
"""
import logging
import smtplib
import ssl
from email.message import EmailMessage

from app.config import settings

logger = logging.getLogger(__name__)

SMTP_TIMEOUT_SECONDS = 15


def _smtp_configured() -> bool:
    return bool(settings.SMTP_USER and settings.SMTP_PASSWORD)


def _smtp_from() -> str:
    return settings.SMTP_FROM or settings.SMTP_USER


def send_password_reset_email(to_email: str, reset_url: str) -> bool:
    """Send the plain-text password-reset email. Returns True on success.

    The caller is responsible for scheduling this off the request path
    (BackgroundTasks / threadpool). Never raises for missing config — it
    logs a single generic warning instead.
    """
    if not _smtp_configured():
        logger.warning("SMTP is not configured; password reset email not sent")
        return False

    minutes = settings.RESET_TOKEN_TTL_MINUTES
    msg = EmailMessage()
    msg["From"] = _smtp_from()
    msg["To"] = to_email
    msg["Subject"] = "AgriScan 3D — Reset your password"
    msg.set_content(
        "Hello,\n\n"
        "We received a request to reset your AgriScan 3D password.\n"
        "Open this link to choose a new password:\n\n"
        f"{reset_url}\n\n"
        f"This link expires in {minutes} minutes and can be used once.\n\n"
        "If you did not ask for this, ignore this email — your password "
        "will stay unchanged.\n\n"
        "— AgriScan 3D"
    )

    try:
        context = ssl.create_default_context()
        with smtplib.SMTP(settings.SMTP_HOST, settings.SMTP_PORT, timeout=SMTP_TIMEOUT_SECONDS) as server:
            server.ehlo()
            server.starttls(context=context)
            server.ehlo()
            server.login(settings.SMTP_USER, settings.SMTP_PASSWORD)
            server.send_message(msg)
        return True
    except Exception as exc:
        # Log the exception TYPE only — SMTP errors can embed the envelope
        # or credentials in their message, so keep it generic.
        logger.warning("Password reset email could not be sent: %s", type(exc).__name__)
        return False
