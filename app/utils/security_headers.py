"""Security response headers, including the dev API documentation exception."""

# Strict policy for API and other non-documentation responses.
SECURITY_HEADERS = {
    "X-Content-Type-Options": "nosniff",
    "X-Frame-Options": "DENY",
    "Referrer-Policy": "strict-origin-when-cross-origin",
    "Permissions-Policy": "geolocation=(), microphone=(), camera=()",
    "Strict-Transport-Security": "max-age=63072000; includeSubDomains",
    "Content-Security-Policy": (
        "default-src 'none'; frame-ancestors 'none'; base-uri 'none'; "
        "form-action 'none'"
    ),
}

# Swagger UI and ReDoc load scripts, styles and fonts from CDNs and use
# inline bootstrap scripts. This policy keeps /docs usable in development.
_DOCS_CSP = (
    "default-src 'self'; "
    "script-src 'self' https://cdn.jsdelivr.net 'unsafe-inline'; "
    "style-src 'self' https://cdn.jsdelivr.net https://fonts.googleapis.com "
    "'unsafe-inline'; "
    "img-src 'self' data: https://fastapi.tiangolo.com https://cdn.jsdelivr.net; "
    "font-src 'self' https://cdn.jsdelivr.net https://fonts.gstatic.com data:; "
    "connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; "
    "form-action 'self'"
)


def is_docs_path(path: str) -> bool:
    return path in {"/docs", "/redoc"} or path.startswith(
        ("/docs/", "/redoc/")
    )


def security_headers_for_path(path: str) -> dict[str, str]:
    headers = dict(SECURITY_HEADERS)
    if is_docs_path(path):
        headers["Content-Security-Policy"] = _DOCS_CSP
    return headers
