# Auth Setup — Password Reset (SMTP email)

AgriScan 3D supports "Forgot password" / "Reset password" flows:

- `POST /api/v1/auth/forgot-password` — always returns the same generic `200`
  (`If this email is registered, a reset link has been sent`) whether or not
  the email exists. Emails a single-use reset link that expires after
  `RESET_TOKEN_TTL_MINUTES` (default 30).
- `POST /api/v1/auth/reset-password` — validates the token (SHA-256 hash
  stored in MongoDB `password_resets`, TTL index, `used` flag), enforces the
  same password rules as registration, bumps `token_version` and revokes all
  refresh-token chains — identical to `change-password`.

Only the SHA-256 hash of the emailed token is stored; the raw token exists
only in the email link. A new forgot-password request invalidates all earlier
unused tokens for that account.

## Environment variables (names only — never commit values)

| Variable | Purpose | Default |
|---|---|---|
| `SMTP_HOST` | SMTP server hostname | `smtp.gmail.com` |
| `SMTP_PORT` | SMTP port (587 = STARTTLS) | `587` |
| `SMTP_USER` | SMTP login (full Gmail address) | — |
| `SMTP_PASSWORD` | SMTP password / app password | — |
| `SMTP_FROM` | `From:` header; falls back to `SMTP_USER` | — |
| `FRONTEND_BASE_URL` | Base URL used to build `/reset-password?token=…` links | `http://localhost:3000` |
| `RESET_TOKEN_TTL_MINUTES` | Reset link lifetime | `30` |
| `FORGOT_PASSWORD_RATE_LIMIT` | Max forgot-password requests per IP per window | `10` |
| `FORGOT_PASSWORD_EMAIL_LIMIT` | Max forgot-password requests per email per window | `3` |
| `RESET_PASSWORD_RATE_LIMIT` | Max reset-password attempts per IP per window | `10` |
| `PASSWORD_RESET_WINDOW_SECONDS` | Rate-limit window for all of the above | `3600` |

If `SMTP_USER`/`SMTP_PASSWORD` are unset the sender is a no-op: one generic
warning is logged (never the token or email body) and forgot-password still
returns the same `200`.

## Creating a Gmail App Password (recommended for `smtp.gmail.com`)

Gmail no longer accepts the account password for SMTP. Use an App Password:

1. Enable 2-Step Verification on the Google account.
2. Go to <https://myaccount.google.com/apppasswords> (Google Account →
   Security → 2-Step Verification → App passwords).
3. Create an app password named e.g. `agriscan-smtp` — Google shows a
   16-character password once.
4. Set `SMTP_USER` = the Gmail address and `SMTP_PASSWORD` = the 16-char app
   password (no spaces needed).
5. For a dedicated sender, create a separate Gmail account for the app rather
   than using a personal one.

## Modal secrets

The backend runs on Modal and reads settings from secrets. Set the new vars
(the existing `SMTP_HOST`/`SMTP_PORT`/`SMTP_USER`/`SMTP_PASSWORD` may already
be there):

```bash
cd backend
modal secret create agriscan-secrets \
  SMTP_USER=you@gmail.com \
  SMTP_PASSWORD=<16-char-app-password> \
  SMTP_FROM="AgriScan 3D <you@gmail.com>" \
  FRONTEND_BASE_URL=https://<your-frontend>.vercel.app \
  RESET_TOKEN_TTL_MINUTES=30
```

If the secret already exists, update it instead (e.g. `modal secret create`
with the same name overwrites, or use the Modal dashboard → Secrets).

## Deploy order

1. **Backend first** — deploy the API (`modal deploy modal_app.py`) so
   `/api/v1/auth/forgot-password` and `/api/v1/auth/reset-password` exist
   before the frontend starts linking to them.
2. Set/verify the Modal secrets above, then confirm `GET /health` returns 200.
3. **Frontend second** — deploy the Vercel build. It adds the
   `/forgot-password` and `/reset-password` pages (SPA rewrite already in
   `vercel.json`).
4. Manual smoke test: request a reset for a real account, open the emailed
   link, set a new password, confirm old sessions are signed out and login
   works with the new password only.
