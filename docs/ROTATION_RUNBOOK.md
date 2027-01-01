# Secret Rotation Runbook

How to rotate each credential used by AgriScan 3D. All commands use
placeholders — substitute real values locally and never paste them into
chat, tickets, or commits.

Production reads secrets from the Modal secret `agriscan-secrets` (see
`modal_app.py`). After ANY rotation you must update that secret and redeploy.

## 0. Update the Modal secret (required after every rotation)

`modal secret create` with `--force` replaces the whole key set, so include
ALL keys every time — build the command from your local `backend/.env`
values plus the fixed production keys:

```bash
cd backend
modal secret create agriscan-secrets --force \
  MONGODB_URI="<mongo-uri>" \
  MONGODB_DB_NAME="<db-name>" \
  JWT_SECRET_KEY="<jwt-secret>" \
  JWT_ALGORITHM=HS256 \
  JWT_EXPIRE_MINUTES=30 \
  ALLOWED_ORIGINS='["https://<frontend>.vercel.app"]' \
  MAX_UPLOAD_SIZE=10485760 \
  ALLOWED_EXTENSIONS=jpg,jpeg,png,webp \
  LLM_PROVIDER=gemini \
  LLM_API_KEY="<llm-key>" \
  LLM_MODEL="<model>" \
  LLM_FALLBACK_MODEL="<fallback-models>" \
  SMTP_HOST=smtp.gmail.com \
  SMTP_PORT=587 \
  SMTP_USER="<gmail-address>" \
  SMTP_PASSWORD="<app-password>" \
  SMTP_FROM="AgriScan 3D <<gmail-address>>" \
  FRONTEND_BASE_URL="https://<frontend>.vercel.app" \
  RESET_TOKEN_TTL_MINUTES=30 \
  ENV=production \
  TRUSTED_PROXY_HOPS=0 \
  CHAT_RATE_LIMIT=10 \
  CHAT_MAX_MESSAGE_CHARS=1000
```

Then redeploy and verify (see step 5).

## 1. Gmail app password + SMTP_PASSWORD

1. Google Account → Security → 2-Step Verification → App passwords.
2. Create a new app password (e.g. `agriscan-smtp-2`); revoke the old one.
3. Update `SMTP_USER` / `SMTP_PASSWORD` / `SMTP_FROM` in `backend/.env`.
4. Update the Modal secret (step 0) and redeploy.
5. Verify: request a password reset on the live site and confirm the email
   arrives. Old password stops working immediately after revocation.

## 2. JWT secret (JWT_SECRET_KEY)

Generate a new >=32-char random secret:

```bash
python -c "import secrets; print(secrets.token_hex(32))"
```

1. Update `JWT_SECRET_KEY` in `backend/.env`.
2. Update the Modal secret (step 0) and redeploy.
3. **All users are logged out** — every access and refresh token becomes
   invalid. This is expected and self-heals on next login.
4. Verify: `GET /health` → 200; log in with an existing account → 200.

## 3. MongoDB user password + MONGODB_URI

1. MongoDB Atlas → Database Access → edit the app's database user →
   "Edit Password" → set a new strong password.
2. Update the connection string password inside `MONGODB_URI` in
   `backend/.env` (URL-encode special characters in the password).
3. Update the Modal secret (step 0) and redeploy.
4. Verify: `GET /health/full` → `"database": "connected"`; log in and load
   prediction history.

## 4. LLM_API_KEY

1. Google AI Studio → API keys → create a new key (or rotate the existing
   one); restrict it to the Generative Language API if the console offers it.
2. Update `LLM_API_KEY` in `backend/.env`.
3. Update the Modal secret (step 0) and redeploy.
4. Verify: ask the Disease Advisor a question → 200 with an answer; check
   the Modal logs for quota/auth errors.

## 5. Verification checklist (after any rotation + deploy)

- [ ] `curl https://<modal-app-url>/health` → `200 {"status":"ok"}`
- [ ] `curl https://<modal-app-url>/health/ready` → `200` with
      `"database":"connected"` and `"model":"loaded"`
- [ ] Login with an existing account → 200 + tokens
- [ ] Disease Advisor chat → 200 with a sourced answer
- [ ] Forgot-password → generic 200; reset email arrives; reset works
- [ ] No secrets appear in `modal app logs` output

## Rollback

Modal keeps previous deployments: `modal app history agriscan-api` lists
deployments; `modal deploy` of the previous commit or re-running the old
deployment restores it. Secrets are versioned — if a rotated credential was
wrong, fix the value and re-run step 0 rather than rolling back code.
