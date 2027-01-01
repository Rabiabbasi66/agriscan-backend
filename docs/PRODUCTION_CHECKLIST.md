# Production Checklist — Backend (FastAPI on Modal)

Status legend: ✅ done in code · 🔧 manual step required · ↩️ rollback note

## Deploy & runtime

- ✅ `/health` liveness probe (no DB dependency)
- ✅ `/health/ready` readiness probe — 503 until MongoDB ping + YOLO model loaded
- ✅ `MODAL_MIN_CONTAINERS` env controls warm containers (default 0 = scale
      to zero; `MODAL_MIN_CONTAINERS=1 modal deploy modal_app.py` keeps one
      warm — costs continuous CPU/memory billing, see `modal_app.py`)
- ✅ Structured request logs: request id, method, path, status, duration —
      no PII (no emails, tokens, bodies, chat text); `X-Request-ID` response
      header for support correlation
- ✅ Security headers middleware on every response incl. errors
- ✅ Upload size + extension limits, body-size guard with CORS-safe 413
- ✅ Rate limits: login, register, refresh, forgot/reset password (per IP +
      per email), chat (per user) — in-memory sliding window, single-worker
      assumption documented in `app/utils/ratelimit.py`
- ✅ Auth: JWT access + rotating refresh tokens (SHA-256 hashed, replay
      revocation), `token_version` invalidation, bcrypt password hashing
- ✅ Password reset: hashed single-use tokens, TTL index, generic responses
- 🔧 Set `SENTRY_DSN` (+ optional `SENTRY_ENVIRONMENT`,
      `SENTRY_TRACES_SAMPLE_RATE` ≤ 0.1) in the Modal secret to enable error
      monitoring — disabled by default
- 🔧 CI: `.github/workflows/ci.yml` runs pytest + gitleaks on every PR/push
- 🔧 Dependabot enabled for pip + github-actions (weekly)

## Data & secrets

- 🔧 All secrets live in Modal secret `agriscan-secrets` — rotation steps in
      `docs/ROTATION_RUNBOOK.md`
- 🔧 Atlas hardening per `docs/ATLAS_CHECKLIST.md` (DB user scope, network
      access trade-offs, backups, manual export)
- ✅ No secrets in repo — `.env` gitignored, gitleaks CI gate on new commits

## Observability & docs

- ✅ `docs/ROTATION_RUNBOOK.md`, `docs/ATLAS_CHECKLIST.md`,
      `docs/DOMAIN_NOTES.md`, `AUTH_SETUP.md`
- ✅ `SECURITY.md` at repo root

## Rollback

- Code: `modal app history agriscan-api` → redeploy previous version, or
  `git revert` the merge commit and `modal deploy modal_app.py`.
- Secrets: re-run `modal secret create agriscan-secrets --force ...` with the
  previous values (kept in your password manager — never in the repo).
- DB: Atlas backups per `docs/ATLAS_CHECKLIST.md`; schema changes here are
  additive (new collections/indexes only) so old code tolerates them.
