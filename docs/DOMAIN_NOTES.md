# Custom Domain Notes

Docs only — attaching the domain itself is a manual step. This file lists
what to change once DNS is pointed.

## Frontend (Vercel)

1. Vercel dashboard → project → Settings → Domains → add e.g.
   `app.agriscan.example`.
2. Add the DNS records Vercel shows (usually an `A` record to
   `76.76.21.21` or a `CNAME` to `cname.vercel-dns.com`).
3. Vercel provisions the TLS certificate automatically.
4. Update backend config that references the old URL:
   - `FRONTEND_BASE_URL` in `backend/.env` **and** the Modal secret —
     password-reset emails build links from it.
   - `ALLOWED_ORIGINS` — add the new origin (keep the Vercel one during
     transition).
   - `.env.example` / docs if they mention the URL.
5. Keep `vercel.json` rewrites/headers unchanged — they apply to all
   domains on the project.

## Backend (Modal)

1. Modal dashboard → app `agriscan-api` → Settings → add a custom domain
   (e.g. `api.agriscan.example`). Modal shows the DNS record to create.
2. Update everywhere the API URL is referenced:
   - Frontend: `VITE_API_BASE_URL` env var (Vercel project env) → redeploy
     frontend.
   - `ALLOWED_ORIGINS` / CORS settings if the API origin appears there.
3. Update `FRONTEND_BASE_URL` stays the *frontend* URL — do not confuse the
   two.

## Sentry (when enabled)

- Sentry project → Security & Privacy → "Allowed domains" / CSP settings:
  add the new frontend origin so browser events from it are accepted.
- The DSN itself does not change with a domain move.

## After cutover

- Verify: `/health` on the new API domain, login + forgot-password email
  link points at the new frontend domain, Vercel deploy preview still works.
- Keep the old `*.vercel.app` / `*.modal.run` URLs working for a transition
  period (they remain valid unless you remove them), then decide whether to
  keep them as aliases.
