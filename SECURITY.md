# Security Policy

## Reporting a vulnerability

Please report security issues privately — do **not** open a public issue.

- Email: **security@agriscan.example** *(placeholder — replace with a real
  monitored address before sharing this repo publicly)*
- Or use GitHub's private vulnerability reporting: repo → Security →
  "Report a vulnerability".

Include: affected endpoint/component, reproduction steps, and impact.
We aim to acknowledge within 72 hours.

## Secrets

- **Secrets are never committed.** `.env` is gitignored; only variable
  *names* appear in `.env.example` and docs.
- Production secrets live in the Modal secret `agriscan-secrets` — see
  `docs/ROTATION_RUNBOOK.md` for rotation.
- If you believe a secret leaked (commit, log, chat), rotate it immediately
  per the runbook — do not just delete the commit.
- CI runs gitleaks on every PR/push to catch newly introduced secrets.
