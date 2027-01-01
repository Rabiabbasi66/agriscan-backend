# MongoDB Atlas Checklist

AgriScan 3D stores users, refresh tokens, predictions, farms, uploads and
RAG chunks in a single Atlas cluster (`<cluster>.mongodb.net`).

## Database user (Database Access)

- [ ] The app connects with a **dedicated database user** (not the Atlas
      admin user).
- [ ] Role is **`readWrite` on the `agriscan` database only** — not
      `atlasAdmin`, not `readWriteAnyDatabase`. In Atlas: Database Access →
      user → Roles → Specific Privilege → `readWrite` + database
      `agriscan`.
- [ ] Password is long and random (>=20 chars, generated — never reused).
- [ ] SCRAM-SHA-256 auth (default) — do not downgrade.
- [ ] No additional users exist beyond the app user and any break-glass
      admin you personally control.

## Network Access

Modal containers have **dynamic outbound IPs** — there is no stable IP list
to allowlist. Options, in order of preference:

1. **`0.0.0.0/0` (allow from anywhere)** — what we currently rely on.
   Trade-off: the cluster is reachable from the whole internet, so the
   password + TLS + SCRAM are the only barriers. Acceptable for a student/
   portfolio project on the free/shared tier; tighten before real users.
2. **Modal static IPs / proxy** — Modal offers static IPs on some plans;
   if enabled, allowlist only those `/32`s.
3. **Self-hosted tunnel (Tailscale/Cloudflare Tunnel)** — route DB traffic
   through a tunnel and allowlist the tunnel egress IP.
4. **Private endpoint** — Atlas supports AWS PrivateLink; requires the app
   to run inside the same cloud account/VPC — not available on Modal.

If you ever move the backend to a VPS with a fixed IP, replace `0.0.0.0/0`
with that single `/32` immediately.

## Backups

Free/Shared tier: Atlas keeps **6-hour snapshot backups** automatically —
verify under Cluster → Backup. There is no point-in-time restore on shared
tiers.

Paid tiers (dedicated M10+): continuous backups + point-in-time restore —
enable and test a restore once.

## Manual export (works on any tier)

Install [MongoDB Database Tools](https://www.mongodb.com/docs/database-tools/)
(`mongodump`, `mongoexport`), then with your connection string:

```bash
# Full logical dump of one database
mongodump --uri="<MONGODB_URI>" --db=agriscan --out=./backup-$(date +%F)

# Single collection as JSON Lines (e.g. predictions only)
mongoexport --uri="<MONGODB_URI>" --collection=predictions \
  --type=jsonLines --out=predictions-$(date +%F).jsonl

# Restore (overwrite — destructive, confirm first)
mongorestore --uri="<MONGODB_URI>" --db=agriscan ./backup-<date>/agriscan
```

Store dumps outside the repo and encrypt them — they contain user emails and
password hashes. Schedule `mongodump` weekly via cron/CI if you rely on it.

## Vector index note

`kb_chunks` uses an Atlas Vector Search index (`vector_index`, see
`rag/create_index.py`). `mongodump` does **not** export search indexes —
after a restore, recreate it with `python rag/create_index.py` (see
`RAG_SETUP.md`).
