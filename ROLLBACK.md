# Backend deploy rollback

Current deploy: `main` at `d5337919` (security audit fixes).
Previous working commit: `72e340ee`.

Run these commands from the `backend` folder.

## Roll back

```bash
git checkout 72e340ee
modal deploy modal_app.py
git checkout main
```

`modal deploy` builds the code from the checked-out commit.
Return to `main` after the deploy finishes.

## Health check

```bash
curl -i https://rabiabbasi66--agriscan-api-fastapi-app.us-east.modal.run/health
```

Expected: HTTP `200` and a JSON body with `"status":"ok"`.

To deploy the new code again, run `modal deploy modal_app.py` from `main`.
