# TODO — facts in app_guide.json that could not be confirmed from code

These points were written as accurately as the code allows, but a human should
confirm them:

1. **Default flight pattern.** `src/App.jsx` initial mission config uses
   `pattern: 'lissajous'`, while `src/components/ScanDashboard.jsx` initial
   config uses `pattern: 'grid'`. Which one wins depends on mount order and
   user interaction. The guide says the default patrol is a Lissajous curve
   and the dashboard defaults to grid — verify in the running app.
2. **Top-K list length.** The backend returns `top_k` with 5 entries
   (`order[:5]` in `disease_predictor.py`), but the scan report renders only
   the first 3 (`top_k.slice(0, 3)`). The guide says "top 3 predictions",
   matching what the user sees.
3. **Session duration.** The UI keeps tokens in `sessionStorage` (per tab)
   with a 30-minute access token and a 7-day refresh token (backend
   defaults). Exact production values depend on deploy env vars, which are
   not in the repo.
4. **Rate limit numbers.** `CHAT_RATE_LIMIT` default is 10 messages per
   `RATE_LIMIT_WINDOW_SECONDS` (60s) per account; production env may differ.
   The guide does not quote numbers.
5. **Whether anonymous scans are ever saved.** Code comment/commit says
   anonymous `/predict` does not write to MongoDB; the guide states scans
   made while logged out are not saved. Confirm on the deployed backend.
