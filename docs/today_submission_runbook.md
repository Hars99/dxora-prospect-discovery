# Practical submission runbook — 24 November 2026

## Gate 1 — local test

1. Verify Python >=3.11, install `requirements-dev.txt`.
2. Copy `.env.example` to `.env` and add **your own** `OPENAI_API_KEY` + `SERPER_API_KEY`, or select `LLM_PROVIDER=groq` with a Groq key. Optional YouTube API key.
3. Run `python -m pytest -q` — all tests must pass.
4. Run `uvicorn app.main:app --host 0.0.0.0 --port 4000 --workers 1` and check `http://localhost:4000/docs`.
5. Run the five real queries with `python scripts/run_live_checks.py`.

## Gate 2 — result quality

6. Open *each returned URL* and verify person/business identity, audience, local context, and social links. Do not assume a returned indexed URL is definitely active.
7. Run `python scripts/prepare_precision_audit.py`. Fill relevance and identity labels; summarize A/B/C separately.
8. Fix false positives, repeat live tests, and state actual sample size. If genuine no-match results remain, leave them empty and document provider limitations.

## Gate 3 — public deployment

9. Create a **new** public GitHub repository with a suitable unique name; do not overwrite the previous link-analysis assessment.
10. From the folder: `git init`, `git add .`, `git commit -m "Implement source-backed prospect discovery API"`, `git branch -M main`, `git remote add origin <NEW_REPO_URL>`, `git push -u origin main`.
11. Create a Render service using `render.yaml` or manual FastAPI web service. Configure API keys in Render environment settings, **never in Git**. One worker only. On free hosting, first request after cold start may be slow.
12. From an external connection, check `GET /healthz`, `GET /docs`, `POST /prospect-discovery` for at least one working query, and all five actual cases. Capture the Swagger screenshot and response/log excerpts that do not publish other people's contact information.

## Gate 4 — submission

13. Follow Dxora on LinkedIn and CREST on Instagram, as requested in the assessment, if choosing to comply; do not share credentials.
14. Independently confirm `hr@chivoxai.com` with a trusted Dxora contact. The company's public website associates ChivoxAI and Dxora, but does not confirm this address.
15. Confirm the conflict: the recruitment email states **2 hours** while the markdown states **4 hours**. The deadline is **30 Nov 2026** in both.
16. Complete `docs/submission_email_template.md`: actual demo/repo links, your current contact/location, LinkedIn/Instagram, preferred final discussion time. Then send after live checks have passed.

**Current blocker:** No real provider credentials, public repository, or hosting connection are available in this isolated build environment, so gates 1 (live), 2, 3 and 4 cannot honestly be marked completed here.
