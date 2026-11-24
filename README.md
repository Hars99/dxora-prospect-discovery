# AI-Powered Multi-Platform Prospect Discovery API

**Dxora Technologies practical assessment | Python 3.11+ | FastAPI**

A source-backed, bounded prospect-discovery prototype. The system parses a natural-language request with an LLM, finds actual indexed public profiles using an authorized search API, optionally searches YouTube channels through the official Data API, filters candidates using public evidence, extracts first-party cross-links and published contacts from eligible public pages, and returns Dxora's required JSON shape.

> **Verification status (24 Nov 2026):** Automated tests passed with mocked providers. **Live Serper/LLM/YouTube calls and public deployment are not verified in this environment.** Example names in unit tests are fictional fixtures, never claimed to be live prospects. Do not claim measured accuracy before running the five real queries and reviewing the output.

## Requirements and behavior

- `POST /prospect-discovery` accepts `{"query":"Startup founders in London UK"}` on port `4000`.
- `success`, `query`, `total_prospects`, and `prospects` follow Dxora's required schema. Each prospect has a `name`, an evidence-backed `location` where known, and a `social_link` array of `{platform, link}`.
- `Google` is a discovery source: this prototype uses **Serper (third-party Google search results)**, **not** Google's official Search API. `SEARCH_PROVIDER=brave` can replace it with Brave's independent index; Brave results are never called Google results.
- YouTube is supported via its **official `search.list` channel API** when configured. It costs Google API quota (100 units per search-list call, per published documentation).
- LinkedIn, Instagram, Facebook, X and Threads are discovered through permitted *indexed public profile links* and through first-party cross-links. This is **not native people-search API access** to those platforms, and profile URL appearance in a search index does not prove the account is active.
- WhatsApp, email, and phone are public **contact channels**, not user-search providers. Only published attributed contact links are returned; phone uses the documented `Phone` extension to Dxora's platform set.
- Owner queries prefer verified named individuals. If an owner cannot be verified, an explicitly named matching **business** may be returned as a business prospect with *business-owned* profiles. This does not prove an owner was identified.
- When locality is unknown, the output `location` is `null`, not the city requested by the user. Confirmed/partial/unknown locality are internal A/B/C ranking buckets. Clear contradictory base location is rejected; unknown-locality matches may be returned at lower priority.
- The API returns a **bounded ranked set discovered in this run**, not every public person on the Internet and not necessarily every possible social link of each person.

## System architecture

```text
POST /prospect-discovery
  -> request validation & single-worker rate limiter
  -> LLM query-to-intent (1 call; OpenAI or Groq compatible API)
  -> budgeted initial discovery: third-party Google results or Brave + optional YouTube
  -> source-backed candidate extraction / role and location qualification
  -> bounded first-party public website fetch -> explicit social cross-links / contacts
  -> optional budgeted additional indexed-platform discovery if initial quality is low
  -> conservative identity resolution (identical URLs or strong first-party cross-links)
  -> A/B/C ranking, coverage preference, Pydantic validation
  -> Dxora JSON response
```

**Identity rule:** Matching display names alone never causes account merging. First-party cross-links can establish E3 evidence, and the source association is kept internally. Indexed result title+snippet can establish E2 attribution but does not guarantee the external profile remains live. Incorrect cross-platform merging is worse than returning fewer social links.

**Evidence tiers:** E1 = merely discovered (not sufficient to return or merge); E2 = search/API metadata attributes name and role to a real URL; E3 = first-party public page explicitly links to account/contact. No LLM-generated identities, contact addresses or URLs are accepted.

## Platform coverage (truthful capability matrix)

| Category | Implemented method | Access limitations |
|---|---|---|
| Google | Serper search results (`serper.py`) | Third-party SERP, not official Google API |
| LinkedIn | Permitted indexed `/in/` profile discovery | No private LinkedIn or member-profile API |
| X | Indexed public profile discovery | No direct X user search API configured |
| YouTube | Official channel search API | Requires `YOUTUBE_API_KEY`; results may be creator channels rather than individual audience members |
| Instagram | Indexed profiles and first-party cross-links | No login scraping or private Meta API |
| Facebook | Indexed public profiles/pages | Some business/profile URLs cannot be distinguished from URL alone |
| Threads | Indexed public `@handle` profiles and first-party cross-links | No authorized Threads direct search API configured |
| WhatsApp | Attributed published `wa.me` contacts | Only explicitly public contact links |
| Email | Attributed published `mailto:` contacts | No guessed or enriched personal emails |
| Phone | Explicit published `tel:` contacts | `Phone` is an extension because Dxora requires phone but omits its platform enum entry |

No method bypasses authentication or restricted profiles. Site extraction is restricted to safe public HTTPS pages; respect the site's access rules and platform terms. The system does not scrape social networks.

## Install and run (Windows / Linux / macOS)

```bash
python --version             # must be 3.11 or newer
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# Linux/macOS: source .venv/bin/activate
pip install -r requirements-dev.txt
cp .env.example .env          # Windows: copy .env.example .env
# Set OPENAI_API_KEY and SERPER_API_KEY in .env (or GROQ_API_KEY with LLM_PROVIDER=groq)
uvicorn app.main:app --host 0.0.0.0 --port 4000 --workers 1
```

To use the web-search fallback, set `SEARCH_PROVIDER=brave` and `BRAVE_API_KEY=...` instead of Serper. `YOUTUBE_API_KEY` is optional. Do not commit your `.env` file. The API is not useful without **one LLM key and one discovery key**.

Swagger UI: http://localhost:4000/docs

### Example request

```bash
curl -X POST http://localhost:4000/prospect-discovery \
  -H "Content-Type: application/json" \
  -d '{"query":"Startup founders in London UK"}'
```

**Valid empty result when providers completed but no match was qualified:**

```json
{"success":true,"query":"Startup founders in London UK","total_prospects":0,"prospects":[]}
```

**Invalid input:** HTTP 422 `{"success":false,"error":"Invalid request: provide a meaningful query between 6 and 240 characters."}`.

**Upstream unavailability:** HTTP 503 `{"success":false,"error":"..."}`. **Rate limited:** HTTP 429 `{"success":false,"error":"Rate limit exceeded."}`. A successful provider request with zero qualified people is different from all providers failing.

## Tests and live evaluation

```bash
python -m pytest -q
# Once your real .env credentials are configured and the API is running:
python scripts/run_live_checks.py --url http://localhost:4000 --output docs/live_metrics.json
python scripts/prepare_precision_audit.py --url http://localhost:4000 --output docs/private_precision_audit.csv
# Manually open every output URL, label relevant and identity_correct as 1/0, and then:
python scripts/summarize_precision_audit.py docs/private_precision_audit.csv
```

Five mandatory live queries:

1. Football lovers in Washington DC in USA
2. Digital marketing agency owners in New York USA
3. Startup founders in London UK
4. Cricket lovers in Ahmedabad India
5. Restaurant owners in Dubai UAE

Manual audit must report precision **separately for A / B / C**, and overall. The target of >=90% precision is a **goal**, not a measured result. `docs/live_metrics.json` reports status, count and latency; it is not itself proof of relevance or identity. The private audit CSV containing names/links is ignored by Git.

The unit tests cover request/response schemas, five query inputs, DC normalization, business fallback, A/B/C logic, explicit conflicting location, incorrect ownership inference, same-name no-merge, first-party cross-links, invalid contacts, public URL checks, private DNS/redirect-to-private, max-size HTML, mocked search providers and response errors. They do **not** validate live discovery accuracy.

## Cost, speed, and LLM model research (24 Nov 2026)

Official published **standard text pricing, USD per 1M input/output tokens**. Any costs below are **estimates**, not measured spend or model benchmarks.

| Model | Input | Output | Context | Structured JSON | Live latency/accuracy |
|---|---:|---:|---|---|---|
| OpenAI `gpt-4o-mini` | $0.15 | $0.60 | 128K | JSON mode / structured output | Not measured |
| Google `gemini-2.5-flash-lite` | $0.10 | $0.40 | ~1M | JSON schema mode | Not measured |
| Anthropic `claude-haiku-5-5` | $0.10* | $0.50* | 1M | Structured output | Not measured |

*Haiku rates for prompts up to 100K input tokens; longer prompts and routing settings can cost more. Gemini pricing applies to its standard paid text tier. Verify rates again on the day of submission.*

For illustration only, **1,200 input + 220 output** tokens costs $0.000312 (GPT-4o mini), $0.000208 (Gemini 2.5 Flash-Lite), or $0.000230 (Haiku 5.5), before search fees, reasoning tokens, retries and hosting.

- [OpenAI GPT-4o mini official model details](https://developers.openai.com/api/docs/models/gpt-4o-mini)
- [Google Gemini API official pricing](https://ai.google.dev/gemini-api/docs/pricing)
- [Anthropic Claude official pricing](https://platform.claude.com/docs/en/about-claude/pricing)

**Why OpenAI GPT-4o mini as implementation default?** It provides structured output through the existing Chat Completions API and can be called with a short JSON prompt. This is a provisional engineering choice, not a claim that it is more accurate/faster than Gemini or Claude. The `LLM_PROVIDER=groq` option provides an OpenAI-compatible alternative if the user already has Groq access. We should run comparable measured checks before selecting a best model on accuracy/speed.

Search costs: Serper advertised trial queries and a paid example of ~$0.001/request; Brave's web search is ~$0.005/request before any credits. The service keeps **actual request counts**; `estimated_search_cost_usd` is a **tariff-based estimate**, not a verified invoice. YouTube calls are separately counted as API quota units. These provider tariffs do not include failed requests, credits, or changes to provider billing rules.

Cost optimization already present: a short single LLM parse, bounded search-query count, one common client, capped response sizes, profile filtering before enrichment, inexpensive first-party link extraction where permitted, no generic LLM analysis on every profile, optional second-stage searches only if local-quality coverage is weak, and stopping at defined search/site-call limits.

Further possible work: shared TTL cache for duplicate user requests; per-provider cost reconciliation; directly permitted native platform API integrations after developer approval. These are not claimed as implemented.

## Security and reliability

- No client-controlled fetch URL in the API input: only an audited search-provider result is considered for fetching; `https` required.
- Website requests validate public DNS addresses and **pin the resolved public IP** for each connection and redirect hop, with correct SNI/Host; reject private/reserved/link-local networks, credentials, nonstandard ports and redirects to internal targets. Body capped at 250KB, only HTML, and no social site scraping.
- Fixed upstream API destinations, API keys from environment only; `trust_env=False` avoids proxy injection. Bounded web searches, website fetches, response sizes and external timeouts.
- **In-memory rate limiter is per process only**. The deployment configuration uses one worker. For multiple workers or replicas, a shared Redis limiter plus trustworthy proxy-IP handling is required.
- Provider failures are isolated. If at least one source succeeds, available results may be returned; if all fail the API returns 503. Partial failures are logged as counts without contact details. Empty successful discovery returns `[]`.
- No guessed personal email addresses, no inferred WhatsApp numbers, no identity merging by name. Business contacts are not automatically attributed to the owner.

## Deployment

`render.yaml`, `Procfile`, and `runtime.txt` are provided. To deploy with Render:

1. Push the **new** project to a public GitHub repository, without `.env`.
2. Create a Render Web Service (or deploy via the `render.yaml` blueprint), set `OPENAI_API_KEY` and `SERPER_API_KEY` as Render environment variables. Use one worker.
3. Validate `GET /healthz`, open `/docs`, send all five real queries to `/prospect-discovery`, and manually audit the results.
4. Verify cold starts, errors and rate limits; capture screenshots of the running `/docs` and actual requests. Do not put real keys or other people's contact details in public screenshots.

**No public deployment URL is provided until it has been deployed and verified.** The included infrastructure files do not deploy it automatically.

## Submission items from Dxora's Markdown

- [ ] Working public GitHub repository (new repo, not the previous website-analysis submission)
- [ ] Live deployed API URL, `/docs` and endpoint URL working from an outside connection
- [ ] Evidence of actual results for **all five required queries** (or genuine empty results / documented failure)
- [ ] README with setup, source coverage, honest limitations and LLM comparison
- [ ] Screenshots/logs of actual running API, no invented records
- [ ] Independently verify recruitment destination `hr@chivoxai.com` (the name differs from Dxora; Dxora's public portfolio names ChivoxAI, but that does not verify the mailbox)
- [ ] Confirm email's **2-hour** maximum versus Markdown's **4-hour** maximum; both list deadline **30 Nov 2026**
- [ ] Follow Dxora Technologies on LinkedIn and CREST on Instagram as the test requests, if choosing to comply
- [ ] Provide your **own** LinkedIn and Instagram profile links in the submission, plus full name, phone, current location, preferred final discussion date/time
- [ ] Submit to the confirmed address with subject `Your Name - Python Practical Prospect Discovery Test Review`

### Known limits and follow-up priorities

- Social search is via indexed public results, **not native searchable public-profile APIs** for every platform.
- E2 indexed results are attributed search evidence but not proof a profile remains live. Only first-party links provide stronger E3 cross-profile evidence.
- Some genuine people have no public accounts; the system prioritizes precision, not fake completeness.
- Manual review remains essential to report precision. Broad location names in snippets can yield false positive locations. Same-name entity disambiguation is deliberately conservative.
- No automatic robots/ToS permission discovery is implemented; operate first-party page fetching only where site access rules allow, and disable it if permission is uncertain.
- Local static code is not a verified live, production-ready lead-generation service.

## Project layout

```text
app/
  main.py, config.py, schemas.py
  services/
    llm_service.py, query_service.py, search_service.py, relevance_service.py,
    profile_extractor.py, deduplication_service.py, prospect_service.py, usage.py
  platforms/
    serper.py, brave.py, youtube.py
  utils/
    urls.py, safe_fetch.py, contacts.py
tests/
scripts/
docs/
.env.example, requirements.txt, requirements-dev.txt, render.yaml, Procfile, runtime.txt
```

No placeholder platform adapters are claimed as implemented.
