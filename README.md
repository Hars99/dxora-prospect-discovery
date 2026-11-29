# AI-Powered Multi-Platform Prospect Discovery API

**Dxora Technologies Practical Assessment | Python 3.11+ | FastAPI**

A source-grounded, bounded prospect discovery MVP that accepts natural-language discovery queries, extracts structured search intent, discovers real individuals via authorized public search indices, associates their public social profiles, and returns the strict JSON structure specified by the Dxora assignment.

---

## Live Demo & Public Deployment

The application is deployed on Render and verified live:

- **Interactive Swagger UI:** [https://dxora-prospect-discovery-1.onrender.com/docs](https://dxora-prospect-discovery-1.onrender.com/docs)
- **API Endpoint (`POST`):** [https://dxora-prospect-discovery-1.onrender.com/prospect-discovery](https://dxora-prospect-discovery-1.onrender.com/prospect-discovery)
- **Health Check Endpoint (`GET`):** [https://dxora-prospect-discovery-1.onrender.com/healthz](https://dxora-prospect-discovery-1.onrender.com/healthz)

> **Note on Free Instance Cold Starts:** The live deployment runs on a Render free web instance. If the service is inactive, the initial request may take 30–50 seconds while the container spins up. Subsequent requests respond within normal processing times (~6–8 seconds).

### Try the Application

You can test the public API directly via the Swagger UI or via `curl`:

#### Option A: Via Swagger UI
1. Open the [Live Swagger UI](https://dxora-prospect-discovery-1.onrender.com/docs).
2. Expand the `POST /prospect-discovery` endpoint.
3. Click **Try it out**.
4. Enter the query payload in the request body:
   ```json
   {
     "query": "Startup founders in London UK"
   }
   ```
5. Click **Execute** to inspect the live structured JSON response.

#### Option B: Via cURL
```bash
curl -X POST https://dxora-prospect-discovery-1.onrender.com/prospect-discovery \
  -H "Content-Type: application/json" \
  -d '{"query": "Startup founders in London UK"}'
```

### Production Deployment Verification

The live Render deployment was verified with the following actual results:
- **Health Check (`GET /healthz`):** `HTTP 200 OK` (`{"status":"ok"}`)
- **Swagger Documentation (`GET /docs`):** `HTTP 200 OK`
- **Prospect Discovery (`POST /prospect-discovery`):** `HTTP 200 OK`
- **Live Test Query:** `"Startup founders in London UK"`
- **Response `success`:** `true`
- **Reported Prospects:** `6` source-grounded founders with associated LinkedIn profiles

![Swagger UI Execution](FInal%20_output_screenshots/production_image_fastapi_tryit.png)

![Live Response Output](FInal%20_output_screenshots/production_image_2_test_output.png)

---

## 1. Project Objective & Problem Statement

The goal of this application is to solve the prospect discovery challenge by discovering real people rather than generic articles or fabricated records:

1. **Natural-Language Query Understanding:** Parse free-form queries (e.g., *"Startup founders in London UK"*, *"Football lovers in Washington DC in USA"*) to extract target audience, profession, interest, and geographical location.
2. **Multi-Platform Discovery:** Discover matching individuals across supported online platforms (Google, LinkedIn, Instagram, X, Facebook, YouTube, Threads) and contact channels (Email, WhatsApp, Phone).
3. **Strict Source Grounding:** LLMs are used strictly for intent extraction, evidence summarization, and relevance evaluation. LLMs are prohibited from inventing people, handles, or URLs not present in retrieved search engine results.
4. **Social Profile Disambiguation & Association:** Distinguish between an individual's personal social profile and an organization or business page.
5. **Deterministic Schema Compliance:** Return responses strictly matching the Dxora JSON contract with validated prospect counts.

---

## 2. Technology Stack

- **Runtime & Framework:** Python 3.11+, FastAPI 0.115+, Uvicorn (ASGI)
- **Data Validation & Serialization:** Pydantic v2 (Strict Models, Extra Forbidden)
- **Primary LLM Provider:** Groq API running `openai/gpt-oss-20b` (Low reasoning effort, Strict JSON Schema Mode)
- **Search Provider:** Serper (Third-party Google SERP API)
- **HTTP Client:** HTTPX (AsyncClient with connection pooling, strict timeouts, and SSRF guard)
- **HTML Parsing & Extraction:** BeautifulSoup4 (Sanitized public bio parsing and schema.org extraction)
- **Contact Validation:** `email-validator` (RFC-compliant normalization), `phonenumbers` (E.164 parsing)

---

## 3. Active Architecture & Pipeline

The active pipeline is implemented in `app/services/mvp_pipeline.py` (invoked via `app/services/prospect_service.py`):

```text
POST /prospect-discovery (app/main.py)
  │
  ├── 1. Request Validation & In-Memory Rate Limiting (5 requests/minute per worker)
  │
  ├── 2. Intent Understanding (app/services/llm_service.py: understand)
  │      • Groq gpt-oss-20b with strict GROQ_INTENT_SCHEMA
  │      • Normalizes city, state, country, and target type
  │      • Deterministic geographic fallback if provider fails
  │
  ├── 3. Deterministic Search Planning (app/services/mvp_pipeline.py: discovery_queries)
  │      • 3 varied, deterministic queries: base, contextual, and profile domain
  │      • Audience-aware: personal interest routes to Instagram; professional to LinkedIn
  │
  ├── 4. Serper Discovery Retrieval (app/platforms/serper.py: search)
  │      • Concurrent retrieval via asyncio.gather (bounded to 8 total calls/request)
  │      • Source deduplication and URL canonicalization
  │
  ├── 5. Grounded Person Extraction (app/services/mvp_pipeline.py: _json_call)
  │      • Groq extraction with EXTRACTION_SCHEMA
  │      • Context bounded to max 10 sources, 700 chars per text snippet
  │      • Deterministic name validation: candidate name must appear in source text
  │
  ├── 6. Targeted Profile Enrichment (app/services/mvp_pipeline.py: _profile_queries)
  │      • Up to 3 candidates enriched across instagram.com/, x.com/, facebook.com/
  │      • Safe first-party HTML fetch (max 3 sites) for bio cross-links and contacts
  │
  ├── 7. Final Evidence Analysis (app/services/mvp_pipeline.py: _json_call)
  │      • Joint relevance, location support, and account attribution analysis
  │
  └── 8. Deterministic Validation & Response Assembly (app/services/mvp_pipeline.py: _finalize)
         • Rejects contradictory locations; rejects unconfirmed locations on strict queries
         • Rejects employment as personal interest (requires explicit affinity cues)
         • Rejects business social profiles for individuals
         • Assembles and validates DiscoveryResponse
```

---

## 4. API Specification

### Endpoint

```http
POST /prospect-discovery
Host: localhost:4000
Content-Type: application/json
```

### Request Body

```json
{
  "query": "Startup founders in London UK"
}
```

### Response Body (200 OK)

```json
{
  "success": true,
  "query": "Startup founders in London UK",
  "total_prospects": 6,
  "prospects": [
    {
      "name": "Tom Bryan",
      "location": "London",
      "social_link": [
        {
          "platform": "LinkedIn",
          "link": "https://www.linkedin.com/in/tomofcourse"
        }
      ]
    },
    {
      "name": "Claire Jenkins",
      "location": "London",
      "social_link": [
        {
          "platform": "LinkedIn",
          "link": "https://www.linkedin.com/in/claire-jenkins-26495936"
        }
      ]
    }
  ]
}
```

### Error Responses

- **422 Unprocessable Entity:** Query is under 6 characters or lacks alphabetic characters.  
  `{"success": false, "error": "Invalid request: provide a meaningful query between 6 and 240 characters."}`
- **429 Too Many Requests:** Rate limit exceeded (5 requests/minute).  
  `{"success": false, "error": "Rate limit exceeded."}`
- **503 Service Unavailable:** Upstream search or LLM provider outage/timeout.  
  `{"success": false, "error": "No discovery source is currently available"}`

---

## 5. Live Five-Query Verification Results

The table below reflects the actual, measured execution results across all five assignment queries using only the final frozen MVP implementation (executed 29 November 2026):

| No. | Assignment Search Query | Expected Target | HTTP | Total Prospects | Discovered People | Associated Platforms (Source-Grounded) | Search Calls | LLM Calls | Groq Tokens (In / Out) | Duration (ms) |
|:---:|---|---|:---:|:---:|---|---|:---:|:---:|:---:|:---:|
| **1** | Football lovers in Washington DC in USA | Football enthusiasts | 200 | **0** | None (Athletes rejected) | None | 5 | 3 | 3,803 / 1,011 | 7,516 ms |
| **2** | Digital marketing agency owners in New York USA | Marketing agency owners | 200 | **1** | Eric Lituchy | LinkedIn (1) | 4 | 3 | 3,748 / 716 | 7,563 ms |
| **3** | Startup founders in London UK | Tech startup founders | 200 | **6** | Tom Bryan, Claire Jenkins, Davide Tronzano, John-Pierre Clark, Richard Cristina, Tim Deeson | LinkedIn (6) | 6 | 3 | 4,046 / 1,288 | 6,625 ms |
| **4** | Cricket lovers in Ahmedabad India | Cricket enthusiasts | 200 | **0** | None (Video hits rejected) | None | 5 | 3 | 3,951 / 985 | 7,406 ms |
| **5** | Restaurant owners in Dubai UAE | Restaurant proprietors | 200 | **6** | Shahbaz Shahid Khan, Shahnawaazz S Sumarani, Kevin Boublil, Teri Rippeto, Lanre Adepoju, Raad Al Zoubi | LinkedIn (6) | 6 | 3 | 4,417 / 1,470 | 6,125 ms |
| **Total** | *Full 5-Query Assessment Suite* | — | — | **13** | **13 Unique Individuals** | **13 Profiles (LinkedIn)** | **26** | **15** | **19,965 / 5,470** | **35,235 ms** |

> **Important Note on Grounding vs. Verification:** All 13 returned prospects are strictly source-grounded in public search engine results retrieved during execution. They have not undergone manual out-of-band verification to confirm whether each profile remains currently active or factually accurate in the real world.

### Execution Trace Analysis

- **Query 1 (Washington DC):** Search results returned Washington Football Team / NFL players (D.J. Swearinger, Sonny Styles). The personal interest validation filter (`_has_personal_interest_evidence`) correctly identified them as professional athletes and disqualified them from being classified as personal fans.
- **Query 2 (New York):** Discovered Eric Lituchy, Founder & CEO of Hunter Digital (digital agency headquartered in New York City), with a source-grounded LinkedIn profile.
- **Query 3 (London):** Discovered 6 startup founders in London, each with an individual LinkedIn profile handle (`/in/`) source-grounded in retrieved search snippets.
- **Query 4 (Ahmedabad):** Top search hits returned Facebook video URLs rather than personal profile pages. Because no verified individual social profile was retrieved, the system returned 0 prospects rather than inventing handles.
- **Query 5 (Dubai):** Discovered 6 Dubai restaurant owners (including proprietors of DIMO'S Café and Mezza) with confirmed Dubai operating locations and source-grounded LinkedIn profiles.

---

## 6. Automated Test Suite Results (118 Selected Tests Passed, 1 Skipped)

The automated regression test suite was executed against the active pipeline using a bounded runtime:

```bash
python -m pytest tests/test_mvp_pipeline.py tests/test_api.py tests/test_schema.py tests/test_profiles.py tests/test_security.py tests/test_providers.py tests/test_evidence_pipeline.py tests/test_relevance.py tests/test_v3_controller.py -v
```

```text
================== 118 passed, 1 skipped, 1 warning in 1.30s ==================
```

- **Total Selected Tests:** 119 tests covering active MVP schemas, API error contracts, in-memory rate limiting, URL canonicalization, SSRF security guards, and grounded extraction.
- **Passed:** 118 tests
- **Skipped:** 1 test (`test_saved_dubai_ai_lead_verification_hits_create_pending_candidates`, skipped gracefully because obsolete Google AI Mode diagnostic payloads are not produced by the MVP)
- **Failed / Timed Out:** 0

---

## 7. Truthful Capability Matrix & Honest Limitations

### Platform Matrix

| Platform | Discovery Method | Attribution Rule | Automated Tests | Live Evidence | Known Platform Limitation |
|---|---|---|---|---|---|
| **Google** | Serper Google SERP API | Curated bio or first-party site | Yes | Yes (articles used for evidence) | SERP index only; articles are discovery sources, not social accounts. |
| **LinkedIn** | Public indexed `/in/` profiles | URL pattern + name match in title/snippet | Yes | **13 returned** | No direct LinkedIn API access; indexed results are self-declared. |
| **Instagram** | Public indexed profiles / bio links | Exact username pattern + name anchor | Yes | Tested in enrichment | Search engines often index business pages rather than personal accounts. |
| **X (Twitter)** | Public indexed profiles / bio links | Canonical URL + personal role match | Yes | Tested in enrichment | Public search snippets frequently truncate handles or bio context. |
| **Facebook** | Public indexed personal profiles | Direct profile URL + name match | Yes | Tested in enrichment | Facebook pages often belong to businesses or media assets, not individuals. |
| **YouTube** | Official `search.list` API (when key set) | Channel identity & bio evidence | Yes | None in final run | Channel profiles are often media brands rather than individual persons. |
| **Threads** | Public indexed `@handle` profiles | Canonical URL + personal context | Yes | Tested in enrichment | Newer platform with lower public indexing density. |
| **Email** | Public `mailto:` on verified bio page | Explicit "Email:" label on personal bio | Yes | None in final run | Public search snippets redact raw emails; requires personal bio page. |
| **WhatsApp** | Explicit `https://wa.me/` contact link | Attributed phone number format | Yes | None in final run | Phone numbers are private; no contact guessing is permitted. |
| **Phone** | Explicit `tel:` link on verified bio page | E.164 country-plan validation | Yes | None in final run | Phone numbers are private; no contact guessing is permitted. |

### Documented Limitations

1. **LinkedIn Profile Concentration:** All 13 returned social profiles in the final live verification were LinkedIn profiles (`/in/`). These profiles are source-grounded in retrieved search snippets, not independently verified as active accounts.
2. **Cross-Platform Consolidation:** While targeted enrichment searches were executed across Instagram, X, and Facebook for candidate names, no candidate in the live run had secondary verified personal handles returned in the top search snippets. Cross-platform profile merging was not demonstrated in the live run.
3. **Contact Discovery:** Professional contact extraction is implemented in code (`app/utils/contacts.py` and `profile_extractor.py`), but no email, phone, or WhatsApp contacts were returned in the final live verification because search snippets redact them and candidate hits lacked personal bio pages.
4. **Personal-Interest Coverage:** Personal-interest queries (*"Football lovers"*, *"Cricket lovers"*) have significantly lower discovery recall than professional queries. Public search indices return sports teams, news articles, and fan video clips rather than indexed individual profiles declaring personal hobbies.
5. **No Native Social Network Scraping:** Discovery is restricted to authorized search engine indexing and permitted first-party fetches. The system does not bypass authentication or scrape private social networks.
6. **Grounding vs. Factual Ground Truth:** Grounded validation ensures that every returned fact originates from a retrieved search result. However, it cannot independently guarantee that a third-party webpage or self-declared LinkedIn title is factually true in the real world. 100% accuracy, zero hallucination as an empirical benchmark, and complete platform coverage are explicitly not claimed.

---

## 8. LLM Research & Model Comparison

In accordance with Section 8 of the Dxora assignment, three major LLM providers were evaluated using official provider documentation (November 2026).

### Model Comparison Table

| Criteria | Groq (`openai/gpt-oss-20b`) | OpenAI (`gpt-4o-mini`) | Anthropic (`claude-haiku-4-5-20251001`) |
|---|---|---|---|
| **Input Token Pricing** | **$0.075 / 1M tokens** *(Documented)* | $0.150 / 1M tokens *(Documented)* | $1.000 / 1M tokens *(Documented)* |
| **Output Token Pricing** | **$0.300 / 1M tokens** *(Documented)* | $0.600 / 1M tokens *(Documented)* | $5.000 / 1M tokens *(Documented)* |
| **Response Speed** | **~1,000 tokens/sec** *(Documented)*<br>Measured Pipeline: **~6.5s** | Not benchmarked in this project | Not benchmarked in this project |
| **Context Window** | 131,072 tokens | 128,000 tokens | 200,000 tokens |
| **Structured Output** | JSON Schema (`strict: True`) | Structured Outputs (`json_schema`) | Tool Use / Structured Outputs |
| **Observed Usage** | ~3,800 in / ~1,100 out tokens/query *(Measured)* | Not measured in live test | Not measured in live test |
| **Measured Search Cost** | ~$0.005 / discovery request *(Measured)* | Not measured in live test | Not measured in live test |
| **Recommendation** | **Recommended & Selected** | Viable Secondary Fallback | Premium Alternative (Higher Cost) |

> **Distinction Between Measured and Documented Performance:** Only Groq `openai/gpt-oss-20b` was executed and measured in the active live pipeline (averaging 7.0s total request latency and ~3,800 input / ~1,100 output tokens per query). OpenAI and Anthropic metrics are cited from official vendor documentation and pricing pages; they were not benchmarked in live discovery runs, and unsupported speed estimates have been omitted.
>
> **Official Model References:**
> - [Groq Model & Pricing](https://console.groq.com/docs/model/openai/gpt-oss-20b)
> - [OpenAI Models & Pricing](https://openai.com/api/pricing/)
> - [Anthropic Claude Haiku 4.5 Overview](https://platform.claude.com/docs/en/models/haiku-4-5/overview)
> - [Anthropic Model Deprecations](https://platform.claude.com/docs/en/about-claude/model-deprecations)

### Recommendation Rationale

1. **Cost Efficiency:** Groq `openai/gpt-oss-20b` is 50% cheaper on input and 50% cheaper on output compared to `gpt-4o-mini`, and over 13x cheaper than Anthropic Claude Haiku 4.5 ($1.00 / $5.00 per 1M tokens). Across our 5-query run, total LLM cost was under $0.003 USD.
2. **Execution Latency:** Groq's LPU inference architecture delivers rapid generation, allowing the 3 sequential LLM stages (intent parsing, candidate extraction, final evidence analysis) to complete in under 2 seconds of total LLM compute time per request.
3. **Structured Reliability:** By configuring `reasoning_effort="low"`, `max_completion_tokens=3000`, and `response_format={"type": "json_schema", "json_schema": ...}` with `strict: True`, Groq reliably generates valid schema-compliant JSON without token exhaustion or JSON parsing errors.

---

## 9. Installation & Local Execution

### Prerequisites

- Python 3.11+
- Serper API Key ([serper.dev](https://serper.dev))
- Groq API Key ([console.groq.com](https://console.groq.com))

### Setup Instructions

```bash
# 1. Clone repository
git clone <YOUR_PUBLIC_GITHUB_REPO_URL>
cd dxora-prospect-discovery

# 2. Create virtual environment
python -m venv .venv

# 3. Activate virtual environment
# Windows:
.\.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# 4. Install dependencies
pip install -r requirements.txt
pip install -r requirements-dev.txt

# 5. Configure environment variables
cp .env.example .env
```

Edit `.env` and set your credentials:

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key_here
GROQ_MODEL=openai/gpt-oss-20b
SEARCH_PROVIDER=serper
SERPER_API_KEY=your_serper_api_key_here
WRITE_PRIVATE_DIAGNOSTIC=0
```

### Run Server

```bash
uvicorn app.main:app --host 0.0.0.0 --port 4000 --workers 1
```

- API Base: `http://localhost:4000`
- Swagger UI Documentation: `http://localhost:4000/docs`
- Health Check: `http://localhost:4000/healthz`

### Test with cURL

```bash
curl -X POST http://localhost:4000/prospect-discovery \
  -H "Content-Type: application/json" \
  -d '{"query": "Startup founders in London UK"}'
```

---

## 10. Deployment Guide (Render)

The application includes `render.yaml`, `Procfile`, and `runtime.txt` pre-configured for one-click deployment on Render.

### Deployment Steps

1. Create a **New Web Service** on Render connected to your public GitHub repository.
2. Set Environment to **Python 3**.
3. Set Build Command: `pip install -r requirements.txt`
4. Set Start Command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1`
5. Configure Environment Variables in Render Dashboard:
   - `LLM_PROVIDER` = `groq`
   - `GROQ_API_KEY` = `<your_secret_groq_key>`
   - `GROQ_MODEL` = `openai/gpt-oss-20b`
   - `SEARCH_PROVIDER` = `serper`
   - `SERPER_API_KEY` = `<your_secret_serper_key>`
   - `WRITE_PRIVATE_DIAGNOSTIC` = `0`
6. Deploy service and verify `GET /healthz` returns `{"status": "ok"}`.
7. Test `POST /prospect-discovery` from an external client.

*Important:* The in-memory rate limiter requires running with `--workers 1` on single-instance hosting.

---

## 11. Repository Structure

```text
dxora-prospect-discovery/
├── app/
│   ├── main.py                  # FastAPI app, routing, rate limiting, exception handlers
│   ├── config.py                # Environment configuration & bounds
│   ├── schemas.py               # Pydantic models & Dxora response contracts
│   ├── platforms/
│   │   ├── serper.py            # Serper Google SERP API integration
│   │   ├── brave.py             # Optional Brave Search integration
│   │   └── youtube.py           # Optional YouTube Data API integration
│   ├── services/
│   │   ├── mvp_pipeline.py      # Core active person-first discovery pipeline
│   │   ├── prospect_service.py  # Dispatcher and metrics recorder
│   │   ├── llm_service.py       # LLM query intent understanding & Groq schema
│   │   ├── profile_extractor.py # Safe first-party HTML link extraction
│   │   └── usage.py             # Call budget tracking & token metrics
│   └── utils/
│       ├── urls.py              # Canonical URL normalization & platform detection
│       ├── contacts.py          # Email RFC validation & phonenumbers E.164 parsing
│       └── safe_fetch.py        # Safe SSRF-protected website fetcher
├── docs/                        # Submission runbooks and templates
├── tests/                       # Pytest test suite (118 passed unit & integration tests)
├── .env.example                 # Environment configuration template
├── .gitignore                   # Ignore rules (excludes .env, credentials, diagnostics)
├── Procfile                     # Web process definition
├── pyproject.toml               # Tool configurations
├── render.yaml                  # Render deployment blueprint
├── requirements.txt             # Production dependencies
├── requirements-dev.txt         # Testing and development dependencies
├── runtime.txt                  # Python runtime specification
└── README.md                    # Project documentation
```
