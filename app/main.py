"""Public FastAPI app, exact success contract, safe error bodies and demo limiter."""
import asyncio
import json
import logging
import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
import httpx
from fastapi import FastAPI, Request, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from app.config import Settings
from app.schemas import DiscoveryRequest, DiscoveryResponse, ErrorResponse
from app.services.llm_service import LLMUnavailable
from app.services.search_service import DiscoveryUnavailable
from app.services.prospect_service import run_discovery

logging.basicConfig(level=logging.INFO)
# HTTPX includes complete request URLs in its INFO request logs.  Some provider APIs
# (notably YouTube Data API) require a credential in the query string, so never emit
# those request lines.  Application metrics log only counters and safe categories.
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.settings = Settings.from_env()
    app.state.client = httpx.AsyncClient(timeout=app.state.settings.request_timeout,
        follow_redirects=False, trust_env=False, limits=httpx.Limits(max_connections=15))
    app.state.rate_map = defaultdict(deque)
    app.state.rate_lock = asyncio.Lock()
    yield
    await app.state.client.aclose()

app = FastAPI(title="AI-Powered Multi-Platform Prospect Discovery API", version="1.0.0", lifespan=lifespan)


def write_private_diagnostic(audit: dict | None) -> None:
    """Opt-in local audit only; never add diagnostics to the public response."""
    if audit is None or os.getenv("WRITE_PRIVATE_DIAGNOSTIC") != "1":
        return
    destination = Path("docs/private_endpoint_diagnostic.json")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding="utf-8")

@app.exception_handler(RequestValidationError)
async def on_invalid_request(request: Request, exc: RequestValidationError):
    return JSONResponse(status_code=422, content={"success": False, "error": "Invalid request: provide a meaningful query between 6 and 240 characters."})

@app.exception_handler(HTTPException)
async def on_http_error(request: Request, exc: HTTPException):
    return JSONResponse(status_code=exc.status_code, content={"success": False, "error": str(exc.detail)})

@app.middleware("http")
async def rate_limit(request: Request, call_next):
    if request.url.path != "/prospect-discovery" or request.method != "POST":
        return await call_next(request)
    # Best effort per-process limiter: use a single worker on free hosting; for multiple
    # workers/instances use a shared Redis limiter and a trusted reverse proxy.
    identifier = request.client.host if request.client else "unknown"
    now = time.monotonic()
    async with request.app.state.rate_lock:
        bucket = request.app.state.rate_map[identifier]
        while bucket and bucket[0] <= now - 60:
            bucket.popleft()
        if len(bucket) >= request.app.state.settings.rate_limit_per_minute:
            return JSONResponse(status_code=429, content={"success": False, "error": "Rate limit exceeded."})
        bucket.append(now)
    return await call_next(request)

@app.get("/healthz")
async def health():
    return {"status": "ok"}

@app.post("/prospect-discovery", response_model=DiscoveryResponse,
          responses={422: {"model": ErrorResponse}, 429: {"model": ErrorResponse}, 503: {"model": ErrorResponse}})
async def prospect_discovery(body: DiscoveryRequest, request: Request) -> DiscoveryResponse:
    audit: dict | None = {} if os.getenv("WRITE_PRIVATE_DIAGNOSTIC") == "1" else None
    try:
        response = await asyncio.wait_for(run_discovery(body, request.app.state.settings,
            request.app.state.client, audit), timeout=request.app.state.settings.request_budget_seconds)
        write_private_diagnostic(audit)
        return response
    except (LLMUnavailable, DiscoveryUnavailable) as exc:
        write_private_diagnostic(audit)
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except (asyncio.TimeoutError, httpx.HTTPError) as exc:
        write_private_diagnostic(audit)
        raise HTTPException(status_code=503, detail="Discovery service temporarily unavailable or timed out") from exc
    except Exception:
        write_private_diagnostic(audit)
        raise
