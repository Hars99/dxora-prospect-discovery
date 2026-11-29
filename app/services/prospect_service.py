"""Assemble exact assessment response with source-backed attribution only."""
import logging
import time

import httpx

from app.config import Settings
from app.schemas import DiscoveryRequest, DiscoveryResponse
from app.services.mvp_pipeline import run_mvp_discovery
from app.services.usage import Usage

log = logging.getLogger(__name__)

async def run_discovery(request: DiscoveryRequest, settings: Settings,
                        client: httpx.AsyncClient, audit: dict | None = None) -> DiscoveryResponse:
    started = time.monotonic()
    # Settings can also be instantiated directly by callers and tests, so enforce
    # the external-provider cap at the request boundary as well as in from_env.
    usage = Usage(max_search_calls=min(settings.max_search_calls, 8))
    if audit is not None:
        audit["original_query"] = request.query
    try:
        response = await run_mvp_discovery(request, settings, client, usage, audit)
        metrics = {**usage.as_log(), "duration_ms": round((time.monotonic() - started) * 1000),
                   "returned": response.total_prospects}
        if audit is not None:
            audit["metrics"] = metrics
            audit["response"] = response.model_dump(mode="json")
        log.info("discovery completed metrics=%s", metrics)
        return response
    except Exception as exc:
        if audit is not None:
            # Private diagnostics need the provider categories and elapsed time
            # even when no public response can be formed.  Exception messages
            # may contain upstream details, so retain only the class name.
            audit["metrics"] = {**usage.as_log(), "duration_ms": round((time.monotonic() - started) * 1000)}
            audit["error_type"] = type(exc).__name__
        log.warning("discovery failed metrics=%s", usage.as_log())
        raise
