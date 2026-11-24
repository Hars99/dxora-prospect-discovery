"""Assemble exact assessment response with source-backed attribution only."""
import logging
import time
import httpx
from app.config import Settings
from app.schemas import DiscoveryRequest, DiscoveryResponse
from app.services.llm_service import understand
from app.services.search_service import discover
from app.services.deduplication_service import consolidate
from app.services.usage import Usage

log = logging.getLogger(__name__)

async def run_discovery(request: DiscoveryRequest, settings: Settings,
                        client: httpx.AsyncClient) -> DiscoveryResponse:
    started = time.monotonic()
    usage = Usage(max_search_calls=settings.max_search_calls)
    try:
        intent = await understand(request.query, settings, client, usage)
        candidates = await discover(intent, settings, client, usage)
        prospects, buckets = consolidate(candidates, settings.max_prospects, prefer_people=intent.target_type != "business")
        log.info("discovery completed metrics=%s", {
            **usage.as_log(), "duration_ms": round((time.monotonic() - started) * 1000),
            "candidates": len(candidates), "returned": len(prospects), "buckets": buckets,
        })
        return DiscoveryResponse(query=request.query, total_prospects=len(prospects), prospects=prospects)
    except Exception:
        log.warning("discovery failed metrics=%s", usage.as_log())
        raise
