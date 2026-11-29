"""Inspect private source metadata when a live query has no qualified candidates.

This is a local troubleshooting aid. It writes no contacts and is deliberately kept
out of the public API response. Its output path is covered by docs/private_*.json.
"""
import argparse
import asyncio
import json
from pathlib import Path

import httpx

from app.config import Settings
from app.services.llm_service import understand
from app.services.query_service import make_queries
from app.services.relevance_service import collect_candidates, has_audience_evidence, page_type, person_name
from app.services.search_service import query_sources
from app.services.usage import Usage
from app.utils.urls import canonical_url, platform_for_url


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--output", default="docs/private_candidate_diagnostics.json")
    args = parser.parse_args()
    settings = Settings.from_env()
    usage = Usage(settings.max_search_calls)
    async with httpx.AsyncClient(timeout=settings.request_timeout, trust_env=False) as client:
        intent = await understand(args.query, settings, client, usage)
        hits, available = await query_sources(intent, settings, client, usage, make_queries(intent))
    if not available:
        raise SystemExit("No search provider completed successfully")
    staged = {candidate.anchor_url: candidate for candidate in collect_candidates(hits, intent)}
    records = []
    for hit in hits:
        url = canonical_url(hit.url)
        individual = platform_for_url(url, "individual") if url else None
        business = platform_for_url(url, "business") if url else None
        candidate = staged.get(url)
        context = f"{hit.title}\n{hit.snippet}"
        inferred_type = page_type(hit, individual, business)
        records.append({
            "provider_query": hit.search_query,
            "title": hit.title,
            "url": url,
            "classification": inferred_type,
            "extracted_name": person_name(hit.title),
            "snippet": hit.snippet,
            "extraction_status": "candidate" if candidate else "not_a_candidate",
            "relevance_evidence": bool(candidate and has_audience_evidence(context, intent, candidate.kind, candidate.name)),
            "decision": candidate.state if candidate else "REJECTED",
            "reason": "awaits_verification" if candidate and candidate.state == "POTENTIAL" else ("qualified_from_metadata" if candidate else f"page_type:{inferred_type}"),
        })
    raw_metrics = {
        "raw_source_hits": len(hits),
        "raw_potential_candidates": sum(item.state == "POTENTIAL" for item in staged.values()),
        "raw_qualified_from_metadata": sum(item.state == "QUALIFIED" for item in staged.values()),
        "note": "This script replays discovery metadata only; it does not run verification or account enrichment.",
    }
    payload = {"intent": intent.model_dump(), "raw_extraction_metrics": raw_metrics,
               "provider_usage": usage.as_log(), "results": records}
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Wrote {len(records)} private source records to {path}")


if __name__ == "__main__":
    asyncio.run(main())
