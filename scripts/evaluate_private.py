"""One-shot local evidence audit. Output remains private via docs/private_*.json."""
import argparse
import asyncio
import json
from pathlib import Path

import httpx

from app.config import Settings
from app.schemas import DiscoveryRequest
from app.services.prospect_service import run_discovery


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("queries", nargs="+")
    parser.add_argument("--output", default="docs/private_live_evidence.json")
    args = parser.parse_args()
    path = Path(args.output)
    if not path.name.startswith("private_") or path.suffix != ".json":
        raise SystemExit("Output must be a private_*.json file")
    settings = Settings.from_env()
    records = []
    async with httpx.AsyncClient(timeout=settings.request_timeout, trust_env=False,
                                 follow_redirects=False) as client:
        for query in args.queries:
            audit = {"query": query}
            try:
                await asyncio.wait_for(run_discovery(DiscoveryRequest(query=query), settings, client, audit),
                                       timeout=settings.request_budget_seconds)
            except Exception as exc:
                audit["error_type"] = type(exc).__name__
            records.append(audit)
            metrics = audit.get("metrics", {})
            stages = audit.get("stages", {})
            print(json.dumps({"query": query, "returned": metrics.get("returned"),
                "source_hits": metrics.get("source_hits"), "search_calls": metrics.get("search_calls"),
                "duration_ms": metrics.get("duration_ms"), "error_type": audit.get("error_type"),
                "documents": stages.get("documents"), "named_individuals": stages.get("named_individuals"),
                "qualified": stages.get("qualified_after_verification"),
                "profile_search_candidates": stages.get("profile_search_candidates"),
                "accounts_accepted": stages.get("accounts_accepted")}))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=2), encoding="utf-8")


if __name__ == "__main__":
    asyncio.run(main())
