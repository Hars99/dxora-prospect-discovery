"""Run the five Dxora queries with real configured providers and save private audits."""
from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

import httpx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import Settings
from app.schemas import DiscoveryRequest
from app.services.prospect_service import run_discovery

QUERIES = [
    "Football lovers in Washington DC in USA",
    "Digital marketing agency owners in New York USA",
    "Startup founders in London UK",
    "Cricket lovers in Ahmedabad India",
    "Restaurant owners in Dubai UAE",
]


async def main() -> None:
    settings = Settings.from_env()
    output: list[dict] = []
    async with httpx.AsyncClient(timeout=settings.request_timeout, follow_redirects=False, trust_env=False) as client:
        for query in QUERIES:
            audit: dict = {}
            started = time.monotonic()
            try:
                response = await run_discovery(DiscoveryRequest(query=query), settings, client, audit)
                output.append({"query": query, "status": 200,
                               "duration_ms": round((time.monotonic() - started) * 1000),
                               "response": response.model_dump(mode="json"), "audit": audit})
            except Exception as exc:
                output.append({"query": query, "status": 503,
                               "duration_ms": round((time.monotonic() - started) * 1000),
                               "error": type(exc).__name__, "audit": audit})
    target = ROOT / "docs" / "private_live_ai_evaluation.json"
    target.write_text(json.dumps(output, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved private evaluation to {target}; provider keys and contacts are not printed.")


if __name__ == "__main__":
    asyncio.run(main())
