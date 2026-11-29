"""Run bounded, source-aware SerpApi Google AI Mode discovery diagnostics.

This is a diagnostic experiment, not a live-API integration. It makes exactly
one Google AI Mode request when --run is supplied, protecting monthly quota.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

# Support `python scripts/compare_ai_search.py` from any working directory.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))
# This diagnostic is intentionally standalone, so load its project-local key
# without importing production configuration or ever printing its value.
load_dotenv(PROJECT_ROOT / ".env")

SEARCH_URL = "https://serpapi.com/search.json"
MAX_RESPONSE_BYTES = 2_000_000


def build_research_question(query: str) -> str:
    """Ask AI Mode for leads and citations, without changing the user's intent."""
    original = " ".join(query.split())
    if not original:
        raise ValueError("--query must contain text")
    # This tool intentionally accepts a full research brief. Do not route it
    # through the API's compact 100-character audience parser.
    text = original.casefold()
    interest = any(word in text for word in ("fan", "lover", "enthusiast", "supporter"))
    ownership = any(word in text for word in ("owner", "founder", "proprietor"))
    relationship = (
        "For each individual, identify the business they own or founded and cite role evidence."
        if ownership else
        "For each individual, cite their role or interest evidence."
    )
    interest_guard = (
        "For interest audiences, include only people who personally express or demonstrate that interest through "
        "a public profile, interview, article, or community involvement; exclude teams, clubs, businesses, and events."
        if interest else ""
    )
    return "\n".join(part for part in [
        "Research up to five real, named individuals matching the original request below.",
        relationship,
        "For each person provide: full name; requested geographic relationship evidence; public source URLs; "
        "and clearly attributable public social-profile URLs where available.",
        interest_guard,
        "Treat this as candidate discovery, not verified fact. Do not invent names, locations, relationships, "
        "business ownership, or social accounts. State missing evidence explicitly.",
        f"Original user query: {original}",
    ] if part)


def named_candidates_from_ai_claims(claims: list[str]) -> list[str]:
    """Extract explicitly labelled names only; claims remain unverified AI output."""
    names: list[str] = []
    for claim in claims:
        for match in re.finditer(r"(?im)^\s*(?:full\s+)?name\s*:\s*([A-Z][A-Za-z'’-]+(?:\s+[A-Z][A-Za-z'’-]+){1,3})\s*$", claim):
            names.append(match.group(1))
    return list(dict.fromkeys(names))[:10]


def public_url(value: object) -> str | None:
    """Keep only HTTP(S) citations; never persist provider request URLs or keys."""
    if not isinstance(value, str) or not value.startswith(("https://", "http://")):
        return None
    if "serpapi.com" in value.casefold():
        return None
    return value[:2048]


def strings_from_blocks(value: object) -> list[str]:
    """Collect display text from AI blocks without treating it as source evidence."""
    output: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"snippet", "text", "title", "answer", "description"} and isinstance(item, str):
                output.append(item[:1500])
            elif isinstance(item, (dict, list)):
                output.extend(strings_from_blocks(item))
    elif isinstance(value, list):
        for item in value:
            output.extend(strings_from_blocks(item))
    return list(dict.fromkeys(text for text in output if text.strip()))[:30]


def urls_from_value(value: object) -> list[str]:
    urls: list[str] = []
    if isinstance(value, dict):
        for key, item in value.items():
            if key in {"link", "url", "source"}:
                url = public_url(item)
                if url:
                    urls.append(url)
            if isinstance(item, (dict, list)):
                urls.extend(urls_from_value(item))
    elif isinstance(value, list):
        for item in value:
            urls.extend(urls_from_value(item))
    return list(dict.fromkeys(urls))[:100]


class Budget:
    def __init__(self, maximum: int):
        self.maximum = maximum
        self.calls = 0

    def reserve(self) -> bool:
        if self.calls >= self.maximum:
            return False
        self.calls += 1
        return True


def request(client: httpx.Client, budget: Budget, api_key: str, params: dict[str, str]) -> dict[str, Any]:
    if not budget.reserve():
        return {"error": "request_budget_exhausted"}
    started = time.monotonic()
    try:
        with client.stream("GET", SEARCH_URL, params={**params, "api_key": api_key}) as response:
            status = response.status_code
            content_length = response.headers.get("content-length")
            if content_length and int(content_length) > MAX_RESPONSE_BYTES:
                return {"status": status, "latency_ms": round((time.monotonic() - started) * 1000),
                        "error": "response_too_large"}
            body = bytearray()
            for chunk in response.iter_bytes():
                if len(body) + len(chunk) > MAX_RESPONSE_BYTES:
                    return {"status": status, "latency_ms": round((time.monotonic() - started) * 1000),
                            "error": "response_too_large"}
                body.extend(chunk)
        payload = json.loads(body)
        if not isinstance(payload, dict):
            raise ValueError("non_object_json")
        if status >= 400 or payload.get("error"):
            return {"status": status, "latency_ms": round((time.monotonic() - started) * 1000),
                    "error": "provider_error"}
        return {"status": status, "latency_ms": round((time.monotonic() - started) * 1000), "payload": payload}
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        # Class names are sufficient to diagnose connectivity/parse failures and
        # cannot expose request URLs, query parameters, or the API key.
        return {"error": "request_failed", "error_type": type(exc).__name__,
                "latency_ms": round((time.monotonic() - started) * 1000)}


def summarize_ai(payload: dict[str, Any], fields: tuple[str, ...]) -> dict[str, Any]:
    parts = [payload[field] for field in fields if isinstance(payload.get(field), (dict, list, str))]
    content: object = parts if len(parts) != 1 else parts[0] if parts else {}
    text = strings_from_blocks(content)
    return {"answer_returned": bool(text), "claims": text, "cited_source_urls": urls_from_value(content)}


def sanitize_response(value: object) -> object:
    """Persist the complete AI response except credentials and callable request URLs."""
    if isinstance(value, dict):
        return {
            str(key): sanitize_response(item)
            for key, item in value.items()
            if str(key).casefold() not in {"api_key", "serpapi_link", "json_endpoint", "html_file"}
        }
    if isinstance(value, list):
        return [sanitize_response(item) for item in value]
    if isinstance(value, str) and "api_key=" in value.casefold():
        return "[redacted request URL]"
    return value


def run_ai_mode_experiment(client: httpx.Client, budget: Budget, api_key: str,
                           query: str, args: argparse.Namespace) -> dict[str, Any]:
    research_question = build_research_question(query)
    params = {"engine": "google_ai_mode", "q": research_question, "hl": "en"}
    if args.gl:
        params["gl"] = args.gl
    response = request(client, budget, api_key, params)
    payload = response.pop("payload", None)
    if not isinstance(payload, dict):
        return {
            "original_query": query,
            "research_question": research_question,
            "ai_mode": {**response, "answer_returned": False, "claims": [], "cited_source_urls": [],
                        "named_candidates": [], "full_ai_response": None},
        }
    summary = summarize_ai(payload, ("ai_mode", "answer", "text_blocks", "references"))
    return {
        "original_query": query,
        "research_question": research_question,
        "ai_mode": {
            **response,
            **summary,
            "named_candidates": named_candidates_from_ai_claims(summary["claims"]),
            "full_ai_response": sanitize_response(payload),
            "candidate_discovery_note": "AI Mode output is discovery-only and is not independently verified source evidence.",
        },
    }


def offline_self_test() -> None:
    interest = build_research_question("birdwatching enthusiasts in Austin USA")
    owners = build_research_question("bakery owners in Paris France")
    assert "Original user query: birdwatching enthusiasts in Austin USA" in interest
    assert "exclude teams, clubs, businesses, and events" in interest
    assert "requested geographic relationship evidence" in interest
    assert "public source URLs" in interest and "social-profile URLs" in interest
    assert "business they own or founded" in owners
    budget = Budget(1)
    assert budget.reserve() and not budget.reserve()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="Make bounded SerpApi requests; omitted by default.")
    parser.add_argument("--engine", choices=("ai_mode",), default="ai_mode")
    parser.add_argument("--query", help="Original user query for the single AI Mode experiment.")
    parser.add_argument("--self-test", action="store_true", help="Run offline prompt and budget checks only.")
    parser.add_argument("--max-requests", type=int, default=1, choices=(1,), metavar="1")
    parser.add_argument("--timeout", type=float, default=20, choices=[5, 10, 15, 20, 30])
    parser.add_argument("--gl", default=None, help="Optional two-letter Google country code.")
    parser.add_argument("--output", default="docs/private_serpapi_ai_mode_prompt_experiment.json")
    args = parser.parse_args()
    if args.self_test:
        offline_self_test()
        print("Offline prompt and request-budget checks passed. No requests made.")
        return 0
    if args.engine == "ai_mode" and not args.query:
        parser.error("--query is required with --engine ai_mode")
    if args.engine == "ai_mode" and args.max_requests != 1:
        parser.error("--engine ai_mode requires --max-requests 1")
    api_key = os.getenv("SERPAPI_API_KEY", "").strip()
    if not args.run:
        print("Dry run: pass --run to make the allowed bounded request. No requests made.")
        return 0
    if not api_key:
        print("SERPAPI_API_KEY is not configured. No requests made.")
        return 2
    budget = Budget(args.max_requests)
    with httpx.Client(timeout=httpx.Timeout(args.timeout), follow_redirects=False, trust_env=False,
                      headers={"Accept": "application/json", "User-Agent": "DxoraDiagnostic/1.0"}) as client:
        result = run_ai_mode_experiment(client, budget, api_key, args.query, args)
    successful_responses = 1 if result.get("ai_mode", {}).get("status") and not result["ai_mode"].get("error") else 0
    result.update({
        "experiment": "SerpApi AI Mode prompt experiment; not integrated into production",
        "engine": args.engine,
        "request_budget": args.max_requests,
        # A network/DNS failure can consume an attempted-call slot locally without
        # reaching SerpApi or affecting its dashboard usage.
        "api_call_attempts": budget.calls,
        "successful_provider_responses": successful_responses,
    })
    output = Path(args.output)
    if not output.name.startswith("private_") or output.suffix != ".json":
        raise SystemExit("Output must be a Git-ignored private_*.json file.")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved sanitized diagnostic to {output}; SerpApi attempts: {budget.calls}, "
          f"successful provider responses: {successful_responses}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
