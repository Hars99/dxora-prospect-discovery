"""Replay saved SerpApi AI Mode output through production lead extraction, offline.

This makes no network calls.  It proves which named AI headings are forwarded to
the same person-specific verification queries used by the endpoint; it does not
pretend fixture data is a live result.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from app.platforms.serpapi_ai import extract_ai_candidates
from app.schemas import QueryIntent
from app.services.query_service import search_component


def verification_queries(payload: dict, intent: QueryIntent) -> list[dict]:
    """Mirror the bounded query construction in search_service.verify_ai_leads."""
    place = search_component(intent.location.city or intent.location.country)
    topic = search_component(intent.search_terms[0])
    return [{"candidate": lead.name,
             "query": " ".join(part for part in (f'"{search_component(lead.name)}"', f'"{topic}"', f'"{place}"') if part)}
            for lead in extract_ai_candidates(payload)[:2]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", default="docs/private_serpapi_ai_mode_prompt_experiment.json")
    parser.add_argument("--output", default="docs/private_serpapi_ai_pipeline_replay.json")
    parser.add_argument("--query", default="Restaurant owners in Dubai UAE")
    args = parser.parse_args()
    source = json.loads(Path(args.input).read_text(encoding="utf-8"))
    payload = source["ai_mode"]["full_ai_response"]
    intent = QueryIntent(audience="restaurant owners", interest="restaurants",
                         location={"city": "Dubai", "country": "UAE"},
                         target_type="individual", search_terms=["restaurant owner"],
                         required_relationships=["owns"])
    leads = extract_ai_candidates(payload)
    result = {"offline_only": True, "query": args.query,
              "text_blocks": len(payload.get("text_blocks", [])), "references": len(payload.get("references", [])),
              "extracted_leads": [{"name": lead.name, "discovery_text": lead.discovery_text} for lead in leads],
              "verification_queries": verification_queries(payload, intent),
              "note": "Names are forwarded to verification queries, not qualified from AI text alone."}
    destination = Path(args.output)
    if not destination.name.startswith("private_"):
        raise SystemExit("Output must be a private_*.json file")
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Extracted {len(leads)} AI leads; forwarded {len(result['verification_queries'])} to bounded verification. Wrote {destination}.")


if __name__ == "__main__":
    main()
