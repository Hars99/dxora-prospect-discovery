"""Replay private saved source hits through current evidence extraction, offline."""
import json
import argparse
from collections import Counter
from pathlib import Path

from app.schemas import QueryIntent, SourceHit
from app.services.deduplication_service import consolidate
from app.services.evidence_service import collect_evidence_candidates


def replay(input_path: Path) -> list[dict]:
    records = json.loads(input_path.read_text(encoding="utf-8"))
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list):
        raise ValueError("Expected a private evaluation object or array")
    output = []
    for record in records:
        if "intent" not in record or "source_hits" not in record:
            output.append({"query": record.get("query", ""), "replay_status": "no_saved_intent_or_hits"})
            continue
        intent = QueryIntent.model_validate(record["intent"])
        hits = [SourceHit.model_validate(hit) for hit in record["source_hits"]]
        candidates, documents = collect_evidence_candidates(hits, intent)
        prospects, _ = consolidate([c for c in candidates if c.state == "QUALIFIED"], 6)
        output.append({
            "query": record.get("query", "saved audit"), "source_hits": len(hits),
            "saved_serper_calls": record.get("metrics", {}).get("provider_calls", {}).get("serper", 0),
            "document_types": dict(Counter(doc.source_type for doc in documents)),
            "qualified": [c.model_dump(mode="json") for c in candidates if c.state == "QUALIFIED"],
            "potential": [c.model_dump(mode="json") for c in candidates if c.state == "POTENTIAL"],
            "projected_from_saved_hits": [p.model_dump(mode="json") for p in prospects],
        })
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="docs/private_final_evaluation.json")
    parser.add_argument("--output", default="docs/private_milestone2_replay.json")
    args = parser.parse_args()
    baseline = Path(args.input)
    destination = Path(args.output)
    if not destination.name.startswith("private_") or destination.suffix != ".json":
        raise SystemExit("Output must be a private_*.json file")
    result = replay(baseline)
    destination.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    for row in result:
        if row.get("replay_status"):
            print(f'{row["query"]}: {row["replay_status"]}')
            continue
        print(f'{row["query"]}: hits={row["source_hits"]}, qualified={len(row["qualified"])}, '
              f'potential={len(row["potential"])}, projected={len(row["projected_from_saved_hits"])}')
