"""Execute Dxora's five required queries against a running live API.

Do not claim these responses represent accuracy until manually checked. This script
stores only counts and platform names by default to avoid collecting personal data.
"""
import argparse
import json
import time
from pathlib import Path
import httpx

QUERIES = [
    "Football lovers in Washington DC in USA",
    "Digital marketing agency owners in New York USA",
    "Startup founders in London UK",
    "Cricket lovers in Ahmedabad India",
    "Restaurant owners in Dubai UAE",
]

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default="http://localhost:4000")
    parser.add_argument("--output", default="docs/live_metrics.json")
    args = parser.parse_args()
    out = []
    with httpx.Client(timeout=65) as client:
        for query in QUERIES:
            start = time.monotonic()
            try:
                response = client.post(args.url.rstrip("/") + "/prospect-discovery", json={"query": query})
                payload = response.json()
                out.append({"query": query, "status": response.status_code,
                    "duration_ms": round((time.monotonic()-start)*1000),
                    "total_prospects": payload.get("total_prospects"),
                    "platforms": sorted({link["platform"] for person in payload.get("prospects", [])
                        for link in person.get("social_link", [])})})
            except (httpx.HTTPError, ValueError) as exc:
                out.append({"query": query, "error": type(exc).__name__})
    target = Path(args.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2))

if __name__ == "__main__":
    main()
