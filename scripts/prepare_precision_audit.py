"""Locally prepare a PRIVATE manual-review CSV from five API requests.
Do not commit personal prospect names or contacts by default.
"""
import argparse
import csv
from pathlib import Path
import httpx
from run_live_checks import QUERIES

CITIES = ["Washington DC", "New York", "London", "Ahmedabad", "Dubai"]
COUNTRIES = ["USA", "USA", "UK", "India", "UAE"]


def bucket_for(location: str | None, city: str, country: str) -> str:
    if not location:
        return "C"
    if city.casefold() in location.casefold():
        return "A"
    if country.casefold() in location.casefold():
        return "B"
    return "C"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", default="http://localhost:4000")
    p.add_argument("--output", default="docs/private_precision_audit.csv")
    args = p.parse_args()
    rows = []
    with httpx.Client(timeout=70) as client:
        for index, query in enumerate(QUERIES):
            response = client.post(args.url.rstrip("/")+"/prospect-discovery", json={"query": query})
            response.raise_for_status()
            data = response.json()
            for prospect in data.get("prospects", []):
                rows.append({"query": query, "bucket": bucket_for(prospect.get("location"), CITIES[index], COUNTRIES[index]),
                    "name": prospect["name"], "location": prospect.get("location") or "",
                    "source_link": prospect.get("social_link", [{}])[0].get("link", ""),
                    "relevant": "", "identity_correct": "", "notes": ""})
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["query", "bucket", "name", "location", "source_link", "relevant", "identity_correct", "notes"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Created local audit template ({len(rows)} prospects): {path}")

if __name__ == "__main__":
    main()
