"""Do not compute misleading precision from unlabeled rows."""
import csv
import sys
from collections import defaultdict


def summarize(path: str):
    reviewed = defaultdict(list)
    with open(path, encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f):
            relevant, correct = row["relevant"].strip(), row["identity_correct"].strip()
            if relevant not in {"0", "1"} or correct not in {"0", "1"}:
                continue
            result = int(relevant == "1" and correct == "1")
            reviewed[row["bucket"]].append(result)
    for bucket in ("A", "B", "C"):
        labels = reviewed[bucket]
        if labels:
            print(f"Bucket {bucket}: n={len(labels)}, precision={sum(labels)/len(labels):.1%}")
        else:
            print(f"Bucket {bucket}: n=0, precision=not measured")
    all_reviewed = [x for items in reviewed.values() for x in items]
    print(f"Overall reviewed={len(all_reviewed)}, precision={sum(all_reviewed)/len(all_reviewed):.1%}" if all_reviewed else "Overall precision: not measured")

if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python scripts/summarize_precision_audit.py docs/private_precision_audit.csv")
    summarize(sys.argv[1])
