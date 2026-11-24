# Manual relevance and identity audit

The API provides no evidence labels in its required public JSON, so the private audit workflow constructs A/B/C locality buckets from the observed returned location compared with the requested place. This is a **conservative approximation** of internal buckets, not a full independent location verification. Review the original source yourself.

1. Run the live API against Dxora's five cases.
2. Use `python scripts/prepare_precision_audit.py` to create `docs/private_precision_audit.csv`.
3. Visit each candidate's URL. Fill `relevant` (1/0), `identity_correct` (1/0), and `notes` (brief evidence; no private data).
4. Run `python scripts/summarize_precision_audit.py docs/private_precision_audit.csv`.
5. Report precision by A (requested city appears), B (only broad country appears), C (location unknown). Never claim 90% precision without labeling enough results.

A returned person with an unknown city must never be represented as confirmed local. A candidate with many verified social links but an incorrect name or profession fails.

No private audit CSV should be committed publicly. Sample size, source access restrictions, precision and failure cases must be stated in the README only after actually measured.
