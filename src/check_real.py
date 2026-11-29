"""Validate a hand-collected real-post file before it is used as a test set.

Usage:
    python -m src.check_real data/real/test_real.csv
"""

from __future__ import annotations

import collections
import csv
import re
import sys
from pathlib import Path

from src.config import DATA_DIR, DEPARTMENTS, URGENCY_LEVELS

REQUIRED = ["post_id", "text_raw", "location", "landmark", "issue_type",
            "department", "urgency", "source", "annotator_1", "annotator_2"]
SOURCES = {"real_x", "real_reddit", "real_facebook", "real_news", "real_other", "human_written"}
PII = re.compile(r"@\w+|\b\d{10}\b|\+91|[\w.]+@[\w.]+\.\w+")


def main(path: str) -> int:
    with open(path, encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    errors, warnings = [], []

    missing = [c for c in REQUIRED if c not in (rows[0].keys() if rows else [])]
    if missing:
        print(f"ERROR: missing columns {missing}")
        return 1

    known_issues = {r["issue_type"] for r in csv.DictReader(
        open(DATA_DIR / "processed" / "complaints.csv", encoding="utf-8"))}
    seen_ids, seen_text = set(), set()
    for i, r in enumerate(rows, start=2):  # line number in the file
        t = r["text_raw"].strip()
        if not t:
            errors.append(f"line {i}: empty text_raw")
        if r["post_id"] in seen_ids:
            errors.append(f"line {i}: duplicate post_id {r['post_id']}")
        if t.lower() in seen_text:
            warnings.append(f"line {i}: duplicate text")
        seen_ids.add(r["post_id"]); seen_text.add(t.lower())
        if r["department"] not in DEPARTMENTS:
            errors.append(f"line {i}: department '{r['department']}' not in {DEPARTMENTS}")
        if r["urgency"] not in URGENCY_LEVELS:
            errors.append(f"line {i}: urgency '{r['urgency']}' not in {URGENCY_LEVELS}")
        if r["source"] not in SOURCES:
            errors.append(f"line {i}: source '{r['source']}' not in {sorted(SOURCES)}")
        if PII.search(t):
            errors.append(f"line {i}: personal data left in text (handle/phone/email): {t[:60]}")
        if r["issue_type"] and r["issue_type"] not in known_issues:
            warnings.append(f"line {i}: new issue_type '{r['issue_type']}' (fine, but not in training data)")

    n = len(rows)
    dept = collections.Counter(r["department"] for r in rows)
    print(f"Rows: {n}")
    print("Source:", dict(collections.Counter(r["source"] for r in rows)))
    print("Department:", dict(dept))
    print("Urgency:", dict(collections.Counter(r["urgency"] for r in rows)))
    print("No location:", sum(not r["location"].strip() for r in rows),
          "| Kannada script:", sum(bool(re.search(r"[ಀ-೿]", r["text_raw"])) for r in rows),
          "| Second label filled:", sum(bool(r["annotator_2"].strip()) for r in rows))

    if n < 100:
        warnings.append(f"only {n} rows - aim for 100-150")
    for d in DEPARTMENTS:
        if dept.get(d, 0) < 8:
            warnings.append(f"department '{d}' has {dept.get(d, 0)} rows - aim for >= 8")

    for w in warnings:
        print("WARN ", w)
    for e in errors:
        print("ERROR", e)
    print("RESULT:", "FAIL" if errors else "PASS", f"({len(errors)} errors, {len(warnings)} warnings)")
    return 1 if errors else 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: python -m src.check_real <file.csv>")
    sys.exit(main(sys.argv[1]))
