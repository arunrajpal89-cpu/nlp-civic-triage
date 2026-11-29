"""Merge LLM-generated augmentation batches into a NEW training file.

    python -m src.merge_augment

Reads  data/augment/aug_b*.csv  (6 columns: text_raw,location,landmark,issue_type,department,urgency)
Writes data/splits/train_aug.csv = train.csv + cleaned augmentation rows.

Never touches train.csv, val.csv, test.csv or data/real/. Rows are dropped if they:
- have an invalid department / urgency, or empty text
- duplicate each other or any existing train/val/test post
- are >= 90% similar to any val/test/real-test post (prevents test leakage)
"""

from __future__ import annotations

import collections
import csv
import difflib
import glob
import re

from src.config import DATA_DIR, DEPARTMENTS, SPLITS_DIR, URGENCY_LEVELS
from src.io_utils import read_csv_rows, write_csv_rows
from src.privacy import scrub_pii

COLUMNS = ["post_id", "text_raw", "location", "landmark", "issue_type", "department",
           "urgency", "source", "annotator_1", "annotator_2"]
LEAK_THRESHOLD = 0.90


def _norm(t: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", t.lower())).strip()


def _read_aug(path: str) -> list[dict[str, str]]:
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{(k or "").strip(): (v or "").strip() for k, v in r.items()}
                for r in csv.DictReader(f)]


def main() -> None:
    train = read_csv_rows(SPLITS_DIR / "train.csv")
    held_out = read_csv_rows(SPLITS_DIR / "val.csv") + read_csv_rows(SPLITS_DIR / "test.csv")
    real_path = DATA_DIR / "real" / "test_real.csv"
    if real_path.exists():
        with open(real_path, encoding="utf-8-sig", newline="") as f:
            held_out += list(csv.DictReader(f))
    held_norm = [_norm(r.get("text_raw", "")) for r in held_out]
    seen = {_norm(r["text_raw"]) for r in train} | set(held_norm)

    files = sorted(glob.glob(str(DATA_DIR / "augment" / "aug_b*.csv")))
    if not files:
        raise SystemExit("No data/augment/aug_b*.csv files found.")

    kept: list[dict[str, str]] = []
    dropped = collections.Counter()
    for path in files:
        for r in _read_aug(path):
            text = scrub_pii(r.get("text_raw", ""))
            n = _norm(text)
            if not n:
                dropped["empty text"] += 1
                continue
            if r.get("department") not in DEPARTMENTS or r.get("urgency") not in URGENCY_LEVELS:
                dropped["invalid label"] += 1
                continue
            if n in seen:
                dropped["duplicate"] += 1
                continue
            if any(difflib.SequenceMatcher(None, n, h).ratio() >= LEAK_THRESHOLD
                   for h in held_norm if abs(len(h) - len(n)) < 0.3 * max(len(n), 1)):
                dropped["too similar to val/test (leak guard)"] += 1
                continue
            seen.add(n)
            kept.append({
                "post_id": f"AUG_{len(kept) + 1:04d}",
                "text_raw": text,
                "location": r.get("location", ""),
                "landmark": r.get("landmark", ""),
                "issue_type": r.get("issue_type", ""),
                "department": r["department"],
                "urgency": r["urgency"],
                "source": "synthetic_llm",
                "annotator_1": "",
                "annotator_2": "",
            })

    out = SPLITS_DIR / "train_aug.csv"
    write_csv_rows(out, train + kept, COLUMNS)
    print(f"Files: {len(files)} | augmentation rows kept: {len(kept)} | dropped: {dict(dropped) or 0}")
    print(f"Wrote {out} with {len(train)} original + {len(kept)} new = {len(train) + len(kept)} rows")
    print("New rows by department:", dict(collections.Counter(r["department"] for r in kept)))
    print("New rows by urgency:", dict(collections.Counter(r["urgency"] for r in kept)))


if __name__ == "__main__":
    main()
