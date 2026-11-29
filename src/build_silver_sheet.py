"""Build a 'silver' training sheet of real posts, strictly disjoint from the real test sheet.

    python -m src.build_silver_sheet "<scraped_candidates_full.csv>" [--n 450]

Same text rule as src/build_label_sheet.py (title + body if <= 60 words, else title), but:
- excludes every post in data/real/label_sheet.csv (the test set) and near-duplicates of them,
- keeps a realistic share of non-complaints (30%), since ~45% of real posts are not complaints,
- uses a different random seed.
Writes data/real/silver_sheet.csv (post_id, text_raw). Labels go in data/real/silver_labels.csv.
"""

from __future__ import annotations

import argparse
import collections
import csv
import difflib
import random
import re

from src.build_label_sheet import CIVIC, REMOVED, _complaint_score, _text
from src.config import DATA_DIR
from src.io_utils import write_csv_rows
from src.privacy import scrub_pii

NON_COMPLAINT_SHARE = 0.30


def _key(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def main(pool_path: str, n: int) -> None:
    random.seed(7)
    with open(DATA_DIR / "real" / "label_sheet.csv", encoding="utf-8-sig") as f:
        test_keys = [_key(r["text_raw"]) for r in csv.DictReader(f)]
    test_set = set(test_keys)

    by_kw: dict[str, list[str]] = collections.defaultdict(list)
    seen: set[str] = set()
    with open(pool_path, encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f):
            if (r.get("title") or "").strip() in REMOVED:
                continue
            t = scrub_pii(_text(r))
            k = _key(t)
            if len(t.split()) < 4 or k in seen or k in test_set:
                continue
            seen.add(k)
            by_kw[r.get("keyword") or "?"].append(t)

    def near_test(t: str) -> bool:
        k = _key(t)
        return any(difflib.SequenceMatcher(None, k, tk).ratio() >= 0.9
                   for tk in test_keys if abs(len(tk) - len(k)) < 0.3 * max(len(k), 1))

    def round_robin(groups: dict[str, list[str]], limit: int) -> list[str]:
        out, queues = [], {k: list(v) for k, v in sorted(groups.items())}
        for q in queues.values():
            random.shuffle(q)
        while len(out) < limit and any(queues.values()):
            for k in list(queues):
                while queues[k] and len(out) < limit:
                    t = queues[k].pop(0)
                    if not near_test(t):
                        out.append(t)
                        break
        return out

    civic = {k: sorted((t for t in v if CIVIC.search(t) and _complaint_score(t) >= 1),
                       key=lambda t: -_complaint_score(t)) for k, v in by_kw.items()}
    other = {k: [t for t in v if not CIVIC.search(t) or _complaint_score(t) < 1] for k, v in by_kw.items()}
    n_other = round(n * NON_COMPLAINT_SHARE)
    picked = round_robin(civic, n - n_other) + round_robin(other, n_other)
    random.shuffle(picked)

    rows = [{"post_id": f"S{i:03d}", "text_raw": t} for i, t in enumerate(picked, start=1)]
    write_csv_rows(DATA_DIR / "real" / "silver_sheet.csv", rows, ["post_id", "text_raw"])
    print(f"Wrote data/real/silver_sheet.csv: {len(rows)} posts (disjoint from the {len(test_set)} test posts)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("--n", type=int, default=450)
    a = ap.parse_args()
    main(a.pool, a.n)
