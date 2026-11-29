"""Build the enlarged real test set (~300) and a disjoint real silver training set (~300).

    python -m src.build_real_sets "<scraped_candidates_full.csv>" "<comments_pool.csv>"

Units = short real posts (title + body if <= 60 words, else title) and reply comments.
Split is by THREAD (a post and its comments share a group), so no thread spans test and train.
- Test  = the existing 160 test posts (R001-R160, kept as-is) + ~140 new units from unused threads.
- Train = ~300 units from the remaining threads.
Each new set mixes complaint-like units with a realistic share of non-complaints.
Writes data/real/test_extra_sheet.csv and data/real/silver_sheet.csv (post_id, text_raw, source, thread).
"""

from __future__ import annotations

import argparse
import csv
import random
import re

from src.build_label_sheet import CIVIC, REMOVED, _complaint_score, _text
from src.config import DATA_DIR
from src.io_utils import write_csv_rows
from src.privacy import scrub_pii

N_TEST_EXTRA, N_TRAIN = 140, 300
COMPLAINT_SHARE_TEST, COMPLAINT_SHARE_TRAIN = 0.5, 0.6


def _key(t: str) -> str:
    return re.sub(r"\W+", " ", t.lower()).strip()


def main(posts_path: str, comments_path: str) -> None:
    random.seed(11)
    with open(DATA_DIR / "real" / "label_sheet.csv", encoding="utf-8-sig") as f:
        test_rows = list(csv.DictReader(f))
    test_threads = {m.group(1) for r in test_rows if (m := re.search(r"comments/(\w+)", r["source_url"]))}
    seen = {_key(r["text_raw"]) for r in test_rows}

    units: list[dict[str, str]] = []
    with open(posts_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if (r.get("title") or "").strip() in REMOVED or r["id"] in test_threads:
                continue
            t = scrub_pii(_text(r))
            if len(t.split()) >= 4 and _key(t) not in seen:
                seen.add(_key(t))
                units.append({"text_raw": t, "source": "real_reddit_post", "thread": r["id"]})
    with open(comments_path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t = r["text_raw"]
            if r["post_id"] in test_threads or _key(t) in seen or len(t.split()) > 60:
                continue
            seen.add(_key(t))
            units.append({"text_raw": t, "source": "real_reddit_comment", "thread": r["post_id"]})

    is_complaint = lambda u: bool(CIVIC.search(u["text_raw"])) and _complaint_score(u["text_raw"]) >= 2
    threads = sorted({u["thread"] for u in units})
    random.shuffle(threads)

    def take(pool_threads: list[str], n: int, share: float) -> tuple[list[dict[str, str]], set[str]]:
        chosen = [u for u in units if u["thread"] in set(pool_threads)]
        comp = [u for u in chosen if is_complaint(u)]
        rest = [u for u in chosen if not is_complaint(u)]
        random.shuffle(comp); random.shuffle(rest)
        n_comp = min(len(comp), round(n * share))
        picked = comp[:n_comp] + rest[: n - n_comp]
        return picked, {u["thread"] for u in picked}

    # Test gets a slice of threads first; train only sees threads not used by test.
    test_pool = threads[: len(threads) // 4]
    test_extra, used = take(test_pool, N_TEST_EXTRA, COMPLAINT_SHARE_TEST)
    train_pool = [t for t in threads if t not in set(test_pool)]
    train, _ = take(train_pool, N_TRAIN, COMPLAINT_SHARE_TRAIN)
    assert not ({u["thread"] for u in train} & ({u["thread"] for u in test_extra} | test_threads))

    def rows(us, prefix, start):
        return [{"post_id": f"{prefix}{i:03d}", **u} for i, u in enumerate(us, start=start)]

    cols = ["post_id", "text_raw", "source", "thread"]
    write_csv_rows(DATA_DIR / "real" / "test_extra_sheet.csv", rows(test_extra, "R", 161), cols)
    write_csv_rows(DATA_DIR / "real" / "silver_sheet.csv", rows(train, "S", 1), cols)
    print(f"Units: {len(units)} ({sum(u['source'].endswith('comment') for u in units)} comments) | threads: {len(threads)}")
    print(f"Test extra: {len(test_extra)} ({sum(map(is_complaint, test_extra))} complaint-like) -> R161..")
    print(f"Silver train: {len(train)} ({sum(map(is_complaint, train))} complaint-like), thread-disjoint from all test")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("posts")
    ap.add_argument("comments")
    a = ap.parse_args()
    main(a.posts, a.comments)
