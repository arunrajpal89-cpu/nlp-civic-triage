"""Fetch reply comments under civic Reddit posts from the public Arctic Shift archive.

    python -m src.fetch_comments "<scraped_candidates_full.csv>" "<out_comments.csv>" [--max-posts 450]

- Only posts whose title/body contains a civic word; posts in the real TEST sheet are skipped (no leakage).
- Polite: ~1 request / 2.5 s, exponential back-off on errors/timeouts, resumable (skips posts already fetched).
- Stores comment id, parent post id and PII-scrubbed text only - never usernames.
- Keeps comments of 4-80 words that are not removed/deleted, bot-like or link-only.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import urllib.parse
import urllib.request

from src.build_label_sheet import CIVIC
from src.config import DATA_DIR
from src.privacy import scrub_pii

API = "https://arctic-shift.photon-reddit.com/api/comments/search"
HEADERS = {"User-Agent": "academic-nlp-research-client/1.0"}
SKIP = {"[removed]", "[deleted]", ""}


def _get(link_id: str, tries: int = 5) -> list[dict]:
    q = urllib.parse.urlencode({"link_id": link_id, "limit": 100, "fields": "id,body"})
    wait = 3.0
    for _ in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(f"{API}?{q}", headers=HEADERS), timeout=60) as r:
                data = json.loads(r.read().decode("utf-8"))
            if data.get("data") is not None:
                return data["data"]
        except Exception:
            pass
        time.sleep(wait)
        wait *= 2
    return []


def _clean(body: str) -> str:
    t = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", body)          # markdown links -> text
    t = re.sub(r"https?://\S+|!\[gif\]\([^)]*\)", " ", t)
    t = re.sub(r"\s+", " ", t).strip()
    return scrub_pii(t)


def main(pool: str, out: str, max_posts: int) -> None:
    with open(DATA_DIR / "real" / "label_sheet.csv", encoding="utf-8-sig") as f:
        test_ids = {re.search(r"comments/(\w+)", r["source_url"]).group(1)
                    for r in csv.DictReader(f) if re.search(r"comments/(\w+)", r.get("source_url", ""))}
    posts = []
    with open(pool, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            text = f"{r.get('title', '')} {r.get('selftext', '')}"
            if r["id"] not in test_ids and CIVIC.search(text):
                posts.append(r["id"])
    posts = list(dict.fromkeys(posts))[:max_posts]

    done = set()
    if os.path.exists(out):
        with open(out, encoding="utf-8") as f:
            done = {r["post_id"] for r in csv.DictReader(f)}
    new_file = not os.path.exists(out)
    kept = 0
    with open(out, "a", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["comment_id", "post_id", "text_raw"])
        if new_file:
            w.writeheader()
        for i, pid in enumerate(posts, 1):
            if pid in done:
                continue
            for c in _get(pid):
                body = (c.get("body") or "").strip()
                if body in SKIP or "I am a bot" in body:
                    continue
                t = _clean(body)
                if 4 <= len(t.split()) <= 80:
                    w.writerow({"comment_id": c["id"], "post_id": pid, "text_raw": t})
                    kept += 1
            if not any(True for _ in []):  # keep file flushed for resumability
                f.flush()
            if i % 25 == 0:
                print(f"{i}/{len(posts)} posts, {kept} comments kept", flush=True)
            time.sleep(2.5)
    print(f"Done: {len(posts)} civic posts queried (test posts excluded), {kept} new comments -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("out")
    ap.add_argument("--max-posts", type=int, default=450)
    a = ap.parse_args()
    main(a.pool, a.out, a.max_posts)
