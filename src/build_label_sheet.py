"""Build a short-post labelling sheet from the raw scraped Reddit pool.

    python -m src.build_label_sheet "<path to scraped_candidates_full.csv>" [--n 160]

Text rule (verbatim, nothing paraphrased): title + body if the whole post is <= 60 words,
otherwise the title alone. Skips deleted/removed posts, posts with < 4 words, and duplicates.
Round-robins across search keywords so every department is represented, and puts posts with
Romanised Kannada or Kannada script first. The author column is dropped; PII is scrubbed.

Writes data/real/label_sheet.csv in the test-set schema with department / urgency /
annotator_1 / annotator_2 BLANK - the human labels them, then saves as data/real/test_real.csv.
"""

from __future__ import annotations

import argparse
import collections
import csv
import random
import re

from src.config import DATA_DIR, SEED
from src.io_utils import write_csv_rows
from src.normalise.classical import KANNADA_SLANG
from src.privacy import scrub_pii

COLUMNS = ["post_id", "text_raw", "location", "landmark", "issue_type", "department",
           "urgency", "source", "annotator_1", "annotator_2", "source_url"]
MAX_WORDS = 60
REMOVED = {"[removed]", "[deleted]", ""}
KANNADA_SCRIPT = re.compile(r"[ಀ-೿]")
OFF_TOPIC_SHARE = 0.15   # keep some non-civic posts on purpose: realistic "Other" examples
CIVIC = re.compile(
    r"pothole|road|footpath|water|neeru|tanker|pipe|leak|garbage|kasa|waste|trash|drain|sewage|"
    r"manhole|flood|waterlog|current|power|bescom|bwssb|bbmp|electric|transformer|wire|"
    r"streetlight|street light|signal|traffic|jam|parking|tree|park|stray|dog|noise|banner|"
    r"mosquito|dust|gundi|lake|ನೀರು|ಕಸ|ರಸ್ತೆ|ಗುಂಡಿ|ಕರೆಂಟ್|ಚರಂಡಿ", re.IGNORECASE)
PROBLEM = re.compile(
    r"pothole|gundi|broken|damaged|dug|not working|no water|neeru illa|water illa|no power|"
    r"power cut|current illa|current hogide|outage|leak|overflow|block|clogged|garbage|kasa|"
    r"dump|stink|smell|waterlog|flooded|flooding|manhole|live wire|sparking|fallen|fell|"
    r"streetlight|street light|signal|jam|stray|bite|noise|mosquito|dust|sewage|illa|aagide|"
    r"aaytu|madtilla|since|days|weeks|months|complain|complaint|fix|repair|please|pathetic|"
    r"worst|dangerous|accident|ಇಲ್ಲ|ಗುಂಡಿ|ಕಸ", re.IGNORECASE)
NOT_COMPLAINT = re.compile(
    r"local news|kannada news|selling|for sale|rent|flatmate|recommend|suggest|looking for|"
    r"anyone know|how do i|how to|where can|appreciation|election|meme|kitten|adopt|job|"
    r"hiring|wallet|passport|landlord|tenant", re.IGNORECASE)


def _complaint_score(text: str) -> int:
    return len(set(m.lower() for m in PROBLEM.findall(text))) - 3 * bool(NOT_COMPLAINT.search(text))


def _text(row: dict[str, str]) -> str:
    title = (row.get("title") or "").strip()
    body = (row.get("selftext") or "").strip()
    if body in REMOVED:
        return title
    full = f"{title}\n\n{body}"
    return full if len(full.split()) <= MAX_WORDS else title


def _code_mixed(text: str) -> bool:
    words = set(re.findall(r"[a-z]+", text.lower()))
    return bool(KANNADA_SCRIPT.search(text)) or len(words & set(KANNADA_SLANG)) >= 1


def main(pool_path: str, n: int) -> None:
    random.seed(SEED)
    with open(pool_path, encoding="utf-8-sig", newline="") as f:
        pool = list(csv.DictReader(f))

    by_kw: dict[str, list[dict[str, str]]] = collections.defaultdict(list)
    seen: set[str] = set()
    for r in pool:
        text = scrub_pii(_text(r))
        key = re.sub(r"\W+", " ", text.lower()).strip()
        if len(text.split()) < 4 or key in seen:
            continue
        seen.add(key)
        by_kw[r.get("keyword") or "?"].append({**r, "_text": text})

    for rows in by_kw.values():
        random.shuffle(rows)
        # most complaint-like first; code-mixed breaks ties
        rows.sort(key=lambda r: (-_complaint_score(r["_text"]), not _code_mixed(r["_text"])))

    def round_robin(groups: dict[str, list[dict[str, str]]], limit: int) -> list[dict[str, str]]:
        out: list[dict[str, str]] = []
        queues = {k: list(v) for k, v in sorted(groups.items())}
        while len(out) < limit and any(queues.values()):
            for k in list(queues):
                if queues[k] and len(out) < limit:
                    out.append(queues[k].pop(0))
        return out

    civic = {k: [r for r in v if CIVIC.search(r["_text"]) and _complaint_score(r["_text"]) >= 2]
             for k, v in by_kw.items()}
    other = {k: [r for r in v if not CIVIC.search(r["_text"])] for k, v in by_kw.items()}
    n_other = round(n * OFF_TOPIC_SHARE)
    picked = round_robin(civic, n - n_other) + round_robin(other, n_other)
    random.shuffle(picked)

    out = [{
        "post_id": f"R{i:03d}", "text_raw": r["_text"], "location": "", "landmark": "",
        "issue_type": "", "department": "", "urgency": "", "source": "real_reddit",
        "annotator_1": "", "annotator_2": "", "source_url": r.get("source_url", ""),
    } for i, r in enumerate(picked, start=1)]

    dest = DATA_DIR / "real" / "label_sheet.csv"
    write_csv_rows(dest, out, COLUMNS)
    words = sorted(len(r["text_raw"].split()) for r in out)
    print(f"Pool: {len(pool)} | usable short posts: {sum(map(len, by_kw.values()))} | picked: {len(out)}")
    print(f"Words per post: median {words[len(words) // 2]}, max {words[-1]}")
    print(f"Code-mixed (Romanised Kannada or script): {sum(_code_mixed(r['text_raw']) for r in out)}")
    print("Picked per keyword:", dict(collections.Counter(r.get('keyword') for r in picked)))
    print(f"Wrote {dest}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("pool")
    ap.add_argument("--n", type=int, default=160)
    args = ap.parse_args()
    main(args.pool, args.n)
