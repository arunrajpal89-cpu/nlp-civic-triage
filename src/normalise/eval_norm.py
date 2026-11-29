"""Evaluate classical vs transformer word-level Language ID on 100 tagged posts."""

from __future__ import annotations

import argparse
import json
import re

from src.config import PROCESSED_DIR, SPLITS_DIR, set_seed
from src.io_utils import read_csv_rows
from src.normalise import classical, transformer

LID_EVAL_PATH = PROCESSED_DIR / "lid_eval_100.jsonl"

_KN_GOLD_WORDS = set(classical.KANNADA_SLANG.keys()) | {
    "bengaluru", "koramangala", "indiranagar", "hebbal", "jayanagar",
    "malleswaram", "rajajinagar", "yelahanka", "banashankari", "vijayanagar",
    "bellandur", "sarjapur", "basavanagudi", "ulsoor", "domlur", "kengeri",
    "peenya", "yeshwanthpur", "bommanahalli", "banaswadi", "hennur",
    "thanisandra", "sadashivanagar", "lalbagh", "madiwala", "kudlu", "nagavara",
}


def _gold_lid_tag(word: str) -> str:
    if not re.search(r"[A-Za-z]", word) or (word.startswith("<") and word.endswith(">")):
        return "other"
    lw = re.sub(r"^[^A-Za-z]+|[^A-Za-z]+$", "", word).lower()
    if not lw:
        return "other"
    if lw in _KN_GOLD_WORDS:
        return "kn"
    return classical.identify_word_lang(lw)


def build_lid_eval_set() -> list[dict[str, object]]:
    """Load the frozen 100-post LID evaluation set; create it only if it does not exist.

    WARNING: the auto-created tags use classical.identify_word_lang for most words, so they are
    NOT independent gold labels. Hand-verify the tags in lid_eval_100.jsonl before reporting
    LID accuracy. The file is never overwritten once it exists.
    """
    if LID_EVAL_PATH.exists():
        with open(LID_EVAL_PATH, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]
    val_rows = read_csv_rows(SPLITS_DIR / "val.csv")[:100]
    items: list[dict[str, object]] = []
    for r in val_rows:
        tokens = r["text_raw"].split()
        tags = [_gold_lid_tag(t) for t in tokens]
        items.append({"post_id": r["post_id"], "text_raw": r["text_raw"], "tokens": tokens, "tags": tags})
    LID_EVAL_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LID_EVAL_PATH, "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(it, ensure_ascii=False) + "\n")
    return items


def run_eval(small: bool = False) -> dict[str, float]:
    set_seed()
    train_rows = read_csv_rows(SPLITS_DIR / "train.csv")
    transformer.train_lid_model([r["text_raw"] for r in train_rows], small=small)

    eval_items = build_lid_eval_set()
    results: dict[str, float] = {}

    for track_name, mod in [("classical", classical), ("transformer", transformer)]:
        correct = 0
        total = 0
        for item in eval_items:
            out = mod.normalise(str(item["text_raw"]))
            pred_tags = [t for _, t in out["lang_tags"]]  # type: ignore
            gold_tags: list[str] = item["tags"]  # type: ignore
            for p, g in zip(pred_tags, gold_tags):
                if p == g:
                    correct += 1
                total += 1
        acc = correct / total if total else 0.0
        results[track_name] = round(acc, 4)
        print(f"Normalisation LID [{track_name}]: word accuracy = {acc:.4f} ({correct}/{total})")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    run_eval(small=args.small)
