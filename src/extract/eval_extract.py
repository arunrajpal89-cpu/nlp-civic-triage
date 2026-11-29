"""Evaluate classical vs transformer entity extraction (span-level P, R, F1)."""

from __future__ import annotations

import argparse
import json

from src.config import PROCESSED_DIR, SPLITS_DIR, set_seed
from src.extract import classical, transformer
from src.io_utils import read_csv_rows


def _spans_from_bio(tokens: list[str], tags: list[str]) -> set[tuple[str, str]]:
    spans: set[tuple[str, str]] = set()
    cur_label: str | None = None
    cur_toks: list[str] = []

    def _flush() -> None:
        nonlocal cur_label, cur_toks
        if cur_label and cur_toks:
            spans.add((cur_label, " ".join(cur_toks).lower()))
        cur_label = None
        cur_toks = []

    for tok, tag in zip(tokens, tags):
        if tag.startswith("B-"):
            _flush()
            cur_label = tag[2:]
            cur_toks = [tok.lower()]
        elif tag.startswith("I-") and cur_label == tag[2:]:
            cur_toks.append(tok.lower())
        else:
            _flush()
    _flush()
    return spans


def _spans_from_dict(ext: dict[str, str]) -> set[tuple[str, str]]:
    spans: set[tuple[str, str]] = set()
    if ext.get("location"):
        spans.add(("LOCATION", ext["location"].strip().lower()))
    if ext.get("landmark"):
        spans.add(("LANDMARK", ext["landmark"].strip().lower()))
    if ext.get("issue_type"):
        spans.add(("ISSUE", ext["issue_type"].strip().lower()))
    return spans


def _prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return round(p, 4), round(r, 4), round(f1, 4)


def run_eval(small: bool = False) -> dict[str, dict[str, float]]:
    set_seed()
    test_ids = {r["post_id"] for r in read_csv_rows(SPLITS_DIR / "test.csv")}

    with open(PROCESSED_DIR / "bio_tagged.jsonl", "r", encoding="utf-8") as f:
        bio_rows = [json.loads(line) for line in f if line.strip()]

    train_bio = [r for r in bio_rows if r["post_id"] not in test_ids][:140]
    eval_bio = [r for r in bio_rows if r["post_id"] not in {x["post_id"] for x in train_bio}]
    if not eval_bio:
        eval_bio = bio_rows[140:]

    transformer.train_ner_model(train_bio, small=small)

    results: dict[str, dict[str, float]] = {}

    # Classical evaluation against gold LOCATION/LANDMARK/ISSUE spans from BIO
    tp = fp = fn = 0
    for rec in eval_bio:
        text = " ".join(rec["tokens"])
        gold = _spans_from_bio(rec["tokens"], rec["tags"])
        pred = _spans_from_dict(classical.extract(text))
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    p, r, f1 = _prf(tp, fp, fn)
    results["classical"] = {"precision": p, "recall": r, "f1": f1}
    print(f"Extraction [classical]: P={p:.4f} R={r:.4f} F1={f1:.4f}")

    # Transformer evaluation against gold BIO spans
    tp = fp = fn = 0
    for rec in eval_bio:
        text = " ".join(rec["tokens"])
        gold = _spans_from_bio(rec["tokens"], rec["tags"])
        toks, pred_tags = transformer.predict_bio_tags(text)
        pred = _spans_from_bio(toks, pred_tags)
        tp += len(gold & pred)
        fp += len(pred - gold)
        fn += len(gold - pred)
    p, r, f1 = _prf(tp, fp, fn)
    results["transformer"] = {"precision": p, "recall": r, "f1": f1}
    print(f"Extraction [transformer]: P={p:.4f} R={r:.4f} F1={f1:.4f}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--small", action="store_true")
    args = parser.parse_args()
    run_eval(small=args.small)
