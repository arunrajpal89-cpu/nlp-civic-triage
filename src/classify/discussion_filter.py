"""Complaint-vs-discussion filter for posts that DO mention civic topics.

Many real posts talk about civic topics without reporting a problem (opinions, news, petitions, app promos:
"pothole fixing is an urban MGNREGA", "sign this garbage petition"). This filter flags those as discussion
-> Other / Low. Design goal: NEVER remove a real complaint. Three protections:

  1. Zero-loss threshold: chosen by 5-fold cross-validation on the real silver posts so that NO complaint
     is flagged, then made stricter by a safety margin (THRESHOLD_MARGIN).
  2. Hard guards (never flagged): safety evidence, problem/duration evidence, or a personal location
     ("my area", "near our ...", "since 3 days", "no water", "not working", Kannada "illa"/"aagide", ...).
  3. Verification: python -m src.eval_relevance reports complaints lost on real and held-out posts.

    python -m src.classify.discussion_filter          # train on data/real/silver_* -> models/discussion_filter.pkl

A fresh clone (no data/real/) loads the shipped copy in data/shipped_models/, so outputs are identical.
"""

from __future__ import annotations

import csv
import os
import pickle
import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import FeatureUnion, Pipeline

from src.classify.urgency_rules import DISRUPTION, SAFETY
from src.config import DATA_DIR, MODELS_DIR, SEED
from src.normalise.kannada_translit import to_roman

MODEL_PATH = MODELS_DIR / "discussion_filter.pkl"
# Shipped copy (committed): clones cannot retrain the filter because its training posts are private,
# so they load this exact file and get identical outputs. Rebuilt by main() whenever data/real/ exists.
SHIPPED_PATH = DATA_DIR / "shipped_models" / "discussion_filter.pkl"
THRESHOLD_MARGIN = 0.05      # extra strictness below the largest zero-loss CV threshold
GRID = [round(0.05 + 0.01 * k, 2) for k in range(46)]   # 0.05 .. 0.50

# Evidence that a post REPORTS a problem: if any of these match, the post is always kept as a complaint.
REPORT = re.compile(
    r"\b(my|our|nam|namma)\s+(area|street|lane|road|house|home|building|apartment|flat|colony|layout|locality|"
    r"society|pg|gate|cross|block|ward)\b|\bnear\s+(my|our|the)\b|\bin front of\b|\bopposite\b|"
    r"\b(since|from)\s+(yesterday|morning|evening|night|last|past|\d)|\b\d+\s*(hours?|hrs?|days?|weeks?|months?)\b|"
    r"\b(today|yesterday|tonight|this morning|right now)\b|\bplease\s+(fix|help|clear|check|repair|remove)\b|"
    r"\b(complain(ed|t)?|reported|raised a complaint|sahaaya|1533|1912)\b",
    re.IGNORECASE)

_MODEL = None
_LOADED = False


def enabled() -> bool:
    return os.environ.get("DISCUSSION_FILTER", "1") != "0"


def _guarded(text: str) -> bool:
    t = f"{text} {to_roman(text)}"
    return bool(SAFETY.search(t) or DISRUPTION.search(t) or REPORT.search(t))


def _load():
    global _MODEL, _LOADED
    if not _LOADED:
        _LOADED = True
        for path in (MODEL_PATH, SHIPPED_PATH):
            if path.exists():
                with open(path, "rb") as f:
                    _MODEL = pickle.load(f)
                break
    return _MODEL


def is_discussion(text: str) -> bool:
    """True = civic-topic discussion (not a complaint). Conservative by design."""
    if not enabled() or _guarded(text):
        return False
    bundle = _load()
    if bundle is None:
        return False
    p_complaint = float(bundle["model"].predict_proba([to_roman(text)])[0][list(bundle["model"].classes_).index(1)])
    return p_complaint < bundle["threshold"]


def _pipe() -> Pipeline:
    return Pipeline([
        ("vec", FeatureUnion([("w", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
                              ("c", TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True))])),
        ("clf", LogisticRegression(C=2.0, max_iter=2000, class_weight="balanced", random_state=SEED)),
    ])


def main() -> None:
    from src.relevance import civic_terms

    real = DATA_DIR / "real"
    labels = {}
    for part in sorted(real.glob("silver_labels_part*.csv")):
        with open(part, encoding="utf-8") as f:
            labels.update({r["post_id"]: r["label"] for r in csv.DictReader(f)})
    with open(real / "silver_sheet.csv", encoding="utf-8") as f:
        rows = [(r["text_raw"], int(labels[r["post_id"]].split("|")[0] != "Other"))
                for r in csv.DictReader(f) if r["post_id"] in labels and civic_terms(r["text_raw"])]
    X, y = [to_roman(t) for t, _ in rows], np.array([c for _, c in rows])
    guarded = np.array([_guarded(t) for t, _ in rows])
    print(f"Training posts with civic words: {len(rows)} ({int(y.sum())} complaints, {int((1 - y).sum())} discussions)")

    proba = cross_val_predict(_pipe(), X, y, cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                              method="predict_proba")[:, 1]
    best = 0.0
    for th in GRID:
        flagged = (proba < th) & ~guarded
        if int((flagged & (y == 1)).sum()) == 0:
            best = th
    threshold = max(0.0, round(best - THRESHOLD_MARGIN, 2))
    flagged = (proba < threshold) & ~guarded
    print(f"Largest zero-loss CV threshold: {best} -> shipped threshold {threshold} (margin {THRESHOLD_MARGIN})")
    print(f"CV at shipped threshold: discussions caught {int((flagged & (y == 0)).sum())}/{int((y == 0).sum())}, "
          f"complaints lost {int((flagged & (y == 1)).sum())}/{int(y.sum())}")

    model = _pipe().fit(X, y)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    bundle = {"model": model, "threshold": threshold, "cv_zero_loss_threshold": best}
    SHIPPED_PATH.parent.mkdir(parents=True, exist_ok=True)
    for path in (MODEL_PATH, SHIPPED_PATH):
        with open(path, "wb") as f:
            pickle.dump(bundle, f)
    print(f"Wrote {MODEL_PATH} and the shipped copy {SHIPPED_PATH}")


if __name__ == "__main__":
    main()
