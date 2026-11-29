"""Label-shift (prior-shift) correction for the department and urgency classifiers.

Problem: training data is class-balanced (1/3 High urgency, equal departments), but real posts are mostly
Low urgency and ~half non-complaints. A classifier trained on balanced data over-predicts the rare classes.

Fix (Saerens, Latinne & Decaestecker, 2002): estimate the real-world class priors with EM on UNLABELLED
real posts, then reweight every prediction by  w_c = q_c / p_c  (q = estimated real prior, p = training
prior). No test labels are used anywhere, so evaluation on the real test set stays honest.

    python -m src.classify.prior_shift --pool "<scraped_candidates_full.csv>"

Writes models/prior_shift.json. classify() in both tracks applies it automatically when present.
Disabled by default (it hurt real-post accuracy in the ablation); set env PRIOR_SHIFT=1 to enable.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
from collections import Counter
from typing import Any

import numpy as np

from src.config import DATA_DIR, MODELS_DIR, SPLITS_DIR
from src.io_utils import read_csv_rows

PRIOR_PATH = MODELS_DIR / "prior_shift.json"
SHRINK = 0.5      # fixed a priori: use halfway between training prior and EM estimate
FLOOR = 0.02      # no class prior below 2% (EM can collapse classes to 0 with miscalibrated models)
TARGETS = ("department",)   # urgency is handled by urgency_rules.py (EM was unstable for urgency)
_CACHE: dict[str, Any] | None = None


def enabled() -> bool:
    # OFF by default: the ablation (src/eval_ablation.py) showed department label-shift LOWERED real-post
    # accuracy (0.62 -> 0.50, classical). Kept for the ablation; enable with PRIOR_SHIFT=1.
    return os.environ.get("PRIOR_SHIFT", "0") == "1"


def load() -> dict[str, Any]:
    global _CACHE
    if _CACHE is None:
        _CACHE = json.loads(PRIOR_PATH.read_text(encoding="utf-8")) if PRIOR_PATH.exists() else {}
    return _CACHE


def proba(model, x) -> np.ndarray:
    """Class probabilities (softmax of margins for models without predict_proba)."""
    if hasattr(model, "predict_proba"):
        return np.asarray(model.predict_proba(x), dtype=float)
    s = np.atleast_2d(np.asarray(model.decision_function(x), dtype=float))
    e = np.exp(s - s.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def predict(model, x, track: str, target: str) -> str:
    """Prior-shift-corrected prediction for a single input."""
    classes = [str(c) for c in model.classes_]
    p = proba(model, x)[0]
    weights = weights_for(track, target) if enabled() else None
    if weights:
        p = p * np.array([weights.get(c, 1.0) for c in classes])
    return classes[int(np.argmax(p))]


def weights_for(track: str, target: str) -> dict[str, float] | None:
    """w_c = q'_c / p_c with q' = shrunk, floored EM prior."""
    entry = load().get(track, {}).get(target)
    if not entry or target not in TARGETS:
        return None
    p, q = entry["train_prior"], entry["em_prior"]
    shrunk = {c: max(FLOOR, (1 - SHRINK) * p[c] + SHRINK * q[c]) for c in p}
    total = sum(shrunk.values())
    return {c: (shrunk[c] / total) / p[c] for c in p}


def em_priors(probs: np.ndarray, train_prior: np.ndarray, iters: int = 200, tol: float = 1e-6) -> np.ndarray:
    """EM estimate of test-time class priors from unlabelled posteriors (Saerens et al., 2002)."""
    q = train_prior.copy()
    for _ in range(iters):
        adj = probs * (q / train_prior)
        adj /= adj.sum(axis=1, keepdims=True)
        q_new = adj.mean(axis=0)
        if np.abs(q_new - q).max() < tol:
            return q_new
        q = q_new
    return q


def _pool_texts(pool_path: str) -> list[str]:
    """Short real posts from the scraped pool, EXCLUDING every post in the real test sheet."""
    from src.build_label_sheet import REMOVED, _text
    from src.privacy import scrub_pii

    test_keys = set()
    sheet = DATA_DIR / "real" / "label_sheet.csv"
    if sheet.exists():
        with open(sheet, encoding="utf-8-sig") as f:
            test_keys = {re.sub(r"\W+", " ", r["text_raw"].lower()).strip() for r in csv.DictReader(f)}
    out, seen = [], set()
    with open(pool_path, encoding="utf-8-sig") as f:
        for r in csv.DictReader(f):
            if (r.get("title") or "").strip() in REMOVED:
                continue
            t = scrub_pii(_text(r))
            k = re.sub(r"\W+", " ", t.lower()).strip()
            if len(t.split()) >= 4 and k not in test_keys and k not in seen:
                seen.add(k)
                out.append(t)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", required=True, help="scraped_candidates_full.csv (unlabelled real posts)")
    args = ap.parse_args()

    from src.classify import classical, transformer
    from src.normalise.classical import normalise as cls_norm
    from src.normalise.transformer import normalise as trn_norm

    texts = _pool_texts(args.pool)
    train_file = SPLITS_DIR / ("train_aug.csv" if (SPLITS_DIR / "train_aug.csv").exists() else "train.csv")
    train = read_csv_rows(train_file)
    print(f"Unlabelled real posts (test excluded): {len(texts)} | training file: {train_file.name}")

    cls_x = [str(cls_norm(t)["text_clean"]) for t in texts]
    trn_x = transformer._encode_batch([str(trn_norm(t)["text_clean"]) for t in texts])
    bundles = {"classical": (classical._load_bundle(), cls_x), "transformer": (transformer._load_bundle(), trn_x)}

    result: dict[str, Any] = {"meta": {"method": "EM label-shift (Saerens et al. 2002), shrink=0.5, floor=0.02",
                                       "unlabelled_posts": len(texts), "train_file": train_file.name}}
    for track, (bundle, x) in bundles.items():
        result[track] = {}
        for target in ("department", "urgency"):
            model = bundle[target]
            classes = [str(c) for c in model.classes_]
            counts = Counter(r[target] for r in train)
            p = np.array([counts[c] for c in classes], dtype=float)
            p /= p.sum()
            q = em_priors(proba(model, x), p)
            result[track][target] = {"train_prior": {c: float(v) for c, v in zip(classes, p)},
                                     "em_prior": {c: float(v) for c, v in zip(classes, q)}}
            print(f"[{track}/{target}] train prior {dict(zip(classes, p.round(3)))}")
            print(f"[{track}/{target}] estimated real prior {dict(zip(classes, q.round(3)))}")
    PRIOR_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"Wrote {PRIOR_PATH}")


if __name__ == "__main__":
    main()
