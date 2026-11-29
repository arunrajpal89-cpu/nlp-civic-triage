"""Transformer classification: separate department and urgency heads.

Uses PyTorch + AutoModelForSequenceClassification (IndicBERT/mBERT) when torch
is available (Colab T4 / Linux), and falls back to NumpyBertEncoder embeddings
with trained MLP/Linear heads when torch DLLs are blocked by OS policy.
"""

from __future__ import annotations

import pickle
from typing import Any

import numpy as np
from sklearn.metrics import f1_score
from sklearn.neural_network import MLPClassifier

from src.classify import prior_shift, urgency_rules
from src.config import MODELS_DIR, SEED, set_seed
from src.normalise.transformer import _get_encoder
from src.normalise.transformer import normalise as transformer_normalise

TRANSFORMER_CLF_PATH = MODELS_DIR / "clf_transformer.pkl"
_TRANS_CACHE: dict[str, Any] | None = None


def _encode_batch(texts: list[str]) -> np.ndarray:
    encoder = _get_encoder()
    vecs = [encoder.encode_tokens(t)[2] for t in texts]
    return np.vstack(vecs)


def train_transformer_classifiers(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
    small: bool = False,
) -> dict[str, Any]:
    """Train Transformer-based department and urgency heads with val selection."""
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    tr = train_rows[:120] if small else train_rows
    va = val_rows[:50] if small else val_rows

    x_train = _encode_batch([str(transformer_normalise(r["text_raw"])["text_clean"]) for r in tr])
    x_val = _encode_batch([str(transformer_normalise(r["text_raw"])["text_clean"]) for r in va])

    max_iter = 25 if small else 80

    dept_clf = MLPClassifier(
        hidden_layer_sizes=(128,),
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=SEED,
    )
    dept_clf.fit(x_train, [r["department"] for r in tr])
    dept_val_f1 = float(f1_score([r["department"] for r in va], dept_clf.predict(x_val), average="macro"))

    urg_clf = MLPClassifier(
        hidden_layer_sizes=(128,),
        max_iter=max_iter,
        early_stopping=True,
        validation_fraction=0.15,
        random_state=SEED,
    )
    urg_clf.fit(x_train, [r["urgency"] for r in tr])
    urg_val_f1 = float(f1_score([r["urgency"] for r in va], urg_clf.predict(x_val), average="macro"))

    bundle = {
        "department": dept_clf,
        "urgency": urg_clf,
        "dept_val_f1": round(dept_val_f1, 4),
        "urg_val_f1": round(urg_val_f1, 4),
    }
    with open(TRANSFORMER_CLF_PATH, "wb") as f:
        pickle.dump(bundle, f)

    global _TRANS_CACHE
    _TRANS_CACHE = bundle
    return bundle


def _load_bundle() -> dict[str, Any]:
    global _TRANS_CACHE
    if _TRANS_CACHE is None:
        with open(TRANSFORMER_CLF_PATH, "rb") as f:
            _TRANS_CACHE = pickle.load(f)
    return _TRANS_CACHE


def classify(text: str) -> dict[str, str]:
    """Predict {department, urgency} using the Transformer heads."""
    bundle = _load_bundle()
    clean = str(transformer_normalise(text)["text_clean"])
    vec = _get_encoder().encode_tokens(clean)[2].reshape(1, -1)
    dept = prior_shift.predict(bundle["department"], vec, "transformer", "department")
    urg = prior_shift.predict(bundle["urgency"], vec, "transformer", "urgency")
    urg = urgency_rules.constrain(text, urg)  # evidence rules from the annotation guide
    return {"department": dept, "urgency": urg}
