"""Classical classification: word + char (2-5) TF-IDF with LogReg and LinearSVC."""

from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from src.classify import prior_shift, urgency_rules
from src.config import MODELS_DIR, SEED, set_seed
from src.normalise.classical import normalise as classical_normalise

CLASSICAL_CLF_PATH = MODELS_DIR / "clf_classical.pkl"
_CLF_CACHE: dict[str, Any] | None = None


def _build_vectorizer() -> FeatureUnion:
    return FeatureUnion(
        [
            ("word", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True, min_df=2)),
            ("char", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True, min_df=2)),
        ]
    )


def _select_best_model(
    x_train: list[str],
    y_train: list[str],
    x_val: list[str],
    y_val: list[str],
) -> tuple[Pipeline, str, float]:
    """Small grid search over LogReg and LinearSVC on validation macro-F1."""
    candidates: list[tuple[str, Any]] = [
        ("logreg_c1", LogisticRegression(C=1.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ("logreg_c3", LogisticRegression(C=3.0, max_iter=1000, class_weight="balanced", random_state=SEED)),
        ("linsvc_c05", LinearSVC(C=0.5, class_weight="balanced", random_state=SEED)),
        ("linsvc_c1", LinearSVC(C=1.0, class_weight="balanced", random_state=SEED)),
    ]
    best_pipe: Pipeline | None = None
    best_name = ""
    best_f1 = -1.0

    for name, clf in candidates:
        pipe = Pipeline([("vec", _build_vectorizer()), ("clf", clf)])
        pipe.fit(x_train, y_train)
        preds = pipe.predict(x_val)
        val_f1 = float(f1_score(y_val, preds, average="macro"))
        if val_f1 > best_f1:
            best_f1 = val_f1
            best_pipe = pipe
            best_name = name

    assert best_pipe is not None
    return best_pipe, best_name, round(best_f1, 4)


def train_classical_classifiers(
    train_rows: list[dict[str, str]],
    val_rows: list[dict[str, str]],
) -> dict[str, Any]:
    """Train and select best classical department and urgency models on val."""
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    x_train = [str(classical_normalise(r["text_raw"])["text_clean"]) for r in train_rows]
    x_val = [str(classical_normalise(r["text_raw"])["text_clean"]) for r in val_rows]

    y_train_dept = [r["department"] for r in train_rows]
    y_val_dept = [r["department"] for r in val_rows]
    dept_model, dept_name, dept_val_f1 = _select_best_model(x_train, y_train_dept, x_val, y_val_dept)

    y_train_urg = [r["urgency"] for r in train_rows]
    y_val_urg = [r["urgency"] for r in val_rows]
    urg_model, urg_name, urg_val_f1 = _select_best_model(x_train, y_train_urg, x_val, y_val_urg)

    bundle = {
        "department": dept_model,
        "urgency": urg_model,
        "dept_model_name": dept_name,
        "urg_model_name": urg_name,
        "dept_val_f1": dept_val_f1,
        "urg_val_f1": urg_val_f1,
    }
    with open(CLASSICAL_CLF_PATH, "wb") as f:
        pickle.dump(bundle, f)

    global _CLF_CACHE
    _CLF_CACHE = bundle
    return bundle


def _load_bundle() -> dict[str, Any]:
    global _CLF_CACHE
    if _CLF_CACHE is None:
        with open(CLASSICAL_CLF_PATH, "rb") as f:
            _CLF_CACHE = pickle.load(f)
    return _CLF_CACHE


def department_confidence(text: str) -> float:
    """Top-class probability of the department model (softmax of margins for LinearSVC)."""
    import numpy as np

    model = _load_bundle()["department"]
    clean = str(classical_normalise(text)["text_clean"])
    if hasattr(model, "predict_proba"):
        return float(np.max(model.predict_proba([clean])[0]))
    scores = np.asarray(model.decision_function([clean])[0], dtype=float)
    e = np.exp(scores - scores.max())
    return float(e.max() / e.sum())


def known_word_vocabulary() -> set[str]:
    """Unigrams the department model saw in training (word TF-IDF vocabulary)."""
    vec = _load_bundle()["department"].named_steps["vec"]
    word_vec = dict(vec.transformer_list)["word"]
    return {t for t in word_vec.vocabulary_ if " " not in t}


def classify(text: str) -> dict[str, str]:
    """Predict {department, urgency} using the classical TF-IDF models."""
    bundle = _load_bundle()
    clean = str(classical_normalise(text)["text_clean"])
    # Prior-shift-corrected predictions (src/classify/prior_shift.py); falls back to plain argmax.
    dept = prior_shift.predict(bundle["department"], [clean], "classical", "department")
    urg = prior_shift.predict(bundle["urgency"], [clean], "classical", "urgency")
    urg = urgency_rules.constrain(text, urg)  # evidence rules from the annotation guide
    return {"department": dept, "urgency": urg}
