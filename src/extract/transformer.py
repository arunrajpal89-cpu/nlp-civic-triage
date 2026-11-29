"""Transformer entity extraction: BIO token classifier for LOCATION, LANDMARK, ISSUE."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.config import MODELS_DIR, PROCESSED_DIR, SEED, set_seed
from src.extract.classical import extract as classical_fallback_extract
from src.normalise.transformer import _word_embeddings_from_transformer

NER_MODEL_PATH = MODELS_DIR / "ner_transformer.pkl"
_NER_HEAD_CACHE: LogisticRegression | None = None


def train_ner_model(bio_records: list[dict[str, Any]], small: bool = False) -> Path:
    """Train a BIO token classifier on Transformer contextual embeddings."""
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    subset = bio_records[:50] if small else bio_records

    x_list: list[np.ndarray] = []
    y_list: list[str] = []

    for rec in subset:
        tokens = rec["tokens"]
        tags = rec["tags"]
        _, vecs = _word_embeddings_from_transformer(" ".join(tokens))
        for v, tag in zip(vecs, tags):
            x_list.append(v)
            y_list.append(tag)

    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(np.vstack(x_list), y_list)

    with open(NER_MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)

    global _NER_HEAD_CACHE
    _NER_HEAD_CACHE = clf
    return NER_MODEL_PATH


def _load_ner_head() -> LogisticRegression | None:
    global _NER_HEAD_CACHE
    if _NER_HEAD_CACHE is not None:
        return _NER_HEAD_CACHE
    if NER_MODEL_PATH.exists():
        with open(NER_MODEL_PATH, "rb") as f:
            _NER_HEAD_CACHE = pickle.load(f)
        return _NER_HEAD_CACHE
    return None


def _decode_bio(tokens: list[str], tags: list[str]) -> dict[str, str]:
    spans: dict[str, list[str]] = {"LOCATION": [], "LANDMARK": [], "ISSUE": []}
    current_label: str | None = None
    current_tokens: list[str] = []

    def _flush() -> None:
        nonlocal current_label, current_tokens
        if current_label and current_tokens and not spans[current_label]:
            spans[current_label] = current_tokens
        current_label = None
        current_tokens = []

    for tok, tag in zip(tokens, tags):
        if tag.startswith("B-"):
            _flush()
            current_label = tag[2:]
            current_tokens = [tok]
        elif tag.startswith("I-") and current_label == tag[2:]:
            current_tokens.append(tok)
        else:
            _flush()
    _flush()

    return {
        "location": " ".join(spans["LOCATION"]),
        "landmark": " ".join(spans["LANDMARK"]),
        "issue_type": " ".join(spans["ISSUE"]),
    }


def predict_bio_tags(text: str) -> tuple[list[str], list[str]]:
    head = _load_ner_head()
    if head is None:
        tokens = text.strip().split()
        return tokens, ["O"] * len(tokens)
    tokens, vecs = _word_embeddings_from_transformer(text)
    if len(tokens) == 0:
        return [], []
    tags = head.predict(vecs).tolist()
    return tokens, tags


def extract(text: str) -> dict[str, str]:
    """Extract {location, landmark, issue_type} using the Transformer BIO tagger."""
    head = _load_ner_head()
    if head is None:
        return classical_fallback_extract(text)
    tokens, tags = predict_bio_tags(text)
    return _decode_bio(tokens, tags)
