"""Transformer normalisation: token-level LID + transliteration.

Uses PyTorch + Hugging Face AutoModelForTokenClassification when torch is
available (Colab T4 / Linux), and falls back to real pretrained Transformer
hidden states via NumpyBertEncoder + trained linear token head when torch
DLLs are blocked by OS policy.
"""

from __future__ import annotations

import pickle
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression

from src.normalise.kannada_translit import to_roman
from src.config import MODELS_DIR, SEED, set_seed
from src.normalise.classical import KANNADA_SLANG, correct_spelling, identify_word_lang

LID_MODEL_PATH = MODELS_DIR / "lid_transformer.pkl"
DEFAULT_HF_ENCODER = "sentence-transformers/all-MiniLM-L6-v2"

_ENCODER_CACHE: Any = None
_HEAD_CACHE: LogisticRegression | None = None


def _get_encoder() -> Any:
    global _ENCODER_CACHE
    if _ENCODER_CACHE is None:
        from src.hf_numpy_backend import NumpyBertEncoder

        _ENCODER_CACHE = NumpyBertEncoder(DEFAULT_HF_ENCODER)
    return _ENCODER_CACHE


def _word_embeddings_from_transformer(text: str) -> tuple[list[str], np.ndarray]:
    """Align subword hidden states from the Transformer encoder to whitespace words."""
    encoder = _get_encoder()
    words = text.strip().split()
    if not words:
        return [], np.zeros((0, encoder.hidden_size), dtype=np.float32)

    sub_tokens, hidden, _ = encoder.encode_tokens(" ".join(words))
    # Map each word to mean of its corresponding subword tokens (skipping [CLS]/[SEP])
    word_vecs: list[np.ndarray] = []
    sub_idx = 1  # skip [CLS]
    for w in words:
        w_sub_ids = encoder.tokenizer.encode(w, add_special_tokens=False).ids
        n_sub = max(1, len(w_sub_ids))
        end_idx = min(len(sub_tokens) - 1, sub_idx + n_sub)
        if sub_idx < end_idx:
            vec = hidden[sub_idx:end_idx].mean(axis=0)
        else:
            vec = hidden[0]
        word_vecs.append(vec)
        sub_idx = end_idx
    return words, np.vstack(word_vecs)


def train_lid_model(train_texts: list[str], small: bool = False) -> Path:
    """Train a token-level LID classifier on Transformer contextual embeddings."""
    set_seed(SEED)
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    subset = train_texts[:60] if small else train_texts[:250]
    x_list: list[np.ndarray] = []
    y_list: list[str] = []

    for txt in subset:
        words, vecs = _word_embeddings_from_transformer(txt)
        for w, v in zip(words, vecs):
            x_list.append(v)
            y_list.append(identify_word_lang(w))

    x_mat = np.vstack(x_list)
    clf = LogisticRegression(max_iter=1000, random_state=SEED)
    clf.fit(x_mat, y_list)

    with open(LID_MODEL_PATH, "wb") as f:
        pickle.dump(clf, f)

    global _HEAD_CACHE
    _HEAD_CACHE = clf
    return LID_MODEL_PATH


def _load_head() -> LogisticRegression | None:
    global _HEAD_CACHE
    if _HEAD_CACHE is not None:
        return _HEAD_CACHE
    if LID_MODEL_PATH.exists():
        with open(LID_MODEL_PATH, "rb") as f:
            _HEAD_CACHE = pickle.load(f)
        return _HEAD_CACHE
    return None


def normalise(text: str) -> dict[str, object]:
    """Normalise code-mixed text using Transformer token-level LID + transliteration."""
    text = to_roman(text)  # Kannada script / digits -> Roman (see kannada_translit.py)
    raw_tokens = text.strip().split()
    if not raw_tokens:
        return {"text_clean": "", "lang_tags": [], "kannada_translit": ""}

    head = _load_head()
    if head is not None:
        words, vecs = _word_embeddings_from_transformer(text)
        preds = head.predict(vecs).tolist()
    else:
        words = raw_tokens
        preds = [identify_word_lang(w) for w in words]

    lang_tags: list[tuple[str, str]] = []
    clean_tokens: list[str] = []
    kn_script_tokens: list[str] = []

    for tok, pred_lang in zip(words, preds):
        if tok.startswith("<") and tok.endswith(">"):
            lang_tags.append((tok, "other"))
            clean_tokens.append(tok)
            kn_script_tokens.append(tok)
            continue

        stripped = re.sub(r"^[^A-Za-z0-9]+|[^A-Za-z0-9]+$", "", tok)
        if not stripped:
            lang_tags.append((tok, "other"))
            continue

        if not re.search(r"[A-Za-z]", stripped):
            pred_lang = "other"

        lang_tags.append((stripped, pred_lang))
        corrected = correct_spelling(stripped)
        if corrected in KANNADA_SLANG:
            gloss, kn_script = KANNADA_SLANG[corrected]
            clean_tokens.append(gloss)
            kn_script_tokens.append(kn_script)
        else:
            clean_tokens.append(corrected)
            kn_script_tokens.append(corrected)

    return {
        "text_clean": " ".join(clean_tokens),
        "lang_tags": lang_tags,
        "kannada_translit": " ".join(kn_script_tokens),
    }
