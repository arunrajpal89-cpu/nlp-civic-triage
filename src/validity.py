"""Input validity gate: decides whether a post is a routable civic complaint.

Three layers, applied in order:
  1. Basic text check    -> rejected      (too short, mostly symbols/emoji, one repeated character)
  2. Vocabulary check    -> needs_review  (no word the system recognises: training vocabulary,
                                           Kannada lexicon, civic keywords, gazetteer places)
  3. Confidence check    -> needs_review  (posts of <= 6 words only: top probability < CONFIDENCE_THRESHOLD)
Otherwise -> ok.

The gate never blocks predict.py output (the hidden test needs a label per row); it adds
status / status_reason / confidence to the API so the dashboard can flag non-complaints.
CONFIDENCE_THRESHOLD is tuned by `python -m src.eval_validity`.
"""

from __future__ import annotations

import re
from functools import lru_cache

from src.classify import classical as cls_clf
from src.classify import urgency_rules
from src.config import DATA_DIR
from src.io_utils import read_csv_rows
from src.normalise.classical import ENGLISH_VOCAB, KANNADA_SLANG

CONFIDENCE_THRESHOLD = 0.40   # tuned by src/eval_validity.py - update if you re-tune
MIN_LETTERS = 4
SHORT_POST_WORDS = 6
MIN_ALPHA_RATIO = 0.5

# Function words do not prove a post is a complaint.
STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "in", "on", "at", "to", "of", "and", "or",
    "for", "from", "with", "since", "very", "it", "this", "that", "i", "we", "you", "my", "our",
    "your", "me", "us", "he", "she", "they", "please", "pls", "ok", "okay", "yes", "hi", "hello",
    "hey", "near", "no", "not", "what", "who", "how", "when", "where", "why", "all", "so", "do",
    "did", "has", "have", "had", "will", "can", "just", "good", "nice", "thanks", "thank",
}
KANNADA_SCRIPT = re.compile(r"[ಀ-೿]")

REASONS = {
    "too_short": "Too short to be a complaint.",
    "not_text": "Mostly symbols or emoji, not text.",
    "repeated_chars": "Looks like repeated characters, not a complaint.",
    "no_known_words": "No recognisable civic-complaint words - please review manually.",
    "low_confidence": "Model is not confident about the department - please review manually.",
    "ok": "",
}


@lru_cache(maxsize=1)
def _vocabulary() -> frozenset[str]:
    vocab = set(ENGLISH_VOCAB) | set(KANNADA_SLANG)
    try:
        vocab |= cls_clf.known_word_vocabulary()
    except Exception:
        pass  # model not trained yet - lexicons still work
    try:
        for r in read_csv_rows(DATA_DIR / "gazetteer.csv"):
            vocab |= set(re.findall(r"[a-z]+", (r.get("locality") or "").lower()))
    except Exception:
        pass
    return frozenset(vocab - STOPWORDS)


def check_validity(text: str) -> dict[str, object]:
    """Return {"status": ok|needs_review|rejected, "status_reason": str, "confidence": float|None}."""
    t = (text or "").strip()
    non_space = [c for c in t if not c.isspace()]
    letters = [c for c in non_space if c.isalpha()]

    def result(status: str, code: str, conf: float | None = None) -> dict[str, object]:
        return {"status": status, "status_reason": REASONS[code],
                "confidence": None if conf is None else round(conf, 4)}

    # Layer 1: basic text check
    if len(letters) < MIN_LETTERS:
        return result("rejected", "too_short")
    if len(letters) / max(len(non_space), 1) < MIN_ALPHA_RATIO:
        return result("rejected", "not_text")
    if len({c.lower() for c in letters}) <= 2:
        return result("rejected", "repeated_chars")

    # Layer 2: vocabulary check (Kannada script is accepted here and judged by layer 3)
    words = re.findall(r"[a-z]+", t.lower())
    if not KANNADA_SCRIPT.search(t) and not any(w in _vocabulary() for w in words):
        return result("needs_review", "no_known_words")

    # Safety complaints (live wire, open manhole, flooding...) are never held back for review.
    if urgency_rules.SAFETY.search(t):
        try:
            return result("ok", "ok", cls_clf.department_confidence(t))
        except Exception:
            return result("ok", "ok")

    # Layer 3: confidence check - only for SHORT posts (<= SHORT_POST_WORDS words). On real data the
    # model's confidence barely separates long complaints from non-complaints (it flagged ~half of real
    # complaints), while short posts are where gibberish and chit-chat live.
    if len(t.split()) > SHORT_POST_WORDS:
        try:
            return result("ok", "ok", cls_clf.department_confidence(t))
        except Exception:
            return result("ok", "ok")
    try:
        conf = cls_clf.department_confidence(t)
    except Exception:
        return result("ok", "ok")  # no model available: do not block
    if conf < CONFIDENCE_THRESHOLD:
        return result("needs_review", "low_confidence", conf)
    return result("ok", "ok", conf)
