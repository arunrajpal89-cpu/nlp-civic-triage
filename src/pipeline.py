"""Unified triage pipeline matching System Design Section 7.1."""

from __future__ import annotations

from typing import Any

from src.classify import classical as cls_clf
from src.classify import transformer as trn_clf
from src.extract import classical as cls_ext
from src.extract import transformer as trn_ext
from src.normalise import classical as cls_norm
from src.normalise import transformer as trn_norm
from src.privacy import scrub_pii
from src.validity import check_validity
from src.classify import discussion_filter, urgency_rules
from src.relevance import civic_terms


def relevance_enabled() -> bool:
    import os

    return os.environ.get("RELEVANCE", "1") != "0"


def triage(text: str, track: str = "classical", cluster_id: int = 0) -> dict[str, Any]:
    """Run privacy scrub -> normalise -> extract -> classify on a single post."""
    scrubbed = scrub_pii(text)
    if track == "transformer":
        norm = trn_norm.normalise(scrubbed)
        ext = trn_ext.extract(scrubbed)
        clf = trn_clf.classify(scrubbed)
    else:
        norm = cls_norm.normalise(scrubbed)
        ext = cls_ext.extract(scrubbed)
        clf = cls_clf.classify(scrubbed)

    # Civic relevance (src/relevance.py): no civic term in English / Romanised Kannada / Kannada script
    # -> not a civic issue -> Other / Low, unless the text carries safety evidence.
    terms = civic_terms(scrubbed)
    relevant = bool(terms) or bool(urgency_rules.SAFETY.search(scrubbed))
    if not relevant and relevance_enabled():
        clf = {**clf, "department": "Other", "urgency": "Low"}
    # Civic-topic discussion (opinion / news / petition) rather than a complaint -> Other / Low.
    # Conservative by design: zero-loss threshold + hard guards (src/classify/discussion_filter.py).
    discussion = relevant and relevance_enabled() and discussion_filter.is_discussion(scrubbed)
    if discussion:
        clf = {**clf, "department": "Other", "urgency": "Low"}

    return {
        "civic_relevant": relevant,
        "civic_discussion": bool(discussion),
        "civic_terms": terms,
        "text_raw": scrubbed,
        "text_clean": norm["text_clean"],
        "lang_tags": norm["lang_tags"],
        "kannada_translit": norm.get("kannada_translit", ""),
        "location": ext.get("location", ""),
        "landmark": ext.get("landmark", ""),
        "issue_type": ext.get("issue_type", ""),
        "department": clf["department"],
        "urgency": clf["urgency"],
        "cluster_id": cluster_id,
        **check_validity(scrubbed),   # status / status_reason / confidence
    }
