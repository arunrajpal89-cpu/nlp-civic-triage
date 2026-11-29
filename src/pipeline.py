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

    return {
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
