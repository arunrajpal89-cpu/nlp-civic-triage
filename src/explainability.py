"""Evidence-based, rule-traceable explanations for civic triage predictions.

This module deliberately does not pretend to provide SHAP/LIME feature attribution.
It reports observable phrase matches, extracted fields, and (for classical track)
the classifier's top-class score as an uncalibrated model score.
"""
from __future__ import annotations
import re
from typing import Any
from src.classify import urgency_rules


def explain(text: str, result: dict[str, Any], track: str = "classical") -> dict[str, Any]:
    raw = text or ""
    safety_hits = sorted({m.group(0) for m in urgency_rules.SAFETY.finditer(raw)}, key=str.lower)
    disruption_hits = sorted({m.group(0) for m in urgency_rules.DISRUPTION.finditer(raw)}, key=str.lower)
    evidence = []
    if safety_hits:
        evidence.append({"type": "safety", "label": "Safety-risk phrase", "matches": safety_hits})
    if disruption_hits:
        evidence.append({"type": "disruption", "label": "Service-disruption phrase", "matches": disruption_hits})
    if result.get("issue_type"):
        evidence.append({"type": "issue", "label": "Matched issue", "matches": [str(result["issue_type"])]})
    if result.get("location"):
        evidence.append({"type": "location", "label": "Recognised locality", "matches": [str(result["location"])]})
    notes = []
    if result.get("urgency") == "High" and not safety_hits:
        notes.append("No configured safety phrase was matched; verify the high-urgency prediction manually.")
    if result.get("urgency") == "Low" and (safety_hits or disruption_hits):
        notes.append("The text contains urgency-related evidence but the final prediction is Low; review recommended.")
    if track != "classical":
        model_score = None
        score_note = "Classifier score not exposed for this track."
    else:
        try:
            from src.classify.classical import department_confidence
            model_score = round(float(department_confidence(raw)), 4)
            score_note = "Uncalibrated top-class score; not a probability of correctness."
        except Exception:
            model_score = None
            score_note = "Model score unavailable."
    return {
        "evidence": evidence,
        "department_model_score": model_score,
        "score_note": score_note,
        "urgency_rule_evidence": {"safety_matches": safety_hits, "disruption_matches": disruption_hits},
        "review_notes": notes,
        "explanation_scope": "Evidence matches and extracted fields; not causal feature attribution.",
    }
