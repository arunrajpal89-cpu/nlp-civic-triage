"""Evidence-constrained urgency, derived from data/annotation_guide.md (not tuned on any test set).

Guide definitions:
  High   = immediate safety risk (open manhole, live wire, exposed cable, road collapse, heavy flooding,
           fallen tree/pole, transformer fire) or a major junction / many people affected
           (whole area, gridlock, road blocked, signal outage, main pipe burst, sewage in drinking water)
  Medium = service disruption lasting more than 2 days (no water, streetlights off, garbage uncollected,
           recurring problem)
  Low    = nuisance / minor / cosmetic / unspecified

The classifier's urgency is kept only if the text contains evidence for it:
  predicted High   without safety evidence      -> Medium (if disruption evidence) else Low
  predicted Medium without disruption evidence  -> Low   (unless safety evidence -> keep Medium)
  predicted Low                                  -> Low (never escalated here; predict.py's safety net
                                                    escalates life-safety phrases separately)
Why: trained on class-balanced synthetic data, both tracks predicted High ~4x too often on real posts.
Set env URGENCY_RULES=0 to disable (for before/after comparisons).
"""

from __future__ import annotations

import os
import re

from src.normalise.kannada_translit import to_roman

SAFETY = re.compile(
    r"live\s*wire|exposed\s*(?:wire|cable)|hanging\s*wire|dangling|sparking|spark|short\s*circuit|"
    r"electrocut|shock|transformer\s*(?:fire|burst|blast)|fire|smoke|manhole\s*(?:open|lid)|open\s*manhole|"
    r"uncovered|without\s*(?:a\s*)?(?:proper\s*)?cover|collapse|cave[-\s]?in|sinkhole|crater|fell|fallen|"
    r"falling|about\s*to\s*fall|accident|injur|hurt|bleed|died|death|dangerous|danger|hazard|risk|"
    r"flood|waterlog|underwater|knee[-\s]deep|stuck|skid|bite|bitten|attack|"
    r"bidd\w*|bhaya|ಅಪಾಯ|"
    # guide: "many people / major arterial junction affected" (e.g. signal outage at a junction)
    r"whole\s+\w+(?:\s+\w+)?\s+area|entire\s+area|gridlock|road\s*block|signal\s*(?:off|outage|dead)|"
    r"main\s*pipe|major\s*pipe|"
    # health risk: sewage in drinking water
    r"sewage\s*mix|contaminat|"
    r"urgent|emergency",
    re.IGNORECASE)
DISRUPTION = re.compile(
    r"no\s*(?:water|power|electricity|current)|without\s*(?:water|power)|power\s*cut|outage|blackout|"
    r"current\s*illa|neeru\s*illa|water\s*illa|not\s*working|not\s*collected|uncollected|not\s*cleared|"
    r"overflow|clogged|block(?:ed|age)?|leak|burst|stagnant|stink|smell|since|for\s*\d+\s*(?:day|week|month)|"
    r"\d+\s*(?:day|week|month)s?|days|weeks|months|daily|every\s*day|frequent|again|still|recurring|"
    r"inda|aaytu|aagide|madilla|madthilla|ಇಲ್ಲ|"
    # Kannada time words and fused negation (also reached via transliteration: ೩ ದಿನ -> "3 dina")
    r"dina|divasa|vaara|tingal|illa\b",
    re.IGNORECASE)


def enabled() -> bool:
    return os.environ.get("URGENCY_RULES", "1") != "0"


def constrain(text: str, urgency: str) -> str:
    if not enabled():
        return urgency
    text = f"{text} {to_roman(text)}"          # match Kannada script via its Roman form too
    safety, disruption = bool(SAFETY.search(text)), bool(DISRUPTION.search(text))
    if urgency == "High" and not safety:
        return "Medium" if disruption else "Low"
    if urgency == "Medium" and not (disruption or safety):
        return "Low"
    return urgency
