"""Classical template-based citizen reply drafting in the citizen's language mix."""

from __future__ import annotations

import hashlib
import re
from typing import Any

from src.classify import urgency_rules
from src.reply.style import compute_style

URGENCY_ETA: dict[str, str] = {
    "High": "within 24 hours / 24 ganteyalli",
    "Medium": "within 3 days / 3 dinadalli",
    "Low": "within a week / ondu vaaradalli",
}

STYLE_ETA: dict[str, dict[str, str]] = {
    "mostly_english": {
        "High": "within 24 hours",
        "Medium": "within 3 days",
        "Low": "within a week",
    },
    "mixed_kanglish": URGENCY_ETA,
    "mostly_kannada": {
        "High": "24 ganteyalli",
        "Medium": "3 dinadalli",
        "Low": "ondu vaaradalli",
    },
    "kannada_script": {
        "High": "24 ಗಂಟೆಯೊಳಗೆ",
        "Medium": "3 ದಿನದಲ್ಲಿ",
        "Low": "ಒಂದು ವಾರದಲ್ಲಿ",
    },
}

TEMPLATES: dict[str, list[str]] = {
    "mostly_english": [
        "Thank you for reporting the {issue} at {location}. Your complaint has been routed to {department} (Ticket #{ticket}). Our team aims to resolve it {eta}.",
        "We have logged your {issue} report for {location} under {department}, Ticket #{ticket}. Expected resolution: {eta}. Thank you for alerting us.",
        "Your complaint regarding {issue} in {location} has been assigned to {department} (Ticket #{ticket}). We will address this {eta}.",
        "Received your report on {issue} near {location}. Forwarded to {department} as Ticket #{ticket}; we target fixing it {eta}.",
    ],
    "mixed_kanglish": [
        "Namaskara! {location} alli {issue} bagge nimma complaint {department} ge forward maadiddeve. Ticket #{ticket}. {eta} olage fix maadtheve, dhanyavadagalu 🙏",
        "Nimma {location} {issue} complaint {department} ge register aagide (Ticket #{ticket}). {eta} olage team nodthare, dhanyavadagalu.",
        "Thank you! {location} hatra {issue} issue {department} ge kalsiddeve. Ticket #{ticket}. {eta} olage action thagotheve.",
        "Namaskara, {location} alli {issue} report {department} ge forward aagide, Ticket #{ticket}. {eta} olage sari maadtheve 🙏",
    ],
    "mostly_kannada": [
        "Namaskara! {location} hatra {issue} samasye bagge nimma dooru {department} ge kalsiddeve. Ticket #{ticket}. {eta} olage sari maadtheve, dhanyavadagalu 🙏",
        "{location} alli {issue} bagge nimma complaint {department} ge hogide, Ticket #{ticket}. {eta} olage kelasa maadtheve, dhanyavadagalu.",
        "Namaskara, {location} {issue} vishaya {department} ge tilisiddeve (Ticket #{ticket}). {eta} olage bega nodtheve, dhanyavadagalu 🙏",
        "{location} hatra {issue} aagide antha gottaytu. {department} ge Ticket #{ticket} kalsiddeve, {eta} olage sari aagutte.",
    ],
    "kannada_script": [
        "ನಮಸ್ಕಾರ! {location} ನಲ್ಲಿ {issue} ಕುರಿತು ನಿಮ್ಮ ದೂರನ್ನು {department} ವಿಭಾಗಕ್ಕೆ ಕಳುಹಿಸಲಾಗಿದೆ. ಟಿಕೆಟ್ #{ticket}. {eta} ಸರಿಪಡಿಸುತ್ತೇವೆ, ಧನ್ಯವಾದಗಳು 🙏",
        "{location} ಹತ್ತಿರದ {issue} ಸಮಸ್ಯೆಯನ್ನು {department} ವಿಭಾಗಕ್ಕೆ ದಾಖಲಿಸಲಾಗಿದೆ (ಟಿಕೆಟ್ #{ticket}). {eta} ಕ್ರಮ ಕೈಗೊಳ್ಳುತ್ತೇವೆ, ಧನ್ಯವಾದಗಳು.",
        "ನಮಸ್ಕಾರ, {location} ವ್ಯಾಪ್ತಿಯ {issue} ದೂರು {department} ಗೆ ತಲುಪಿದೆ. ಟಿಕೆಟ್ #{ticket}. {eta} ಪರಿಹರಿಸಲು ಪ್ರಯತ್ನಿಸುತ್ತೇವೆ 🙏",
        "{location} ನಲ್ಲಿರುವ {issue} ಬಗ್ಗೆ ತಿಳಿಸಿದ್ದಕ್ಕೆ ಧನ್ಯವಾದಗಳು. {department} ವಿಭಾಗಕ್ಕೆ ಟಿಕೆಟ್ #{ticket} ನೀಡಲಾಗಿದೆ, {eta} ಸರಿಪಡಿಸಲಾಗುವುದು.",
    ],
}

REJECTED_TEMPLATES: dict[str, str] = {
    "mostly_english": "Could you please share more details about the issue and exact location so we can route your complaint to the right team?",
    "mixed_kanglish": "Dayavittu issue mattu exact location bagge swalpa jasti detail kodi, namma team ge forward maadoke sahaya aagutte.",
    "mostly_kannada": "Dayavittu samasye mattu jaaga bagge innu swalpa vivara kodi, namma team ge kalsoke sahaya aagutte.",
    "kannada_script": "ದಯವಿಟ್ಟು ಸಮಸ್ಯೆ ಮತ್ತು ಸ್ಥಳದ ಕುರಿತು ಇನ್ನಷ್ಟು ವಿವರಗಳನ್ನು ಹಂಚಿಕೊಳ್ಳಿ, ಇದರಿಂದ ನಾವು ಸಂಬಂಧಪಟ್ಟ ವಿಭಾಗಕ್ಕೆ ದೂರನ್ನು ಕಳುಹಿಸಬಹುದು.",
}

NEEDS_REVIEW_TEMPLATES: dict[str, str] = {
    "mostly_english": "Thank you for reaching out regarding {location} ({issue}). Your message is queued for review and a staff member will check it shortly (Ticket #{ticket}).",
    "mixed_kanglish": "Nimma message ({location}, {issue}) receive aagide (Ticket #{ticket}). A staff member will check and route it to {department} shortly.",
    "mostly_kannada": "Nimma message ({location}, {issue}) bandide, Ticket #{ticket}. A staff member will check maadi {department} ge kalsuthare.",
    "kannada_script": "ನಿಮ್ಮ ಸಂದೇಶ ({location}, {issue}) ಸ್ವೀಕರಿಸಲಾಗಿದೆ (ಟಿಕೆಟ್ #{ticket}). ಸಿಬ್ಬಂದಿಯೊಬ್ಬರು ಇದನ್ನು ಪರಿಶೀಲಿಸಿ {department} ವಿಭಾಗಕ್ಕೆ ಕಳುಹಿಸುತ್ತಾರೆ.",
}

DISCUSSION_TEMPLATES: dict[str, str] = {
    "mostly_english": "Thank you for sharing your thoughts on civic matters in Bengaluru. We have noted your feedback.",
    "mixed_kanglish": "Bengaluru civic vishaya bagge nimma abhipraya hanchikondidakke dhanyavadagalu!",
    "mostly_kannada": "Namma ooru bagge nimma maathu mattu abhiprayakke dhanyavadagalu 🙏",
    "kannada_script": "ಬೆಂಗಳೂರಿನ ನಾಗರಿಕ ವಿಷಯಗಳ ಬಗ್ಗೆ ನಿಮ್ಮ ಅಭಿಪ್ರಾಯ ಹಂಚಿಕೊಂಡಿದ್ದಕ್ಕೆ ಧನ್ಯವಾದಗಳು 🙏",
}

SAFETY_ISSUES = {"open manhole", "live wire", "major pipe burst"}

# Spelling-variant groups: if citizen used one of these, preserve their exact spelling.
SPELLING_GROUPS: list[set[str]] = [
    {"neeru", "neru", "neer"},
    {"gundi", "gundii"},
    {"kasa", "kasaa"},
    {"hatra", "hatira", "htra"},
    {"aaytu", "aytu", "aithu"},
    {"tumba", "thumba"},
    {"bega", "begaa"},
    {"maadi", "madi"},
]


def _preserve_citizen_spelling(reply_text: str, citizen_text: str) -> str:
    """Replace canonical Romanised Kannada words with the exact spelling the citizen used."""
    citizen_tokens = re.findall(r"[A-Za-z]+", citizen_text.lower())
    chosen: dict[str, str] = {}
    for group in SPELLING_GROUPS:
        for tok in citizen_tokens:
            if tok in group:
                for variant in group:
                    if variant != tok:
                        chosen[variant] = tok
                break
    for variant, user_form in chosen.items():
        reply_text = re.sub(rf"\b{re.escape(variant)}\b", user_form, reply_text, flags=re.IGNORECASE)
    return reply_text


def _deterministic_index(key: str, n: int) -> int:
    digest = hashlib.sha256(key.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big") % n


def _make_ticket(post_id: str, text: str) -> str:
    if post_id:
        return post_id
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()[:6].upper()
    return f"BLR-{digest}"


def _is_safety_urgent(text: str, triage_result: dict[str, Any]) -> bool:
    if triage_result.get("urgency") != "High":
        return False
    if urgency_rules.SAFETY.search(text or ""):
        return True
    return str(triage_result.get("issue_type", "")).lower() in SAFETY_ISSUES


def fill_template(
    template: str,
    text: str,
    triage_result: dict[str, Any],
    style_name: str,
    post_id: str = "",
) -> str:
    """Fill a reply template deterministically from pipeline outputs and preserve citizen spelling."""
    loc = str(triage_result.get("location") or "").strip()
    issue = str(triage_result.get("issue_type") or "").strip()
    dept = str(triage_result.get("department") or "Other").strip()
    urg = str(triage_result.get("urgency") or "Low").strip()
    ticket = _make_ticket(post_id, text)

    if not loc:
        loc = "ನಿಮ್ಮ ಪ್ರದೇಶ" if style_name == "kannada_script" else ("nimma area" if "kannada" in style_name or "kanglish" in style_name else "your area")
    if not issue:
        issue = "ಸಮಸ್ಯೆ" if style_name == "kannada_script" else ("samasye" if "kannada" in style_name or "kanglish" in style_name else "civic issue")

    eta = STYLE_ETA.get(style_name, URGENCY_ETA).get(urg, URGENCY_ETA["Low"])
    rendered = template.format(location=loc, issue=issue, department=dept, eta=eta, ticket=ticket)

    if _is_safety_urgent(text, triage_result):
        if style_name == "kannada_script":
            rendered += " ತುರ್ತು ಸುರಕ್ಷತಾ ಸಹಾಯಕ್ಕಾಗಿ ದಯವಿಟ್ಟು BBMP ಸಹಾಯವಾಣಿ 1533 ಗೆ ಕರೆ ಮಾಡಿ."
        elif style_name in ("mixed_kanglish", "mostly_kannada"):
            rendered += " Emergency safety issue aagirodrinda BBMP helpline 1533 ge call maadi."
        else:
            rendered += " For immediate safety assistance, please call the BBMP helpline 1533."

    return _preserve_citizen_spelling(rendered, text)


def reply(text: str, triage_result: dict[str, Any], post_id: str = "") -> dict[str, Any]:
    """Draft a classical template reply matching the citizen's language mix."""
    style_info = compute_style(text, triage_result.get("lang_tags"))
    style_name = style_info["style"]
    status = str(triage_result.get("status", "ok"))

    if status == "rejected":
        text_out = REJECTED_TEMPLATES[style_name]
    elif not triage_result.get("civic_relevant", True) or triage_result.get("civic_discussion", False):
        text_out = DISCUSSION_TEMPLATES[style_name]
    elif status == "needs_review":
        text_out = fill_template(NEEDS_REVIEW_TEMPLATES[style_name], text, triage_result, style_name, post_id)
    else:
        variants = TEMPLATES[style_name]
        idx = _deterministic_index(post_id or text, len(variants))
        text_out = fill_template(variants[idx], text, triage_result, style_name, post_id)

    return {"reply": text_out, "reply_style": style_info}
