"""Language-mix measurement for citizen replies (Kannada share, CMI, script, style class)."""

from __future__ import annotations

from typing import Any

from src.normalise.classical import normalise as classical_normalise
from src.normalise.kannada_translit import KANNADA

STYLE_LABELS: dict[str, str] = {
    "mostly_english": "Mostly English",
    "mixed_kanglish": "Kanglish",
    "mostly_kannada": "Mostly Kannada",
    "kannada_script": "Kannada script",
}


def detect_script(text: str) -> str:
    """Return 'Kannada' if text contains Kannada script characters, else 'Roman'."""
    return "Kannada" if text and KANNADA.search(text) else "Roman"


def compute_style(
    text: str,
    lang_tags: list[tuple[str, str]] | None = None,
) -> dict[str, Any]:
    """Compute Kannada share, Das & Gambäck (2014) CMI, script, and 4-way style class."""
    if lang_tags is None:
        lang_tags = list(classical_normalise(text)["lang_tags"])  # type: ignore[arg-type]

    en_count = sum(1 for _, tag in lang_tags if tag == "en")
    kn_count = sum(1 for _, tag in lang_tags if tag == "kn")
    total_lang = en_count + kn_count

    kannada_share = (kn_count / total_lang) if total_lang > 0 else 0.0
    # Das & Gambäck (2014): CMI = 100 * (1 - max(w_i) / n) for n language-tagged tokens
    cmi = (100.0 * (1.0 - max(en_count, kn_count) / total_lang)) if total_lang > 0 else 0.0
    script = detect_script(text)

    if script == "Kannada":
        style = "kannada_script"
    elif kannada_share < 0.15:
        style = "mostly_english"
    elif kannada_share <= 0.60:
        style = "mixed_kanglish"
    else:
        style = "mostly_kannada"

    pct = round(kannada_share * 100)
    if script == "Kannada":
        label = f"{STYLE_LABELS[style]} · {pct}% Kannada"
    else:
        label = f"{STYLE_LABELS[style]} · {pct}% Kannada · Roman script"

    return {
        "style": style,
        "kannada_share": round(kannada_share, 4),
        "cmi": round(cmi, 2),
        "script": script,
        "en_count": en_count,
        "kn_count": kn_count,
        "label": label,
    }
