"""Transformer retrieval-based citizen reply drafting.

Embeds the citizen's post with the existing MiniLM encoder (src/hf_numpy_backend.py)
and retrieves the reply template whose exemplar posts are closest in style, then
fills slots strictly from pipeline outputs (no hallucinated facts).
"""

from __future__ import annotations

from typing import Any

import numpy as np

from src.normalise.transformer import _get_encoder
from src.reply.classical import (
    DISCUSSION_TEMPLATES,
    NEEDS_REVIEW_TEMPLATES,
    REJECTED_TEMPLATES,
    TEMPLATES,
    fill_template,
)
from src.reply.style import compute_style, detect_script

# Exemplar posts paired with each (style, variant_index) template so MiniLM retrieval
# selects a template matching the citizen's tone and code-mixing style.
TEMPLATE_EXEMPLARS: list[tuple[str, int, str]] = [
    ("mostly_english", 0, "There is a huge pothole near Silk Board causing traffic delays for commuters."),
    ("mostly_english", 1, "No water supply in Whitefield for the past three days, please look into this."),
    ("mostly_english", 2, "Streetlights are not working along Indiranagar 100ft road at night."),
    ("mostly_english", 3, "Garbage has been piling up near Koramangala bus stop since Monday."),
    ("mixed_kanglish", 0, "Silk Board hatra huge pothole 3 days aaytu bikes biddhogthave please fix maadi."),
    ("mixed_kanglish", 1, "Whitefield alli 5 days inda neeru barthilla tumba problem aagide."),
    ("mixed_kanglish", 2, "HSR Layout bus stop hatra streetlight off aagide night alli tumba dark."),
    ("mixed_kanglish", 3, "Marathahalli bridge hatra kasa tumba jaasti aagide yaaru nodthilla."),
    ("mostly_kannada", 0, "namma area alli neeru barthilla tumba kashta aagide bega nodi."),
    ("mostly_kannada", 1, "raste alli gundi tumba ide makkalu biddhogthare bega sari maadi."),
    ("mostly_kannada", 2, "kasa jaasti aagide yaaru barthilla nodthilla bega kelasa maadi."),
    ("mostly_kannada", 3, "daari alli kasa haakidare tumba vasane barthide bega banni."),
    ("kannada_script", 0, "ನಮ್ಮ ಏರಿಯಾದಲ್ಲಿ ೩ ದಿನದಿಂದ ನೀರಿಲ್ಲ ದಯವಿಟ್ಟು ಬೇಗ ಸರಿಪಡಿಸಿ."),
    ("kannada_script", 1, "ರಸ್ತೆಯಲ್ಲಿ ದೊಡ್ಡ ಗುಂಡಿ ಇದೆ ವಾಹನ ಸವಾರರಿಗೆ ತುಂಬಾ ತೊಂದರೆ ಆಗುತ್ತಿದೆ."),
    ("kannada_script", 2, "ಬೀದಿ ದೀಪಗಳು ಉರಿಯುತ್ತಿಲ್ಲ ರಾತ್ರಿ ವೇಳೆ ತುಂಬಾ ಕತ್ತಲೆ ಇದೆ."),
    ("kannada_script", 3, "ಕಸದ ರಾಶಿ ತುಂಬಿ ಹೋಗಿದೆ ದಯವಿಟ್ಟು ಸ್ವಚ್ಛಗೊಳಿಸಿ."),
]

_EXEMPLAR_MATRIX: np.ndarray | None = None


def _get_exemplar_embeddings() -> np.ndarray:
    global _EXEMPLAR_MATRIX
    if _EXEMPLAR_MATRIX is None:
        enc = _get_encoder()
        vecs = [enc.encode_tokens(ex_text)[2] for _, _, ex_text in TEMPLATE_EXEMPLARS]
        _EXEMPLAR_MATRIX = np.vstack(vecs)
    return _EXEMPLAR_MATRIX


def _retrieve_template(text: str, script: str) -> tuple[str, int]:
    """Retrieve the closest (style, variant_idx) using MiniLM cosine similarity."""
    enc = _get_encoder()
    q_vec = enc.encode_tokens(text or "")[2]
    mat = _get_exemplar_embeddings()
    sims = mat @ q_vec  # both are L2-normalized by NumpyBertEncoder

    # Enforce script match: Kannada-script posts must retrieve a Kannada-script template,
    # and Roman-script posts must retrieve a Roman-script template.
    valid_indices = [
        i for i, (st, _, _) in enumerate(TEMPLATE_EXEMPLARS)
        if (st == "kannada_script") == (script == "Kannada")
    ]
    best_i = max(valid_indices, key=lambda i: float(sims[i]))
    st, var_idx, _ = TEMPLATE_EXEMPLARS[best_i]
    return st, var_idx


def reply(text: str, triage_result: dict[str, Any], post_id: str = "") -> dict[str, Any]:
    """Draft a reply by MiniLM style retrieval + slot filling from pipeline outputs."""
    style_info = compute_style(text, triage_result.get("lang_tags"))
    script = detect_script(text)
    status = str(triage_result.get("status", "ok"))

    if status == "rejected":
        style_name = "kannada_script" if script == "Kannada" else style_info["style"]
        text_out = REJECTED_TEMPLATES[style_name]
    elif not triage_result.get("civic_relevant", True) or triage_result.get("civic_discussion", False):
        style_name = "kannada_script" if script == "Kannada" else style_info["style"]
        text_out = DISCUSSION_TEMPLATES[style_name]
    elif status == "needs_review":
        style_name = "kannada_script" if script == "Kannada" else style_info["style"]
        text_out = fill_template(NEEDS_REVIEW_TEMPLATES[style_name], text, triage_result, style_name, post_id)
    else:
        style_name, var_idx = _retrieve_template(text, script)
        text_out = fill_template(TEMPLATES[style_name][var_idx], text, triage_result, style_name, post_id)

    return {"reply": text_out, "reply_style": {**style_info, "retrieved_style": style_name}}
