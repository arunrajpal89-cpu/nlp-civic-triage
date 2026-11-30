"""Dynamic location resolution using gazetteer spell-check + MiniLM (BERT) nearest area."""

from __future__ import annotations

from difflib import SequenceMatcher
import re
from typing import Any

import numpy as np

from src.config import DATA_DIR
from src.io_utils import read_csv_rows

_GAZ_ROWS: list[dict[str, Any]] | None = None
_GAZ_BERT_MAT: np.ndarray | None = None


def load_gazetteer() -> list[dict[str, Any]]:
    """Dynamically load localities, coordinates, and aliases from data/gazetteer.csv."""
    global _GAZ_ROWS
    if _GAZ_ROWS is None:
        rows = read_csv_rows(DATA_DIR / "gazetteer.csv")
        parsed: list[dict[str, Any]] = []
        for r in rows:
            locality = r["locality"].strip()
            aliases = [a.strip().lower() for a in r.get("aliases", "").split("|") if a.strip()]
            if locality.lower() not in aliases:
                aliases.insert(0, locality.lower())
            parsed.append({
                "locality": locality,
                "lat": float(r["lat"]),
                "lon": float(r["lon"]),
                "aliases": aliases,
            })
        _GAZ_ROWS = parsed
    return _GAZ_ROWS


def _get_gazetteer_embeddings() -> np.ndarray:
    global _GAZ_BERT_MAT
    if _GAZ_BERT_MAT is None:
        from src.normalise.transformer import _get_encoder

        enc = _get_encoder()
        gaz = load_gazetteer()
        vecs = [
            enc.encode_tokens(f"{g['locality']} {' '.join(g['aliases'])}")[2]
            for g in gaz
        ]
        _GAZ_BERT_MAT = np.vstack(vecs)
    return _GAZ_BERT_MAT


def _spell_check_candidates(text: str) -> dict[str, float]:
    """Compute best character-similarity score per gazetteer locality against 1-3 word n-grams."""
    tokens = re.findall(r"[a-z0-9]+", (text or "").lower())
    if not tokens:
        return {}
    ngrams: list[str] = []
    for n in (1, 2, 3):
        for i in range(len(tokens) - n + 1):
            ng = " ".join(tokens[i : i + n])
            if len(ng) >= 4:
                ngrams.append(ng)

    scores: dict[str, float] = {}
    for g in load_gazetteer():
        best = 0.0
        for alias in g["aliases"]:
            if len(alias) < 3:
                continue
            for ng in ngrams:
                if abs(len(ng) - len(alias)) > 4:
                    continue
                r = SequenceMatcher(None, ng, alias).ratio()
                if r > best:
                    best = r
        scores[g["locality"]] = best
    return scores


def _bert_nearest_scores(text: str) -> dict[str, float]:
    """Compute cosine similarity between text and each gazetteer locality using MiniLM."""
    if not text or not text.strip():
        return {}
    try:
        from src.normalise.transformer import _get_encoder

        enc = _get_encoder()
        q_vec = enc.encode_tokens(text.strip())[2]
        mat = _get_gazetteer_embeddings()
        sims = mat @ q_vec
        gaz = load_gazetteer()
        return {gaz[i]["locality"]: float(sims[i]) for i in range(len(gaz))}
    except Exception:
        return {}


def resolve_location(
    text_clean: str,
    extracted_location: str = "",
    text_raw: str = "",
) -> dict[str, Any]:
    """Resolve location from gazetteer; if missing, propose spell-check + BERT nearest candidates."""
    gaz = load_gazetteer()
    by_lower = {g["locality"].lower(): g for g in gaz}
    ext_clean = (extracted_location or "").strip()
    if ext_clean and ext_clean.lower() in by_lower:
        g = by_lower[ext_clean.lower()]
        return {
            "location": g["locality"],
            "lat": g["lat"],
            "lon": g["lon"],
            "method": "exact",
            "confidence": 1.0,
            "needs_admin": False,
            "reason": "",
            "candidates": [],
        }

    probe_text = (text_clean or text_raw or "").strip()
    spell_scores = _spell_check_candidates(probe_text)
    bert_scores = _bert_nearest_scores(probe_text)

    ranked: list[dict[str, Any]] = []
    for g in gaz:
        loc = g["locality"]
        sp = spell_scores.get(loc, 0.0)
        bt = max(0.0, bert_scores.get(loc, 0.0))
        combined = max(sp, 0.55 * sp + 0.45 * bt)
        method = "spell_check" if sp >= bt else "bert_nearest"
        ranked.append({
            "locality": loc,
            "lat": g["lat"],
            "lon": g["lon"],
            "score": round(combined, 3),
            "spell_score": round(sp, 3),
            "bert_score": round(bt, 3),
            "method": method,
        })

    ranked.sort(key=lambda x: x["score"], reverse=True)
    top3 = ranked[:3]
    best = top3[0] if top3 else None

    # High-confidence spell-check match (e.g. clear typo) can auto-suggest nearest area,
    # otherwise ask admin before marking on the map.
    if best and best["spell_score"] >= 0.84:
        return {
            "location": best["locality"],
            "lat": best["lat"],
            "lon": best["lon"],
            "method": "spell_check",
            "confidence": best["score"],
            "needs_admin": False,
            "reason": f"Matched nearest area '{best['locality']}' via spell check.",
            "candidates": top3,
        }

    return {
        "location": ext_clean,
        "lat": None,
        "lon": None,
        "method": best["method"] if best else "none",
        "confidence": best["score"] if best else 0.0,
        "needs_admin": True,
        "reason": "Normalised input is not sufficient to decide the location; admin confirmation required before marking on the map.",
        "candidates": top3,
    }
