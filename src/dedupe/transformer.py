"""Transformer duplicate grouping: sentence-embedding cosine similarity + metadata boost."""

from __future__ import annotations

import numpy as np

from src.dedupe.classical import _connected_components, apply_constraints
from src.normalise.transformer import _get_encoder


def compute_similarity_matrix(records: list[dict[str, str]]) -> np.ndarray:
    """Compute pairwise sentence-embedding cosine similarity with location + issue boost."""
    if not records:
        return np.zeros((0, 0), dtype=np.float32)
    encoder = _get_encoder()
    texts = [r.get("text_clean") or r.get("text_raw", "") for r in records]
    embs = np.vstack([encoder.encode_tokens(t)[2] for t in texts]).astype(np.float32)
    # Sentence embeddings are anisotropic: unrelated posts score ~0.78 cosine. Centre on the
    # corpus mean and re-normalise so cosine spreads over a meaningful range.
    if len(embs) > 2:
        embs = embs - embs.mean(axis=0, keepdims=True)
    embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9
    sim = np.clip(embs @ embs.T, 0.0, 1.0)
    return apply_constraints(sim, records)


def dedupe(records: list[dict[str, str]], threshold: float = 0.6) -> list[int]:
    """Group duplicate complaints using sentence-embedding cosine similarity."""
    if not records:
        return []
    sim = compute_similarity_matrix(records)
    return _connected_components(len(records), sim, threshold)
