"""Classical duplicate grouping: TF-IDF cosine similarity + metadata boost + connected components."""

from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


def _connected_components(n: int, sim_matrix: np.ndarray, threshold: float) -> list[int]:
    """Assign cluster_id (0..k-1) via connected components for similarity >= threshold."""
    visited = [False] * n
    clusters = [-1] * n
    cid = 0
    for start in range(n):
        if visited[start]:
            continue
        stack = [start]
        visited[start] = True
        while stack:
            node = stack.pop()
            clusters[node] = cid
            neighbors = np.where(sim_matrix[node] >= threshold)[0]
            for nb in neighbors:
                nb_int = int(nb)
                if not visited[nb_int]:
                    visited[nb_int] = True
                    stack.append(nb_int)
        cid += 1
    return clusters


ISSUE_BOOST = 0.15


def apply_constraints(sim: np.ndarray, records: list[dict[str, str]]) -> np.ndarray:
    """Shared by both tracks. A duplicate means the SAME physical problem, so:
    - different department                      -> similarity 0 (never merged)
    - both have a location and they differ      -> similarity 0 (never merged)
    - same issue_type                           -> +ISSUE_BOOST (capped at 1.0)
    These hard constraints also stop connected components from chaining unrelated posts.
    """
    sim = np.array(sim, dtype=np.float32, copy=True)
    n = len(records)
    meta = [
        (
            (r.get("department") or "").strip().lower(),
            (r.get("location") or "").strip().lower(),
            (r.get("issue_type") or "").strip().lower(),
        )
        for r in records
    ]
    for i in range(n):
        dep_i, loc_i, iss_i = meta[i]
        for j in range(i + 1, n):
            dep_j, loc_j, iss_j = meta[j]
            if (dep_i and dep_j and dep_i != dep_j) or (loc_i and loc_j and loc_i != loc_j):
                val = 0.0
            else:
                val = float(sim[i, j]) + (ISSUE_BOOST if iss_i and iss_i == iss_j else 0.0)
            sim[i, j] = sim[j, i] = min(1.0, val)
    return sim


def compute_similarity_matrix(records: list[dict[str, str]]) -> np.ndarray:
    """Pairwise TF-IDF (word 1-2 gram) cosine similarity + department/location/issue constraints."""
    if not records:
        return np.zeros((0, 0), dtype=np.float32)
    texts = [r.get("text_clean") or r.get("text_raw", "") for r in records]
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
    mat = vec.fit_transform(texts)
    return apply_constraints(cosine_similarity(mat), records)


def dedupe(records: list[dict[str, str]], threshold: float = 0.6) -> list[int]:
    """Group duplicate complaints using TF-IDF cosine similarity + connected components."""
    if not records:
        return []
    sim = compute_similarity_matrix(records)
    return _connected_components(len(records), sim, threshold)
