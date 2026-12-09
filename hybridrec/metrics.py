"""Top-K metrics over the full item catalogue (no sampled negatives).

Sampled metrics (rank the positive among 100 random items) can flip model
orderings, see Krichene & Rendle, "On Sampled Metrics for Item
Recommendation", KDD 2020. With ~2-4k items full ranking is cheap anyway.
"""

from __future__ import annotations

import numpy as np


def precision_at_k(rec: np.ndarray, rel: set, k: int) -> float:
    return len(set(rec[:k]) & rel) / k


def recall_at_k(rec: np.ndarray, rel: set, k: int) -> float:
    return len(set(rec[:k]) & rel) / len(rel) if rel else 0.0


def hit_at_k(rec: np.ndarray, rel: set, k: int) -> float:
    return float(bool(set(rec[:k]) & rel))


def ndcg_at_k(rec: np.ndarray, rel: set, k: int) -> float:
    gains = np.array([1.0 if i in rel else 0.0 for i in rec[:k]])
    if not gains.any():
        return 0.0
    disc = 1.0 / np.log2(np.arange(2, len(gains) + 2))
    ideal = disc[: min(len(rel), k)].sum()
    return float((gains * disc).sum() / ideal)


def ap_at_k(rec: np.ndarray, rel: set, k: int) -> float:
    hits, total = 0, 0.0
    for i, it in enumerate(rec[:k]):
        if it in rel:
            hits += 1
            total += hits / (i + 1)
    return total / min(len(rel), k) if rel else 0.0


PER_USER = {
    "precision": precision_at_k,
    "recall": recall_at_k,
    "ndcg": ndcg_at_k,
    "map": ap_at_k,
    "hit": hit_at_k,
}


def beyond_accuracy(all_recs: list[np.ndarray], item_pop: np.ndarray, n_users: int, k: int) -> dict:
    """Catalogue coverage, average recommended popularity, novelty.

    item_pop is the training interaction count per item.
    """
    recs = np.concatenate([r[:k] for r in all_recs]) if all_recs else np.array([], dtype=int)
    n_items = len(item_pop)
    p = item_pop / max(n_users, 1)
    novelty = -np.log2(np.clip(p[recs], 1e-12, None)).mean() if len(recs) else 0.0
    return {
        "coverage": len(np.unique(recs)) / n_items,
        "arp": float(item_pop[recs].mean()) if len(recs) else 0.0,  # average rec. popularity
        "novelty": float(novelty),
    }
