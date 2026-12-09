from __future__ import annotations

import re

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .base import Recommender

_STOP = {"the", "a", "an", "of", "and", "in", "to", "on", "for", "la", "le", "de", "ii", "iii"}


def item_document(row) -> str:
    toks = ["genre_" + g.lower().replace("-", "_").replace("'", "") for g in row.genres]
    if row.year and not np.isnan(row.year):
        toks.append(f"decade_{int(row.year) // 10 * 10}")
    title = re.sub(r"\(\d{4}\)\s*$", "", str(row.title)).lower()
    toks += [w for w in re.findall(r"[a-z0-9]+", title) if w not in _STOP and len(w) > 2]
    if row.tags:
        toks += re.findall(r"[a-z0-9]+", row.tags)
    return " ".join(toks)


class ContentTFIDF(Recommender):
    """TF-IDF over genres, decade, title words and (for ml-latest) user tags.

    The user profile is the sum of the vectors of items they liked, so the
    score is just X @ (V V^T).
    """

    name = "content"

    def __init__(self, genre_boost: float = 2.0):
        self.genre_boost = genre_boost

    def fit(self, train, ds):
        super().fit(train, ds)
        docs = [item_document(r) for r in ds.items.itertuples()]
        self.vec = TfidfVectorizer(token_pattern=r"[a-z0-9_]+", sublinear_tf=True, min_df=1)
        V = self.vec.fit_transform(docs)
        # genres are few tokens and get drowned by tags otherwise
        vocab = self.vec.get_feature_names_out()
        boost = np.where(np.char.startswith(vocab.astype(str), "genre_"), self.genre_boost, 1.0)
        V = V.multiply(boost.reshape(1, -1)).tocsr().toarray().astype(np.float32)
        norms = np.linalg.norm(V, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.V = V / norms
        self.item_sim = self.V @ self.V.T
        np.fill_diagonal(self.item_sim, 0.0)
        return self

    def score(self, users):
        Xu = self.X[users]
        counts = np.asarray(Xu.sum(axis=1)).clip(min=1)
        return np.asarray(Xu @ self.item_sim) / counts
