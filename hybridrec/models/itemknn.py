from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Recommender


class ItemKNN(Recommender):
    """Item-item cosine similarity with shrinkage, top-k neighbours kept."""

    name = "itemknn"

    def __init__(self, k: int = 100, shrink: float = 10.0):
        self.k = k
        self.shrink = shrink

    def fit(self, train, ds):
        super().fit(train, ds)
        X = self.X.tocsc()
        co = (X.T @ X).toarray()
        norms = np.sqrt(np.diag(co))
        sim = co / (np.outer(norms, norms) + self.shrink + 1e-9)
        np.fill_diagonal(sim, 0.0)
        if self.k < sim.shape[0]:
            # keep the k largest per column
            idx = np.argpartition(-sim, self.k, axis=0)[self.k:]
            np.put_along_axis(sim, idx, 0.0, axis=0)
        self.sim = sp.csr_matrix(sim.astype(np.float32))
        return self

    def score(self, users):
        return np.asarray((self.X[users] @ self.sim).todense())
