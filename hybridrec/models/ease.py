from __future__ import annotations

import numpy as np

from .base import Recommender


class EASE(Recommender):
    """EASE^R, Steck (WWW 2019). Closed-form item-item model.

    Surprisingly hard to beat on MovieLens-sized data and it trains in a
    second, so it's the baseline I compare everything else against.
    """

    name = "ease"

    def __init__(self, lam: float = 250.0):
        self.lam = lam

    def fit(self, train, ds):
        super().fit(train, ds)
        G = (self.X.T @ self.X).toarray().astype(np.float64)
        G[np.diag_indices_from(G)] += self.lam
        P = np.linalg.inv(G)
        B = P / (-np.diag(P))
        B[np.diag_indices_from(B)] = 0.0
        self.B = B.astype(np.float32)
        return self

    def score(self, users):
        return np.asarray(self.X[users] @ self.B)
