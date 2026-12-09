from __future__ import annotations

import numpy as np

from .base import Recommender


class ImplicitALS(Recommender):
    """Weighted matrix factorisation for implicit feedback.

    Hu, Koren & Volinsky (ICDM 2008). With binary data the confidence is
    1 + alpha on observed cells and 1 elsewhere, which lets each user's
    normal equations be built from Y^T Y plus a small correction.
    """

    name = "als"

    def __init__(self, factors: int = 64, reg: float = 0.1, alpha: float = 20.0,
                 iters: int = 12, seed: int = 0):
        self.factors = factors
        self.reg = reg
        self.alpha = alpha
        self.iters = iters
        self.seed = seed

    def _solve(self, R, fixed):
        f = fixed.shape[1]
        base = fixed.T @ fixed + self.reg * np.eye(f)
        out = np.zeros((R.shape[0], f))
        for u in range(R.shape[0]):
            idx = R.indices[R.indptr[u]:R.indptr[u + 1]]
            if len(idx) == 0:
                continue
            Yi = fixed[idx]
            A = base + self.alpha * Yi.T @ Yi
            b = (1.0 + self.alpha) * Yi.sum(axis=0)
            out[u] = np.linalg.solve(A, b)
        return out

    def fit(self, train, ds):
        super().fit(train, ds)
        rng = np.random.default_rng(self.seed)
        R = self.X.tocsr()
        Rt = R.T.tocsr()
        self.U = rng.normal(0, 0.01, (self.n_users, self.factors))
        self.V = rng.normal(0, 0.01, (self.n_items, self.factors))
        for _ in range(self.iters):
            self.U = self._solve(R, self.V)
            self.V = self._solve(Rt, self.U)
        self.U = self.U.astype(np.float32)
        self.V = self.V.astype(np.float32)
        return self

    def score(self, users):
        return self.U[users] @ self.V.T
