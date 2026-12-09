from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Recommender


class GraphPPR(Recommender):
    """Personalised PageRank on a user-item-genre graph.

    Plain PPR mostly rediscovers popularity (popular items have many
    in-links), so the final item scores are divided by degree**beta, the
    same trick as RP3beta (Paudel et al., TiiS 2017).
    """

    name = "graph"

    def __init__(self, restart: float = 0.3, beta: float = 0.5, genre_weight: float = 0.5,
                 iters: int = 20, batch: int = 256):
        self.restart = restart
        self.beta = beta
        self.genre_weight = genre_weight
        self.iters = iters
        self.batch = batch

    def fit(self, train, ds):
        super().fit(train, ds)
        nu, ni = ds.n_users, ds.n_items
        genres = sorted({g for gs in ds.items.genres for g in gs})
        self.genres = genres
        gidx = {g: k for k, g in enumerate(genres)}
        rows, cols = [], []
        for i, gs in enumerate(ds.items.genres):
            for g in gs:
                rows.append(i)
                cols.append(gidx[g])
        IG = sp.csr_matrix((np.full(len(rows), self.genre_weight, np.float32), (rows, cols)),
                           shape=(ni, len(genres)))
        X = self.X
        n = nu + ni + len(genres)
        A = sp.bmat([
            [None, X, None],
            [X.T, None, IG],
            [None, IG.T, None],
        ], format="csr", dtype=np.float32)
        A.resize((n, n))
        deg = np.asarray(A.sum(axis=1)).ravel()
        deg[deg == 0] = 1.0
        self.P_T = (sp.diags(1.0 / deg) @ A).T.tocsr()  # so that r_next = P_T @ r
        self.item_deg = np.asarray(X.sum(axis=0)).ravel() + 1.0
        self.IG = IG
        self.n_nodes = n
        return self

    def _ppr(self, users):
        nu, ni = self.n_users, self.n_items
        E = np.zeros((self.n_nodes, len(users)), dtype=np.float32)
        E[users, np.arange(len(users))] = 1.0
        R = E.copy()
        for _ in range(self.iters):
            R = self.restart * E + (1 - self.restart) * (self.P_T @ R)
        return R[nu:nu + ni].T

    def score(self, users):
        out = []
        for s in range(0, len(users), self.batch):
            out.append(self._ppr(users[s:s + self.batch]))
        S = np.vstack(out)
        return S / np.power(self.item_deg, self.beta)
