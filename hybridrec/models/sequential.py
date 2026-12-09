from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .base import Recommender


class MarkovNext(Recommender):
    """Next-item transitions learned from each user's training sequence.

    Pairs up to `window` steps apart are counted (with decay), rows are
    normalised, and a user is scored from their last `history` items. It's a
    session signal: "people who just watched X tend to watch Y next".
    """

    name = "sequential"

    def __init__(self, window: int = 3, history: int = 5, decay: float = 0.6):
        self.window = window
        self.history = history
        self.decay = decay

    def fit(self, train, ds):
        super().fit(train, ds)
        df = train.sort_values(["user", "ts"], kind="stable")
        items = df.item.values
        users = df.user.values
        rows, cols, vals = [], [], []
        for d in range(1, self.window + 1):
            same = users[:-d] == users[d:]
            rows.append(items[:-d][same])
            cols.append(items[d:][same])
            vals.append(np.full(same.sum(), self.decay ** (d - 1), np.float32))
        T = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                          shape=(ds.n_items, ds.n_items))
        rs = np.asarray(T.sum(axis=1)).ravel()
        rs[rs == 0] = 1.0
        self.T = (sp.diags(1.0 / rs) @ T).tocsr()
        # last `history` items per user, most recent first
        self.last = {}
        for u, grp in df.groupby("user").item:
            self.last[u] = grp.values[::-1][: self.history]
        return self

    def score(self, users):
        H = np.zeros((len(users), self.n_items), dtype=np.float32)
        for r, u in enumerate(users):
            for j, it in enumerate(self.last.get(u, [])):
                H[r, it] += self.decay ** j
        return (sp.csr_matrix(H) @ self.T).toarray()
