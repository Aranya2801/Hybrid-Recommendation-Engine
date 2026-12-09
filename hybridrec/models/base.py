from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp

from ..data import Dataset


class Recommender:
    """Every component implements fit() and score().

    score() takes a batch of user indices and returns a dense
    (len(users), n_items) array. Higher is better. Items the user already
    has in training are masked by the caller, not here.
    """

    name = "base"

    def fit(self, train: pd.DataFrame, ds: Dataset) -> Recommender:
        self.n_users, self.n_items = ds.n_users, ds.n_items
        self.X = ds.matrix(train)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def __repr__(self):
        return f"{type(self).__name__}()"


def l2_normalize_rows(m: sp.csr_matrix) -> sp.csr_matrix:
    norms = np.sqrt(np.asarray(m.multiply(m).sum(axis=1)).ravel())
    norms[norms == 0] = 1.0
    return sp.diags(1.0 / norms) @ m
