from __future__ import annotations

import time
from collections.abc import Callable

import numpy as np
import pandas as pd
import scipy.sparse as sp

from .data import Dataset
from .metrics import PER_USER, beyond_accuracy


def mask_seen(S: np.ndarray, X: sp.csr_matrix, users: np.ndarray) -> np.ndarray:
    S = S.astype(np.float32, copy=True)
    Xu = X[users].tocoo()
    S[Xu.row, Xu.col] = -np.inf
    return S


def top_k(S: np.ndarray, k: int) -> np.ndarray:
    part = np.argpartition(-S, k, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(S, part, axis=1), axis=1)
    return np.take_along_axis(part, order, axis=1)


def relevant_sets(test: pd.DataFrame) -> dict[int, set]:
    return {u: set(g.values) for u, g in test.groupby("user").item}


def evaluate(score_fn: Callable[[np.ndarray], np.ndarray], ds: Dataset, train: pd.DataFrame,
             test: pd.DataFrame, k: int = 10, batch: int = 256, return_per_user: bool = False):
    """score_fn(users) -> (len(users), n_items). Seen items are masked here."""
    X = ds.matrix(train)
    rel = relevant_sets(test)
    users = np.array(sorted(rel))
    per_user = {m: np.zeros(len(users)) for m in PER_USER}
    recs = []
    t0 = time.perf_counter()
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        S = mask_seen(score_fn(ub), X, ub)
        R = top_k(S, k)
        for r, u in enumerate(ub):
            for m, f in PER_USER.items():
                per_user[m][s + r] = f(R[r], rel[u], k)
            recs.append(R[r])
    elapsed = time.perf_counter() - t0
    pop = np.bincount(train.item.values, minlength=ds.n_items).astype(float)
    out = {f"{m}@{k}": float(v.mean()) for m, v in per_user.items()}
    out.update(beyond_accuracy(recs, pop, ds.n_users, k))
    out["score_sec"] = elapsed
    if return_per_user:
        return out, per_user, users
    return out
