"""Blending component scores.

Two ways to combine the components:

* `WeightedHybrid`: normalise each component's scores per user, then a
  weighted sum. Weights are searched on a temporal validation split.
* `StackedHybrid`: a small gradient-boosted ranker over the candidates the
  components put in their top-N, trained on the validation split.

Normalisation turned out to be the biggest single choice. Raw scores live on completely
different scales (EASE ~[-1, 2], PPR ~1e-4, ALS ~[0, 1.2]) and min-max is
sensitive to a single outlier item. See normalisation() in experiments/analysis.py.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

from .data import Dataset
from .evaluate import mask_seen, relevant_sets, top_k
from .metrics import ndcg_at_k
from .models.base import Recommender


def normalise(S: np.ndarray, how: str) -> np.ndarray:
    """Row-wise normalisation that ignores -inf (already-seen items)."""
    S = S.astype(np.float32, copy=True)
    finite = np.isfinite(S)
    Sf = np.where(finite, S, np.nan)
    if how == "minmax":
        lo = np.nanmin(Sf, axis=1, keepdims=True)
        hi = np.nanmax(Sf, axis=1, keepdims=True)
        out = (Sf - lo) / np.where(hi - lo > 0, hi - lo, 1.0)
    elif how == "zscore":
        mu = np.nanmean(Sf, axis=1, keepdims=True)
        sd = np.nanstd(Sf, axis=1, keepdims=True)
        out = (Sf - mu) / np.where(sd > 0, sd, 1.0)
    elif how == "rank":
        # 1 for the best unseen item, falls off like 1/log2(rank+1)
        order = np.argsort(-np.where(finite, S, -np.inf), axis=1)
        ranks = np.empty_like(order)
        np.put_along_axis(ranks, order, np.arange(S.shape[1])[None, :], axis=1)
        out = 1.0 / np.log2(ranks + 2.0)
    elif how == "none":
        out = Sf
    else:
        raise ValueError(how)
    return np.where(finite, out, -np.inf).astype(np.float32)


class WeightedHybrid(Recommender):
    name = "hybrid"

    def __init__(self, components: dict[str, Recommender], weights: dict[str, float] | None = None,
                 norm: str = "zscore", pop_penalty: float = 0.0):
        self.components = components
        self.weights = weights or {c: 1.0 / len(components) for c in components}
        self.norm = norm
        self.pop_penalty = pop_penalty

    def fit(self, train: pd.DataFrame, ds: Dataset, prefit: bool = False):
        """prefit=True reuses components that were already fit on `train`."""
        super().fit(train, ds)
        if not prefit:
            for c in self.components.values():
                c.fit(train, ds)
        pop = np.log1p(np.bincount(train.item.values, minlength=ds.n_items).astype(np.float32))
        self.log_pop = (pop - pop.mean()) / (pop.std() + 1e-9)
        return self

    def component_scores(self, users: np.ndarray) -> dict[str, np.ndarray]:
        return {name: normalise(mask_seen(c.score(users), self.X, users), self.norm)
                for name, c in self.components.items()}

    def blend(self, parts: dict[str, np.ndarray], weights: dict[str, float] | None = None) -> np.ndarray:
        w = weights or self.weights
        S = sum(w.get(n, 0.0) * np.where(np.isfinite(p), p, 0.0) for n, p in parts.items())
        if self.pop_penalty:
            S = S - self.pop_penalty * self.log_pop[None, :]
        seen = ~np.isfinite(next(iter(parts.values())))
        S[seen] = -np.inf
        return S

    def score(self, users):
        return self.blend(self.component_scores(users))

    # ------------------------------------------------------------------
    def tune(self, val: pd.DataFrame, k: int = 10, n_random: int = 300, refine_rounds: int = 3,
             seed: int = 0, verbose: bool = False) -> dict:
        """Random search over the simplex, then coordinate refinement.

        Call after fit() on the inner training split. Picks weights that
        maximise mean NDCG@k on `val`. Component scores are computed once and
        cached, so each candidate weight vector is just a few matrix adds.
        """
        rel = relevant_sets(val)
        users = np.array(sorted(rel))
        parts = self.component_scores(users)
        names = list(self.components)
        rels = [rel[u] for u in users]

        def objective(wvec):
            R = top_k(self.blend(parts, dict(zip(names, wvec))), k)
            return float(np.mean([ndcg_at_k(R[i], rels[i], k) for i in range(len(users))]))

        rng = np.random.default_rng(seed)
        best_w = np.full(len(names), 1.0 / len(names))
        best = objective(best_w)
        # include each component on its own as a candidate too
        cands = list(np.eye(len(names))) + list(rng.dirichlet(np.full(len(names), 0.5), n_random))
        for w in cands:
            v = objective(w)
            if v > best:
                best, best_w = v, w
        grid = [0.0, 0.5, 0.75, 1.25, 1.5, 2.0]
        for r in range(refine_rounds):
            improved = False
            for j in range(len(names)):
                for f in grid:
                    w = best_w.copy()
                    w[j] = w[j] * f if w[j] > 0 else 0.05 * f
                    if w.sum() == 0:
                        continue
                    w = w / w.sum()
                    v = objective(w)
                    if v > best + 1e-6:
                        best, best_w, improved = v, w, True
            if verbose:
                print(f"  refine round {r}: val ndcg@{k}={best:.4f}")
            if not improved:
                break
        self.weights = dict(zip(names, map(float, best_w)))
        self.val_ndcg_ = best
        return self.weights

    # ------------------------------------------------------------------
    def contributions(self, user: int, items: np.ndarray) -> pd.DataFrame:
        """Per-component weighted contribution for each item, for explanations."""
        parts = self.component_scores(np.array([user]))
        rows = {n: self.weights.get(n, 0.0) * np.nan_to_num(p[0, items], neginf=0.0)
                for n, p in parts.items()}
        df = pd.DataFrame(rows, index=items)
        if self.pop_penalty:
            df["popularity_penalty"] = -self.pop_penalty * self.log_pop[items]
        return df


class StackedHybrid(Recommender):
    """Learning-to-rank on top of the components.

    For every validation user we take the union of each component's top-N
    unseen items as candidates. Features are the normalised component scores
    plus per-component reciprocal rank and item log-popularity; the label is
    whether the item shows up in the user's validation period. A
    HistGradientBoostingClassifier is trained on that.

    At test time the components are refit on the full training data and the
    classifier scores the new candidates. Items outside every component's
    top-N get -inf, which is fine for top-10 metrics.
    """

    name = "stacked"

    def __init__(self, components: dict[str, Recommender], n_cand: int = 50, seed: int = 0):
        self.components = components
        self.n_cand = n_cand
        self.seed = seed

    def _features(self, users):
        raw = {n: mask_seen(c.score(users), self.X, users) for n, c in self.components.items()}
        z = {n: normalise(s, "zscore") for n, s in raw.items()}
        rk = {n: normalise(s, "rank") for n, s in raw.items()}
        cand = np.zeros_like(next(iter(raw.values())), dtype=bool)
        for s in raw.values():
            idx = top_k(s, self.n_cand)
            np.put_along_axis(cand, idx, True, axis=1)
        feats = [z[n] for n in self.components] + [rk[n] for n in self.components]
        return feats, cand

    def _rows(self, users):
        feats, cand = self._features(users)
        r, c = np.nonzero(cand)
        F = np.stack([np.nan_to_num(f[r, c], neginf=-5.0) for f in feats]
                     + [self.log_pop[c]], axis=1)
        return F, r, c

    def attach(self, components: dict[str, Recommender], train, ds):
        """Use components that are already fit on `train`."""
        self.components = components
        Recommender.fit(self, train, ds)
        self.log_pop = np.log1p(np.bincount(train.item.values, minlength=ds.n_items)).astype(np.float32)
        return self

    def fit(self, train, ds):
        """Fits the components only. Call train_ranker(val) next."""
        for comp in self.components.values():
            comp.fit(train, ds)
        return self.attach(self.components, train, ds)

    def train_ranker(self, val: pd.DataFrame):
        rel = relevant_sets(val)
        users = np.array(sorted(rel))
        Fs, ys = [], []
        for s in range(0, len(users), 256):
            ub = users[s:s + 256]
            F, r, c = self._rows(ub)
            y = np.array([c[k] in rel[ub[r[k]]] for k in range(len(c))], dtype=np.int8)
            Fs.append(F)
            ys.append(y)
        F, y = np.vstack(Fs), np.concatenate(ys)
        self.clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05,
                                                  max_leaf_nodes=31, random_state=self.seed)
        self.clf.fit(F, y)
        self.train_rows_ = len(y)
        self.pos_rate_ = float(y.mean())
        return self

    def score(self, users):
        F, r, c = self._rows(users)
        out = np.full((len(users), self.n_items), -np.inf, dtype=np.float32)
        out[r, c] = self.clf.predict_proba(F)[:, 1]
        return out
