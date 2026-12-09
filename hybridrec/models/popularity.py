from __future__ import annotations

import numpy as np

from .base import Recommender


class MostPopular(Recommender):
    name = "pop"

    def fit(self, train, ds):
        super().fit(train, ds)
        self.counts = np.bincount(train.item.values, minlength=ds.n_items).astype(np.float32)
        return self

    def score(self, users):
        return np.tile(self.counts, (len(users), 1))


class Trending(Recommender):
    """Popularity with exponential time decay.

    half_life is in days and is measured back from the newest training
    timestamp, so the model only ever "sees" the training period.
    """

    name = "trending"

    def __init__(self, half_life_days: float = 30.0):
        self.half_life_days = half_life_days

    def fit(self, train, ds):
        super().fit(train, ds)
        age_days = (train.ts.max() - train.ts.values) / 86400.0
        w = np.power(0.5, age_days / self.half_life_days)
        self.scores_ = np.bincount(train.item.values, weights=w, minlength=ds.n_items).astype(np.float32)
        return self

    def score(self, users):
        return np.tile(self.scores_, (len(users), 1))
