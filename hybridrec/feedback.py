"""Per-user online re-weighting of the hybrid from click feedback.

Exponentiated-gradient (Hedge) update over the component weights. When a
user clicks a recommended item, every component gets multiplied by
exp(eta * its normalised score for that item), so the components that
ranked the clicked item high gain weight. Skips push the other way with a
smaller rate. Weights stay on the simplex and never hit exactly zero, which
keeps some exploration alive.

It replaces the LinUCB idea from the first version of this repo. A
contextual bandit needs far more traffic per user than MovieLens replay can
provide, while Hedge learns something useful after a handful of clicks.
"""

from __future__ import annotations

import numpy as np


class OnlineWeights:
    def __init__(self, base: dict[str, float], eta_click: float = 0.5, eta_skip: float = 0.05,
                 floor: float = 0.01):
        self.names = list(base)
        self.base = np.array([base[n] for n in self.names], dtype=float)
        self.base = np.maximum(self.base, floor)
        self.base /= self.base.sum()
        self.eta_click = eta_click
        self.eta_skip = eta_skip
        self.floor = floor
        self.user_w: dict[int, np.ndarray] = {}

    def get(self, user: int) -> dict[str, float]:
        w = self.user_w.get(user, self.base)
        return dict(zip(self.names, w))

    def update(self, user: int, item_scores: dict[str, float], clicked: bool):
        """item_scores: the normalised score each component gave the item."""
        w = self.user_w.get(user, self.base).copy()
        s = np.array([item_scores.get(n, 0.0) for n in self.names])
        s = np.nan_to_num(s, neginf=0.0)
        s = (s - s.mean()) / (s.std() + 1e-9)  # relative to the other components
        eta = self.eta_click if clicked else -self.eta_skip
        w *= np.exp(eta * s)
        w = np.maximum(w / w.sum(), self.floor)
        self.user_w[user] = w / w.sum()
        return self.get(user)
