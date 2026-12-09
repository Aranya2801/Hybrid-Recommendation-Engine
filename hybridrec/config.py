"""Component factory. Hyperparameters come from results/<dataset>/best_params.json
when it exists (written by experiments/tune_components.py), otherwise the
defaults below.
"""

from __future__ import annotations

import json
from pathlib import Path

from .models import (
    EASE,
    ContentTFIDF,
    GraphPPR,
    ImplicitALS,
    ItemKNN,
    MarkovNext,
    MostPopular,
    NeuMF,
    Trending,
)

DEFAULTS = {
    "pop": {},
    "trending": {"half_life_days": 30.0},
    "itemknn": {"k": 100, "shrink": 10.0},
    "ease": {"lam": 250.0},
    "als": {"factors": 64, "reg": 1.0, "alpha": 5.0, "iters": 12},
    "content": {"genre_boost": 2.0},
    "graph": {"restart": 0.3, "beta": 0.5, "genre_weight": 0.5},
    "sequential": {"window": 3, "history": 5, "decay": 0.6},
    "neumf": {"dim": 32, "epochs": 15},
}

CLASSES = {
    "pop": MostPopular, "trending": Trending, "itemknn": ItemKNN, "ease": EASE,
    "als": ImplicitALS, "content": ContentTFIDF, "graph": GraphPPR,
    "sequential": MarkovNext, "neumf": NeuMF,
}

SEEDED = {"als", "neumf"}

# what goes into the hybrid by default. pop is left out on purpose: trending
# covers it and the tuner never gave it weight in early runs.
HYBRID_COMPONENTS = ["ease", "itemknn", "als", "content", "graph", "sequential", "trending", "neumf"]


def load_params(dataset: str, results_dir: str | Path = "results") -> dict:
    params = {k: dict(v) for k, v in DEFAULTS.items()}
    f = Path(results_dir) / dataset / "best_params.json"
    if f.exists():
        for k, v in json.loads(f.read_text()).items():
            params.setdefault(k, {}).update(v)
    return params


def build(name: str, params: dict | None = None, seed: int = 0):
    kw = dict((params or DEFAULTS).get(name, {}))
    if name in SEEDED:
        kw["seed"] = seed
    return CLASSES[name](**kw)


def build_components(names, params=None, seed=0) -> dict:
    return {n: build(n, params, seed) for n in names}
