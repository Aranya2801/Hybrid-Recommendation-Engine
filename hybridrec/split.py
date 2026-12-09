"""Per-user temporal hold-out.

For each user the most recent `frac` of their interactions (at least one) go
to the held-out part. Random splits leak the future into training and make
the sequential model look much better than it is, so I stopped using them.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Split:
    train: pd.DataFrame
    test: pd.DataFrame


def temporal_split(df: pd.DataFrame, frac: float = 0.2, min_train: int = 3) -> Split:
    df = df.sort_values(["user", "ts"], kind="stable")
    pos = df.groupby("user").cumcount().values
    size = df.groupby("user").user.transform("size").values
    n_test = np.maximum(1, np.floor(size * frac)).astype(int)
    # never leave a user with fewer than min_train training items
    n_test = np.where(size - n_test < min_train, 0, n_test)
    is_test = pos >= size - n_test
    return Split(df[~is_test].reset_index(drop=True), df[is_test].reset_index(drop=True))


def train_val_test(df: pd.DataFrame, test_frac: float = 0.2, val_frac: float = 0.1):
    """Returns (fit_on, val, full_train, test).

    Tune on fit_on -> val, then refit on full_train and report on test.
    """
    outer = temporal_split(df, test_frac)
    inner = temporal_split(outer.train, val_frac)
    return inner.train, inner.test, outer.train, outer.test
