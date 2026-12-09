"""Loading MovieLens (100K and latest-small) plus a tiny synthetic set for tests.

Everything downstream works on integer indices. `Dataset` keeps the mapping
back to the raw ids and the item metadata needed by the content and graph
models (genres, titles, tags).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.sparse as sp

ML100K_GENRES = [
    "unknown", "Action", "Adventure", "Animation", "Children", "Comedy", "Crime",
    "Documentary", "Drama", "Fantasy", "Film-Noir", "Horror", "Musical", "Mystery",
    "Romance", "Sci-Fi", "Thriller", "War", "Western",
]


@dataclass
class Dataset:
    name: str
    # interactions with columns user, item (int indices), rating, ts
    interactions: pd.DataFrame
    # one row per item index: title, genres (list[str]), tags (str), year
    items: pd.DataFrame
    user_ids: np.ndarray  # raw id for each user index
    item_ids: np.ndarray  # raw id for each item index
    extra: dict = field(default_factory=dict)

    @property
    def n_users(self) -> int:
        return len(self.user_ids)

    @property
    def n_items(self) -> int:
        return len(self.item_ids)

    def matrix(self, df: pd.DataFrame | None = None) -> sp.csr_matrix:
        """Binary user x item matrix for `df` (defaults to all interactions)."""
        df = self.interactions if df is None else df
        m = sp.csr_matrix(
            (np.ones(len(df), dtype=np.float32), (df.user.values, df.item.values)),
            shape=(self.n_users, self.n_items),
        )
        m.data[:] = 1.0  # duplicates get summed, clamp back to 1
        return m

    def summary(self) -> str:
        n = len(self.interactions)
        density = n / (self.n_users * self.n_items)
        return (f"{self.name}: {self.n_users} users, {self.n_items} items, "
                f"{n} interactions, density {density:.4f}")


def _year(title: str) -> int | None:
    m = re.search(r"\((\d{4})\)\s*$", title.strip())
    return int(m.group(1)) if m else None


def _reindex(ratings: pd.DataFrame, items_raw: pd.DataFrame, name: str,
             min_rating: float, min_user: int, min_item: int) -> Dataset:
    df = ratings[ratings.rating >= min_rating].copy()

    # iterative k-core style filter, two passes is enough for these sets
    for _ in range(3):
        ic = df.item_raw.value_counts()
        df = df[df.item_raw.isin(ic[ic >= min_item].index)]
        uc = df.user_raw.value_counts()
        df = df[df.user_raw.isin(uc[uc >= min_user].index)]

    user_ids = np.sort(df.user_raw.unique())
    item_ids = np.sort(df.item_raw.unique())
    umap = {u: i for i, u in enumerate(user_ids)}
    imap = {it: i for i, it in enumerate(item_ids)}
    df["user"] = df.user_raw.map(umap).astype(np.int32)
    df["item"] = df.item_raw.map(imap).astype(np.int32)
    df = df.sort_values(["user", "ts"], kind="stable").reset_index(drop=True)

    items = items_raw.set_index("item_raw").loc[item_ids].reset_index()
    items.index.name = "item"
    return Dataset(
        name=name,
        interactions=df[["user", "item", "rating", "ts"]],
        items=items,
        user_ids=user_ids,
        item_ids=item_ids,
    )


def load_ml100k(path: str | Path = "data/ml-100k", min_rating: float = 4.0,
                min_user: int = 5, min_item: int = 5) -> Dataset:
    path = Path(path)
    ratings = pd.read_csv(path / "u.data", sep="\t",
                          names=["user_raw", "item_raw", "rating", "ts"])
    cols = ["item_raw", "title", "release", "video_release", "url"] + ML100K_GENRES
    raw = pd.read_csv(path / "u.item", sep="|", names=cols, encoding="latin-1")
    raw["genres"] = raw[ML100K_GENRES].apply(
        lambda r: [g for g in ML100K_GENRES if r[g] == 1 and g != "unknown"], axis=1)
    raw["year"] = pd.to_datetime(raw.release, format="%d-%b-%Y", errors="coerce").dt.year
    raw["tags"] = ""
    items = raw[["item_raw", "title", "genres", "tags", "year"]]
    return _reindex(ratings, items, "ml-100k", min_rating, min_user, min_item)


def load_ml_latest_small(path: str | Path = "data/ml-latest-small", min_rating: float = 4.0,
                         min_user: int = 5, min_item: int = 5) -> Dataset:
    path = Path(path)
    ratings = pd.read_csv(path / "ratings.csv").rename(
        columns={"userId": "user_raw", "movieId": "item_raw", "timestamp": "ts"})
    movies = pd.read_csv(path / "movies.csv").rename(columns={"movieId": "item_raw"})
    movies["genres"] = movies.genres.apply(
        lambda s: [] if s == "(no genres listed)" else s.split("|"))
    movies["year"] = movies.title.apply(_year)
    tags_file = path / "tags.csv"
    if tags_file.exists():
        tags = pd.read_csv(tags_file)
        tags["tag"] = tags.tag.astype(str).str.lower()
        agg = tags.groupby("movieId").tag.apply(lambda t: " ".join(t))
        movies["tags"] = movies.item_raw.map(agg).fillna("")
    else:
        movies["tags"] = ""
    items = movies[["item_raw", "title", "genres", "tags", "year"]]
    return _reindex(ratings, items, "ml-latest-small", min_rating, min_user, min_item)


def make_synthetic(n_users: int = 60, n_items: int = 120, n_genres: int = 6,
                   per_user: int = 25, seed: int = 0) -> Dataset:
    """Users with 1-2 favourite genres who mostly consume those, plus noise.

    Only meant for tests and for booting the API without data. Don't read
    anything into model scores on it.
    """
    rng = np.random.default_rng(seed)
    genres = [f"g{i}" for i in range(n_genres)]
    item_genre = rng.integers(0, n_genres, n_items)
    pop = rng.zipf(1.6, n_items).astype(float)
    pop = np.minimum(pop, 50)
    rows = []
    for u in range(n_users):
        fav = rng.choice(n_genres, size=rng.integers(1, 3), replace=False)
        w = pop * np.where(np.isin(item_genre, fav), 8.0, 1.0)
        chosen = rng.choice(n_items, size=per_user, replace=False, p=w / w.sum())
        ts0 = 1_000_000 + u * 1000
        for k, it in enumerate(chosen):
            rows.append((u, int(it), 5.0, ts0 + k * 60))
    ratings = pd.DataFrame(rows, columns=["user_raw", "item_raw", "rating", "ts"])
    items = pd.DataFrame({
        "item_raw": np.arange(n_items),
        "title": [f"Item {i}" for i in range(n_items)],
        "genres": [[genres[g]] for g in item_genre],
        "tags": "",
        "year": 2000,
    })
    return _reindex(ratings, items, "synthetic", 0.0, 1, 1)


LOADERS = {
    "ml-100k": load_ml100k,
    "ml-latest-small": load_ml_latest_small,
    "synthetic": lambda **kw: make_synthetic(),
}


def load(name: str, data_dir: str | Path = "data", **kw) -> Dataset:
    if name == "synthetic":
        return make_synthetic()
    return LOADERS[name](Path(data_dir) / name, **kw)
