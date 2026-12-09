import numpy as np
import pytest

from hybridrec.config import CLASSES, DEFAULTS
from hybridrec.evaluate import evaluate

FAST = {"neumf": {"epochs": 2, "dim": 8}, "als": {"factors": 8, "iters": 3}}


@pytest.mark.parametrize("name", list(CLASSES))
def test_component_scores_shape_and_finite(name, ds, splits):
    if name == "neumf":
        pytest.importorskip("torch")
    _, _, train, test = splits
    m = CLASSES[name](**{**DEFAULTS[name], **FAST.get(name, {})}).fit(train, ds)
    users = np.array([0, 3, 7])
    S = m.score(users)
    assert S.shape == (3, ds.n_items)
    assert np.isfinite(S).all()
    r = evaluate(m.score, ds, train, test, k=5)
    assert 0.0 <= r["ndcg@5"] <= 1.0


def test_personalised_models_beat_random(ds, splits):
    _, _, train, test = splits
    from hybridrec.models import EASE, ItemKNN
    rng = np.random.default_rng(0)
    rand = evaluate(lambda u: rng.random((len(u), ds.n_items)), ds, train, test, k=10)["ndcg@10"]
    for m in (EASE(lam=50), ItemKNN(k=20)):
        assert evaluate(m.fit(train, ds).score, ds, train, test, k=10)["ndcg@10"] > rand


def test_ease_diagonal_zero(ds, splits):
    from hybridrec.models import EASE
    m = EASE(lam=10).fit(splits[2], ds)
    assert np.allclose(np.diag(m.B), 0)


def test_sequential_follows_transitions():
    import pandas as pd

    from hybridrec.data import Dataset
    from hybridrec.models import MarkovNext
    # everyone watches 0 -> 1 -> 2; user 3 has only watched 0
    rows = [(u, i, 5.0, i) for u in range(3) for i in range(3)] + [(3, 0, 5.0, 0)]
    inter = pd.DataFrame(rows, columns=["user", "item", "rating", "ts"])
    items = pd.DataFrame({"title": list("abcd"), "genres": [[]] * 4, "tags": "", "year": 2000})
    ds = Dataset("toy", inter, items, np.arange(4), np.arange(4))
    m = MarkovNext(window=1, history=1).fit(inter, ds)
    assert int(np.argmax(m.score(np.array([3]))[0])) == 1
