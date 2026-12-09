import numpy as np
import pytest

from hybridrec.config import build_components
from hybridrec.evaluate import evaluate
from hybridrec.explain import explain
from hybridrec.feedback import OnlineWeights
from hybridrec.hybrid import StackedHybrid, WeightedHybrid, normalise

NAMES = ["ease", "itemknn", "content", "sequential", "trending"]


@pytest.mark.parametrize("how", ["minmax", "zscore", "rank"])
def test_normalise_keeps_masked(how):
    S = np.array([[1.0, -np.inf, 3.0, 2.0]])
    out = normalise(S, how)
    assert out[0, 1] == -np.inf
    assert np.argmax(out[0]) == 2
    assert np.isfinite(out[0, [0, 2, 3]]).all()


def test_tuned_weights_on_simplex_and_not_worse_than_equal(ds, splits):
    fit_on, val, train, test = splits
    h = WeightedHybrid(build_components(NAMES)).fit(fit_on, ds)
    equal = evaluate(h.score, ds, fit_on, val)["ndcg@10"]
    w = h.tune(val, n_random=30, refine_rounds=1)
    assert sum(w.values()) == pytest.approx(1.0)
    assert min(w.values()) >= 0
    assert h.val_ndcg_ >= equal - 1e-9


def test_contributions_sum_to_score(ds, splits):
    _, _, train, _ = splits
    h = WeightedHybrid(build_components(NAMES)).fit(train, ds)
    u = 2
    S = h.score(np.array([u]))[0]
    item = int(np.argmax(S))
    c = h.contributions(u, np.array([item]))
    assert c.sum(axis=1).iloc[0] == pytest.approx(S[item], rel=1e-4)
    e = explain(h, ds, u, item)
    assert e["reason"] and e["main_signal"] in NAMES


def test_stacked_runs(ds, splits):
    fit_on, val, train, test = splits
    st = StackedHybrid(build_components(NAMES), n_cand=20).fit(fit_on, ds).train_ranker(val)
    st.attach(build_components(NAMES), train, ds)
    for c in st.components.values():
        c.fit(train, ds)
    r = evaluate(st.score, ds, train, test)
    assert 0 <= r["ndcg@10"] <= 1


def test_online_weights_move_toward_clicked_component():
    ow = OnlineWeights({"a": 0.5, "b": 0.5})
    for _ in range(5):
        ow.update(1, {"a": 2.0, "b": -1.0}, clicked=True)
    w = ow.get(1)
    assert w["a"] > 0.8
    assert ow.get(2) == pytest.approx({"a": 0.5, "b": 0.5})
