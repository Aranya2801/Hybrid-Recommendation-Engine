import numpy as np
import pytest

from hybridrec.metrics import ap_at_k, beyond_accuracy, hit_at_k, ndcg_at_k, precision_at_k, recall_at_k


def test_perfect_ranking():
    rec = np.array([1, 2, 3, 4, 5])
    rel = {1, 2}
    assert precision_at_k(rec, rel, 2) == 1.0
    assert recall_at_k(rec, rel, 5) == 1.0
    assert ndcg_at_k(rec, rel, 5) == pytest.approx(1.0)
    assert ap_at_k(rec, rel, 5) == pytest.approx(1.0)


def test_ndcg_hand_computed():
    # hit at rank 2 only, one relevant item: (1/log2(3)) / (1/log2(2))
    assert ndcg_at_k(np.array([9, 1, 8]), {1}, 3) == pytest.approx(1 / np.log2(3))


def test_no_hits():
    rec = np.array([7, 8, 9])
    for f in (precision_at_k, recall_at_k, ndcg_at_k, ap_at_k, hit_at_k):
        assert f(rec, {1}, 3) == 0.0


def test_ap_partial():
    # hits at ranks 1 and 3 with 2 relevant: (1/1 + 2/3) / 2
    assert ap_at_k(np.array([1, 5, 2]), {1, 2}, 3) == pytest.approx((1 + 2 / 3) / 2)


def test_beyond_accuracy():
    pop = np.array([10.0, 1.0, 1.0, 0.0])
    out = beyond_accuracy([np.array([0, 1]), np.array([0, 2])], pop, n_users=10, k=2)
    assert out["coverage"] == 0.75
    assert out["arp"] == pytest.approx((10 + 1 + 10 + 1) / 4)
