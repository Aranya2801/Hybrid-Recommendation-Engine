import pandas as pd

from hybridrec.split import temporal_split, train_val_test


def test_temporal_split_takes_latest():
    df = pd.DataFrame({"user": [0] * 10, "item": range(10), "ts": range(10)})
    s = temporal_split(df, 0.2)
    assert list(s.test.item) == [8, 9]
    assert s.train.ts.max() < s.test.ts.min()


def test_no_overlap_and_every_user_trains(ds):
    fit_on, val, train, test = train_val_test(ds.interactions)
    key = lambda d: set(zip(d.user, d.item))  # noqa: E731
    assert not key(train) & key(test)
    assert not key(fit_on) & key(val)
    assert key(fit_on) | key(val) == key(train)
    assert set(test.user) <= set(train.user)


def test_small_users_stay_in_train():
    df = pd.DataFrame({"user": [0, 0], "item": [1, 2], "ts": [1, 2]})
    s = temporal_split(df, 0.5, min_train=3)
    assert len(s.test) == 0
