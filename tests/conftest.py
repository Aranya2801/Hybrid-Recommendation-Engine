import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from hybridrec.data import make_synthetic  # noqa: E402
from hybridrec.split import train_val_test  # noqa: E402


@pytest.fixture(scope="session")
def ds():
    return make_synthetic(n_users=50, n_items=80, per_user=20, seed=1)


@pytest.fixture(scope="session")
def splits(ds):
    return train_val_test(ds.interactions)
