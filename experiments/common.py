import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybridrec.data import load  # noqa: E402
from hybridrec.split import train_val_test  # noqa: E402


def parser(desc):
    p = argparse.ArgumentParser(description=desc)
    p.add_argument("--dataset", default="ml-100k",
                   choices=["ml-100k", "ml-latest-small", "synthetic"])
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--k", type=int, default=10)
    return p


def prepare(args):
    ds = load(args.dataset, args.data_dir)
    fit_on, val, train, test = train_val_test(ds.interactions)
    print(ds.summary())
    print(f"split: fit_on={len(fit_on)} val={len(val)} train={len(train)} test={len(test)}")
    return ds, fit_on, val, train, test


def out_dir(dataset):
    d = ROOT / "results" / dataset
    d.mkdir(parents=True, exist_ok=True)
    return d


def save_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2) + "\n")


def fitted_components(names, params, df, ds, tag, seed, dataset):
    """Fit components once and cache them under artifacts/, keyed by split tag."""
    import hashlib
    import pickle

    from hybridrec.config import build

    cache = ROOT / "artifacts" / dataset
    cache.mkdir(parents=True, exist_ok=True)
    out = {}
    for n in names:
        key = json.dumps(params.get(n, {}), sort_keys=True)
        h = hashlib.md5(f"{ds.summary()}|{len(df)}|{key}".encode()).hexdigest()[:8]
        f = cache / f"{n}_{tag}_s{seed}_{h}.pkl"
        if f.exists():
            out[n] = pickle.loads(f.read_bytes())
            continue
        m = build(n, params, seed).fit(df, ds)
        f.write_bytes(pickle.dumps(m))
        out[n] = m
    return out
