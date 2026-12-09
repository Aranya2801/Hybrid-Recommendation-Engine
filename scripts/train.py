"""Fit the hybrid on all interactions of a dataset and pickle it for the API.

Uses the component params from results/<dataset>/best_params.json and the
seed-0 blend weights from results/<dataset>/hybrid_weights.json, so run the
experiments first (or accept the defaults and equal weights).

    python scripts/train.py --dataset ml-100k
"""

import argparse
import json
import pickle
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from hybridrec.config import HYBRID_COMPONENTS, build_components, load_params  # noqa: E402
from hybridrec.data import load  # noqa: E402
from hybridrec.hybrid import WeightedHybrid  # noqa: E402


def train(dataset: str, data_dir: Path, components=None, skip=()):
    ds = load(dataset, data_dir)
    names = [c for c in (components or HYBRID_COMPONENTS) if c not in skip]
    params = load_params(dataset, ROOT / "results")
    wfile = ROOT / "results" / dataset / "hybrid_weights.json"
    weights = None
    if wfile.exists():
        w = json.loads(wfile.read_text())["0"]
        weights = {n: w.get(n, 0.0) for n in names}
    model = WeightedHybrid(build_components(names, params), weights=weights)
    t = time.time()
    model.fit(ds.interactions, ds)
    print(f"{ds.summary()}\nfit in {time.time() - t:.1f}s, weights={model.weights}")
    return model, ds


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", default="ml-100k")
    p.add_argument("--data-dir", default=str(ROOT / "data"))
    p.add_argument("--out", default=str(ROOT / "artifacts" / "model.pkl"))
    p.add_argument("--no-torch", action="store_true", help="leave NeuMF out")
    a = p.parse_args()
    model, ds = train(a.dataset, Path(a.data_dir), skip=("neumf",) if a.no_torch else ())
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "wb") as f:
        pickle.dump({"model": model, "dataset": ds}, f)
    print(f"saved {a.out}")
