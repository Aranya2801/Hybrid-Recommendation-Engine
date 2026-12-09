"""Grid search for each single component on the validation split.

Baselines get the same tuning budget as the hybrid. Untuned baselines are
the most common way recsys papers overstate their gains (Rendle et al.,
"On the Difficulty of Evaluating Baselines", 2019), so this runs first.
"""

import itertools
import time

from common import out_dir, parser, prepare, save_json

from hybridrec.config import CLASSES, DEFAULTS
from hybridrec.evaluate import evaluate

GRIDS = {
    "trending": {"half_life_days": [7, 30, 90, 365]},
    "itemknn": {"k": [50, 100, 200, 400], "shrink": [0, 10, 50]},
    "ease": {"lam": [50, 100, 250, 500, 1000]},
    "als": {"factors": [64, 128, 200, 300], "reg": [1.0, 10.0, 30.0, 100.0], "alpha": [2, 5, 10, 20]},
    "content": {"genre_boost": [1.0, 2.0, 4.0]},
    "graph": {"restart": [0.1, 0.3, 0.5, 0.7, 0.85], "beta": [0.0, 0.3, 0.5, 0.7], "genre_weight": [0.0, 0.5, 1.0, 2.0]},
    "sequential": {"window": [1, 3, 5, 8], "history": [3, 5, 10, 20], "decay": [0.6, 0.8, 0.9]},
    "neumf": {"dim": [16, 32, 64], "epochs": [10, 20]},
}


def main():
    p = parser(__doc__)
    p.add_argument("--only", nargs="*", default=None)
    args = p.parse_args()
    ds, fit_on, val, _, _ = prepare(args)
    best = {}
    log = []
    for name, grid in GRIDS.items():
        if args.only and name not in args.only:
            continue
        keys = list(grid)
        top = (-1.0, None)
        t0 = time.time()
        for combo in itertools.product(*grid.values()):
            kw = {**DEFAULTS[name], **dict(zip(keys, combo))}
            m = CLASSES[name](**kw).fit(fit_on, ds)
            r = evaluate(m.score, ds, fit_on, val, k=args.k)
            log.append({"model": name, **kw, f"val_ndcg@{args.k}": r[f"ndcg@{args.k}"]})
            if r[f"ndcg@{args.k}"] > top[0]:
                top = (r[f"ndcg@{args.k}"], dict(zip(keys, combo)))
        best[name] = top[1]
        print(f"{name:10s} best val ndcg={top[0]:.4f} {top[1]}  ({time.time() - t0:.0f}s)")
    d = out_dir(args.dataset)
    prev = {}
    if (d / "best_params.json").exists() and args.only:
        import json
        prev = json.loads((d / "best_params.json").read_text())
    save_json({**prev, **best}, d / "best_params.json")
    import pandas as pd
    pd.DataFrame(log).to_csv(d / "tuning_log.csv", index=False)


if __name__ == "__main__":
    main()
