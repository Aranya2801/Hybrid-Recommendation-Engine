"""Main comparison: every single component vs. the hybrids, on the test split.

Seeded models (ALS, NeuMF, and the hybrids that contain them) are run with
three seeds and reported as mean +- std. The temporal split itself is
deterministic, so for the other models a single run is the whole story.
"""

import time

import numpy as np
import pandas as pd
from common import fitted_components, out_dir, parser, prepare, save_json
from scipy import stats

from hybridrec.config import HYBRID_COMPONENTS, SEEDED, load_params
from hybridrec.evaluate import evaluate
from hybridrec.hybrid import StackedHybrid, WeightedHybrid

SINGLES = ["pop", "trending", "content", "graph", "sequential", "itemknn", "als", "neumf", "ease"]


def bootstrap_ci(diff, n=5000, seed=0):
    rng = np.random.default_rng(seed)
    means = rng.choice(diff, (n, len(diff)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    p = parser(__doc__)
    p.add_argument("--seeds", type=int, nargs="*", default=[0, 1, 2])
    args = p.parse_args()
    k = args.k
    ds, fit_on, val, train, test = prepare(args)
    params = load_params(args.dataset)
    d = out_dir(args.dataset)
    rows, per_user = [], {}

    def record(name, seed, res, pu):
        rows.append({"model": name, "seed": seed, **res})
        if seed == args.seeds[0]:
            per_user[name] = pu["ndcg"]

    for name in SINGLES:
        seeds = args.seeds if name in SEEDED else args.seeds[:1]
        for s in seeds:
            t0 = time.time()
            m = fitted_components([name], params, train, ds, "train", s, args.dataset)[name]
            res, pu, users = evaluate(m.score, ds, train, test, k=k, return_per_user=True)
            res["fit_sec"] = time.time() - t0
            record(name, s, res, pu)
            print(f"{name:12s} seed {s} ndcg@{k}={res[f'ndcg@{k}']:.4f}")

    weights_log = {}
    for s in args.seeds:
        inner = fitted_components(HYBRID_COMPONENTS, params, fit_on, ds, "fit_on", s, args.dataset)
        outer = fitted_components(HYBRID_COMPONENTS, params, train, ds, "train", s, args.dataset)

        h = WeightedHybrid(inner, norm="zscore").fit(fit_on, ds, prefit=True)
        w = h.tune(val, k=k, seed=s)
        weights_log[s] = w
        hy = WeightedHybrid(outer, weights=w, norm="zscore").fit(train, ds, prefit=True)
        res, pu, _ = evaluate(hy.score, ds, train, test, k=k, return_per_user=True)
        record("hybrid (tuned)", s, res, pu)
        print(f"hybrid tuned  seed {s} ndcg@{k}={res[f'ndcg@{k}']:.4f}  w={ {a: round(b, 2) for a, b in w.items()} }")

        eq = WeightedHybrid(outer, norm="zscore").fit(train, ds, prefit=True)
        res, pu, _ = evaluate(eq.score, ds, train, test, k=k, return_per_user=True)
        record("hybrid (equal weights)", s, res, pu)

        # ranker learns on (fit_on -> val), then scores with the components refit on train
        st = StackedHybrid(inner, seed=s).attach(inner, fit_on, ds).train_ranker(val)
        st.attach(outer, train, ds)
        res, pu, _ = evaluate(st.score, ds, train, test, k=k, return_per_user=True)
        record("stacked (GBDT ranker)", s, res, pu)
        print(f"stacked       seed {s} ndcg@{k}={res[f'ndcg@{k}']:.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(d / "benchmark_runs.csv", index=False)
    metric_cols = [c for c in df.columns if c not in ("model", "seed")]
    agg = df.groupby("model", sort=False)[metric_cols].agg(["mean", "std"])
    agg.to_csv(d / "benchmark.csv")
    save_json({str(s): w for s, w in weights_log.items()}, d / "hybrid_weights.json")
    np.savez(d / "per_user_ndcg.npz", users=users, **per_user)

    # significance: tuned hybrid vs the strongest single model (seed 0, per-user ndcg)
    singles = df[df.model.isin(SINGLES)].groupby("model")[f"ndcg@{k}"].mean()
    best_single = singles.idxmax()
    sig = {}
    for other in [best_single, "itemknn", "stacked (GBDT ranker)", "hybrid (equal weights)"]:
        a, b = per_user["hybrid (tuned)"], per_user[other]
        diff = a - b
        sig[other] = {
            "mean_diff": float(diff.mean()),
            "rel_improvement": float(diff.mean() / b.mean()),
            "ci95": bootstrap_ci(diff),
            "paired_t_p": float(stats.ttest_rel(a, b).pvalue),
            "wilcoxon_p": float(stats.wilcoxon(a, b).pvalue),
            "users_better": int((diff > 0).sum()), "users_worse": int((diff < 0).sum()),
        }
    save_json({"best_single": best_single, "vs": sig}, d / "significance.json")

    # markdown table for the README
    lines = [f"| Model | NDCG@{k} | Recall@{k} | Precision@{k} | MAP@{k} | HR@{k} | Coverage | ARP |",
             "|---|---|---|---|---|---|---|---|"]
    order = agg[(f"ndcg@{k}", "mean")].sort_values().index
    for m in order:
        r = agg.loc[m]

        def cell(c, r=r, fmt="{:.4f}"):
            mu, sd = r[(c, "mean")], r[(c, "std")]
            return fmt.format(mu) + (f" ± {sd:.4f}" if sd == sd and sd > 0 else "")
        lines.append(f"| {m} | {cell(f'ndcg@{k}')} | {cell(f'recall@{k}')} | {cell(f'precision@{k}')} | "
                     f"{cell(f'map@{k}')} | {cell(f'hit@{k}')} | {r[('coverage', 'mean')]:.3f} | "
                     f"{r[('arp', 'mean')]:.0f} |")
    (d / "benchmark.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print("significance:", sig[best_single])


if __name__ == "__main__":
    main()
