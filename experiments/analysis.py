"""Everything after the main table: ablations, normalisation, popularity bias,
results by user activity, and the online re-weighting simulation.

All of it uses seed 0. Each part writes a CSV under results/<dataset>/ and a
figure under results/figures/.
"""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from common import ROOT, fitted_components, out_dir, parser, prepare  # noqa: E402

from hybridrec.config import HYBRID_COMPONENTS, load_params  # noqa: E402
from hybridrec.evaluate import evaluate, mask_seen, relevant_sets, top_k  # noqa: E402
from hybridrec.feedback import OnlineWeights  # noqa: E402
from hybridrec.hybrid import WeightedHybrid, normalise  # noqa: E402

FIG = ROOT / "results" / "figures"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"figure.dpi": 130, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})


def tuned(inner, outer, names, fit_on, val, train, ds, k, norm="zscore", **kw):
    h = WeightedHybrid({n: inner[n] for n in names}, norm=norm).fit(fit_on, ds, prefit=True)
    w = h.tune(val, k=k, n_random=200)
    return WeightedHybrid({n: outer[n] for n in names}, weights=w, norm=norm, **kw).fit(
        train, ds, prefit=True), w


def ablation(ctx):
    ds, fit_on, val, train, test, inner, outer, k, d = ctx
    rows = []
    full, _ = tuned(inner, outer, HYBRID_COMPONENTS, fit_on, val, train, ds, k)
    base = evaluate(full.score, ds, train, test, k=k)[f"ndcg@{k}"]
    rows.append({"removed": "(none)", f"ndcg@{k}": base, "delta": 0.0})
    for c in HYBRID_COMPONENTS:
        names = [n for n in HYBRID_COMPONENTS if n != c]
        h, _ = tuned(inner, outer, names, fit_on, val, train, ds, k)
        v = evaluate(h.score, ds, train, test, k=k)[f"ndcg@{k}"]
        rows.append({"removed": c, f"ndcg@{k}": v, "delta": v - base})
        print(f"  without {c:10s} ndcg={v:.4f} ({v - base:+.4f})")
    # and the two-component hybrid people usually build first
    h, _ = tuned(inner, outer, ["ease", "content"], fit_on, val, train, ds, k)
    v = evaluate(h.score, ds, train, test, k=k)[f"ndcg@{k}"]
    rows.append({"removed": "only ease+content", f"ndcg@{k}": v, "delta": v - base})
    df = pd.DataFrame(rows)
    df.to_csv(d / "ablation.csv", index=False)

    sub = df[df.removed.isin(HYBRID_COMPONENTS)].sort_values("delta")
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    ax.barh(sub.removed, sub.delta, color=["#c0504d" if x < 0 else "#8aa1b1" for x in sub.delta])
    ax.axvline(0, color="k", lw=0.6)
    ax.set_xlabel(f"change in test NDCG@{k} when removed")
    ax.set_title(f"Leave-one-out ablation ({ds.name})")
    fig.tight_layout()
    fig.savefig(FIG / f"ablation_{ds.name}.png")
    plt.close(fig)
    return df


def normalisation(ctx):
    ds, fit_on, val, train, test, inner, outer, k, d = ctx
    rows = []
    for norm in ["none", "minmax", "zscore", "rank"]:
        h, w = tuned(inner, outer, HYBRID_COMPONENTS, fit_on, val, train, ds, k, norm=norm)
        r = evaluate(h.score, ds, train, test, k=k)
        eq = WeightedHybrid({n: outer[n] for n in HYBRID_COMPONENTS}, norm=norm).fit(train, ds, prefit=True)
        r_eq = evaluate(eq.score, ds, train, test, k=k)
        rows.append({"norm": norm, "tuned_ndcg": r[f"ndcg@{k}"], "equal_weight_ndcg": r_eq[f"ndcg@{k}"],
                     "val_ndcg": h_val(inner, fit_on, val, ds, k, norm, w)})
        print(f"  norm={norm:7s} tuned={r[f'ndcg@{k}']:.4f} equal={r_eq[f'ndcg@{k}']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(d / "normalisation.csv", index=False)
    return df


def h_val(inner, fit_on, val, ds, k, norm, w):
    h = WeightedHybrid({n: inner[n] for n in HYBRID_COMPONENTS}, weights=w, norm=norm).fit(fit_on, ds, prefit=True)
    return evaluate(h.score, ds, fit_on, val, k=k)[f"ndcg@{k}"]


def popularity_bias(ctx):
    ds, fit_on, val, train, test, inner, outer, k, d = ctx
    h, w = tuned(inner, outer, HYBRID_COMPONENTS, fit_on, val, train, ds, k)
    hv = WeightedHybrid({n: inner[n] for n in HYBRID_COMPONENTS}, weights=w).fit(fit_on, ds, prefit=True)
    rows = []
    for lam in [0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5]:
        h.pop_penalty = hv.pop_penalty = lam
        v = evaluate(hv.score, ds, fit_on, val, k=k)[f"ndcg@{k}"]
        r = evaluate(h.score, ds, train, test, k=k)
        rows.append({"lambda": lam, f"val_ndcg@{k}": v, **r})
        print(f"  lambda={lam:<4} val={v:.4f} test ndcg={r[f'ndcg@{k}']:.4f} cov={r['coverage']:.3f} "
              f"arp={r['arp']:.0f} novelty={r['novelty']:.2f}")
    df = pd.DataFrame(rows)
    best = df.loc[df[f"val_ndcg@{k}"].idxmax()]
    print(f"  lambda picked on validation: {best['lambda']} -> test ndcg {best[f'ndcg@{k}']:.4f}")
    df.to_csv(d / "popularity_bias.csv", index=False)

    plot_popularity(df, ds.name, k)
    return df


def plot_popularity(df, name, k):
    fig, ax = plt.subplots(1, 2, figsize=(7, 2.8))
    ax[0].plot(df.arp, df[f"ndcg@{k}"], "o-", color="#4f6d7a")
    for _, r in df[df["lambda"].isin([0.0, 0.5, 0.75, 1.0, 1.5])].iterrows():
        ax[0].annotate(f"{r['lambda']:g}", (r.arp, r[f"ndcg@{k}"]), textcoords="offset points",
                       xytext=(3, 3), fontsize=7)
    ax[0].set_xlabel("avg. popularity of recommended items (ARP)")
    ax[0].set_ylabel(f"NDCG@{k}")
    ax[0].invert_xaxis()
    ax[1].plot(df["lambda"], df.coverage, "s-", color="#c0504d")
    ax[1].set_xlabel("popularity penalty λ")
    ax[1].set_ylabel("catalogue coverage")
    fig.suptitle(f"Accuracy vs. popularity bias ({name})", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / f"popularity_bias_{name}.png")
    plt.close(fig)


def by_activity(ctx):
    ds, fit_on, val, train, test, inner, outer, k, d = ctx
    h, _ = tuned(inner, outer, HYBRID_COMPONENTS, fit_on, val, train, ds, k)
    models = {"ease": outer["ease"].score, "content": outer["content"].score,
              "sequential": outer["sequential"].score, "hybrid": h.score}
    counts = train.groupby("user").size()
    res = {}
    for name, fn in models.items():
        _, pu, users = evaluate(fn, ds, train, test, k=k, return_per_user=True)
        res[name] = pd.Series(pu["ndcg"], index=users)
    df = pd.DataFrame(res)
    df["n_train"] = counts.reindex(df.index).values
    df["group"] = pd.qcut(df.n_train, 4, labels=["Q1 (lightest)", "Q2", "Q3", "Q4 (heaviest)"])
    g = df.groupby("group", observed=True)[list(models)].mean()
    g["users"] = df.groupby("group", observed=True).size()
    g["train_items_range"] = df.groupby("group", observed=True).n_train.agg(lambda s: f"{s.min()}-{s.max()}")
    g.to_csv(d / "by_activity.csv")
    print(g.round(4).to_string())

    fig, ax = plt.subplots(figsize=(5.4, 2.9))
    x = np.arange(len(g))
    width = 0.2
    for j, m in enumerate(models):
        ax.bar(x + (j - 1.5) * width, g[m], width, label=m)
    ax.set_xticks(x, g.index)
    ax.set_ylabel(f"NDCG@{k}")
    ax.legend(frameon=False, ncol=4, fontsize=7)
    ax.set_title(f"By user activity (train interactions), {ds.name}")
    fig.tight_layout()
    fig.savefig(FIG / f"by_activity_{ds.name}.png")
    plt.close(fig)
    return g


def online_sim(ctx, rounds=10, etas=(0.5, 2.0, 8.0)):
    """Replay: each round show 10 new items, a click is a held-out item.

    Static = tuned global weights for everyone. Online = same start, then
    per-user Hedge updates from that user's clicks and skips. Items already
    shown are not shown again, so both arms walk down their own ranking.
    """
    ds, fit_on, val, train, test, inner, outer, k, d = ctx
    h, w = tuned(inner, outer, HYBRID_COMPONENTS, fit_on, val, train, ds, k)
    rel = relevant_sets(test)
    users = np.array(sorted(rel))
    parts_all = {}
    for s in range(0, len(users), 256):
        ub = users[s:s + 256]
        raw = {n: mask_seen(c.score(ub), h.X, ub) for n, c in h.components.items()}
        for n, S in raw.items():
            parts_all.setdefault(n, []).append(normalise(S, "zscore"))
    parts_all = {n: np.vstack(v) for n, v in parts_all.items()}
    names = list(parts_all)

    curves = {}
    arms = ["static"] + [f"online_eta{e:g}" for e in etas]
    for arm in arms:
        eta = float(arm.split("eta")[1]) if "eta" in arm else 0.0
        ow = OnlineWeights(w, eta_click=eta, eta_skip=eta / 10)
        shown = np.zeros((len(users), ds.n_items), dtype=bool)
        hits_per_round = []
        for _ in range(rounds):
            hits = 0
            for i, u in enumerate(users):
                uw = ow.get(u) if eta else w
                s = sum(uw[n] * np.nan_to_num(parts_all[n][i], neginf=0.0) for n in names)
                s = np.where(np.isfinite(parts_all[names[0]][i]) & ~shown[i], s, -np.inf)
                rec = top_k(s[None, :], 10)[0]
                shown[i, rec] = True
                for it in rec:
                    clicked = it in rel[u]
                    hits += clicked
                    if eta:
                        ow.update(u, {n: parts_all[n][i, it] for n in names}, clicked)
            hits_per_round.append(hits)
        curves[arm] = np.cumsum(hits_per_round) / sum(len(v) for v in rel.values())
        print(f"  {arm:14s} cumulative recall after {rounds} rounds: {curves[arm][-1]:.4f}")
    df = pd.DataFrame({"round": np.arange(1, rounds + 1), **curves})
    df.to_csv(d / "online_simulation.csv", index=False)

    fig, ax = plt.subplots(figsize=(4.4, 2.8))
    ax.plot(df["round"], df.static, "o-", label="static tuned weights", color="#444444")
    for arm in arms[1:]:
        ax.plot(df["round"], df[arm], ".--", label=f"Hedge, eta={arm.split('eta')[1]}")
    ax.set_xlabel("round (10 recommendations each)")
    ax.set_ylabel("cumulative recall of held-out items")
    ax.legend(frameon=False, fontsize=7)
    ax.set_title(f"Online re-weighting replay ({ds.name})")
    fig.tight_layout()
    fig.savefig(FIG / f"online_{ds.name}.png")
    plt.close(fig)
    return df


PARTS = {"ablation": ablation, "normalisation": normalisation, "popularity": popularity_bias,
         "activity": by_activity, "online": online_sim}


def main():
    p = parser(__doc__)
    p.add_argument("--parts", nargs="*", default=list(PARTS))
    args = p.parse_args()
    ds, fit_on, val, train, test = prepare(args)
    params = load_params(args.dataset)
    inner = fitted_components(HYBRID_COMPONENTS, params, fit_on, ds, "fit_on", 0, args.dataset)
    outer = fitted_components(HYBRID_COMPONENTS, params, train, ds, "train", 0, args.dataset)
    ctx = (ds, fit_on, val, train, test, inner, outer, args.k, out_dir(args.dataset))
    for part in args.parts:
        print(f"== {part}")
        PARTS[part](ctx)


if __name__ == "__main__":
    main()
