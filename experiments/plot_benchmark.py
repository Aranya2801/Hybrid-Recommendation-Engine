"""Bar chart of test NDCG@10 for both datasets from results/*/benchmark.csv."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from common import ROOT  # noqa: E402

COLORS = {"hybrid (tuned)": "#c0504d", "hybrid (equal weights)": "#e39b97", "stacked (GBDT ranker)": "#e39b97"}


def main():
    sets = [d for d in ["ml-100k", "ml-latest-small"] if (ROOT / "results" / d / "benchmark.csv").exists()]
    fig, axes = plt.subplots(1, len(sets), figsize=(4.2 * len(sets), 3.4), squeeze=False)
    for ax, name in zip(axes[0], sets):
        df = pd.read_csv(ROOT / "results" / name / "benchmark.csv", header=[0, 1], index_col=0)
        s = df[("ndcg@10", "mean")].sort_values()
        err = df[("ndcg@10", "std")].reindex(s.index).fillna(0)
        ax.barh(s.index, s.values, xerr=err.values, color=[COLORS.get(m, "#8aa1b1") for m in s.index],
                error_kw={"lw": 0.8})
        ax.set_title(name, fontsize=10)
        ax.set_xlabel("test NDCG@10")
        ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(ROOT / "results" / "figures" / "benchmark.png", dpi=130)


if __name__ == "__main__":
    main()
