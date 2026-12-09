# Hybrid Recommendation Engine

A hybrid recommender that blends eight scoring components per user, plus the experiments I ran to find out which parts of the blend actually help. Everything is evaluated on MovieLens-100K and MovieLens latest-small with a temporal split, full-catalogue ranking and tuned baselines.

![Test NDCG@10 on both datasets](results/figures/benchmark.png)

Main result: the tuned blend beats the strongest single model (EASE) by about 11% NDCG@10 on both datasets. On ML-100K the per-user difference is significant (paired t-test p = 0.0002, Wilcoxon p = 0.00005). On ml-latest-small the evidence is weaker (t-test p = 0.024, Wilcoxon p = 0.067). The full write-up, including the parts that did not work, is in [docs/REPORT.md](docs/REPORT.md).

## Components

| Name | What it is | Reference |
|---|---|---|
| `ease` | closed-form item-item model | Steck, WWW 2019 |
| `itemknn` | item cosine similarity with shrinkage, top-k neighbours | Sarwar et al., WWW 2001 |
| `als` | implicit-feedback weighted MF | Hu, Koren & Volinsky, ICDM 2008 |
| `neumf` | neural collaborative filtering (needs torch) | He et al., WWW 2017 |
| `content` | TF-IDF over genres, decade, title words and user tags | |
| `graph` | personalised PageRank on a user-item-genre graph, degree-penalised | Paudel et al., TiiS 2017 |
| `sequential` | next-item transitions from each user's recent history | |
| `trending` | exponentially time-decayed popularity | |

Each component returns a score for every item. The hybrid z-scores each component per user (ignoring items the user already has), takes a weighted sum, and optionally subtracts a popularity penalty. Weights are found by random search on the simplex plus coordinate refinement, maximising NDCG@10 on a validation split that comes before the test period in time.

```mermaid
flowchart LR
    H[user history] --> C1[ease] & C2[itemknn] & C3[als] & C4[neumf] & C5[content] & C6[graph] & C7[sequential] & C8[trending]
    C1 & C2 & C3 & C4 & C5 & C6 & C7 & C8 --> N[per-user z-score]
    N --> B[weighted sum - popularity penalty]
    B --> R[top-k + explanation]
    F[click / skip feedback] -.-> W[per-user weights]
    W -.-> B
```

I also tried a learned stacker (gradient-boosted classifier over component scores and ranks). It lost to the linear blend on both datasets; the report has my guess why.

## Results

ML-100K, ratings >= 4 treated as positives, 5-core filtered (938 users, 1,008 items, 54,413 interactions). The last 20% of each user's history is the test set. Seeded models show mean ± std over 3 seeds.

| Model | NDCG@10 | Recall@10 | Precision@10 | MAP@10 | HR@10 | Coverage |
|---|---|---|---|---|---|---|
| content | 0.0530 | 0.0412 | 0.0410 | 0.0234 | 0.3006 | 0.306 |
| pop | 0.0806 | 0.0662 | 0.0607 | 0.0380 | 0.3795 | 0.052 |
| graph | 0.1169 | 0.1129 | 0.0850 | 0.0579 | 0.4872 | 0.166 |
| sequential | 0.1295 | 0.1299 | 0.0860 | 0.0656 | 0.5448 | 0.747 |
| neumf | 0.1340 ± 0.0024 | 0.1258 ± 0.0027 | 0.0980 ± 0.0010 | 0.0661 ± 0.0019 | 0.5533 ± 0.0123 | 0.503 |
| als | 0.1362 ± 0.0044 | 0.1338 ± 0.0068 | 0.0930 ± 0.0021 | 0.0690 ± 0.0026 | 0.5679 ± 0.0160 | 0.521 |
| itemknn | 0.1498 | 0.1367 | 0.1043 | 0.0780 | 0.5576 | 0.282 |
| ease | 0.1559 | 0.1458 | 0.1093 | 0.0817 | 0.5682 | 0.268 |
| hybrid, equal weights | 0.1625 ± 0.0013 | 0.1510 ± 0.0003 | 0.1125 ± 0.0011 | 0.0856 ± 0.0014 | 0.6141 ± 0.0021 | 0.289 |
| stacked (GBDT) | 0.1649 ± 0.0041 | 0.1573 ± 0.0039 | 0.1143 ± 0.0015 | 0.0850 ± 0.0034 | 0.6411 ± 0.0086 | 0.594 |
| hybrid, tuned | **0.1730 ± 0.0035** | **0.1624 ± 0.0026** | **0.1192 ± 0.0011** | **0.0918 ± 0.0026** | **0.6507 ± 0.0048** | 0.440 |

ml-latest-small (659 users, 2,078 items, 44,413 interactions) is in [results/ml-latest-small/benchmark.md](results/ml-latest-small/benchmark.md). Same ordering at the top: tuned hybrid 0.1167, equal-weight hybrid 0.1144, EASE 0.1053.

What came out of the analysis ([results/](results/) has the CSVs, [results/figures/](results/figures/) the plots):

1. The sequential component is the one the hybrid can't do without. Dropping it costs 0.015 NDCG on ML-100K; dropping any single collaborative model costs almost nothing, because EASE, ItemKNN, ALS and NeuMF are close substitutes. That is also why the tuned weights move around between seeds on ML-100K.
2. Content features earn their place only when there is real metadata. On ML-100K (genres and titles only) removing `content` changes nothing; on ml-latest-small, which has user tags, it costs 0.007.
3. Normalisation makes a big difference. With raw scores and equal weights ML-100K drops to 0.093. Z-score and min-max are close; rank-based normalisation is clearly worse.
4. Light users gain the most. On ML-100K users with 4-16 training items get +17% over EASE; the heaviest quartile gets nothing (0.202 vs 0.204). Global weights are tuned for the median user, so per-segment weights are the obvious next step.
5. A small popularity penalty is close to free. On ML-100K, λ = 0.5 raises catalogue coverage from 41% to 64% while validation NDCG drops by about 1%. Validation picks λ = 0 on ML-100K and 0.3 on ml-latest-small, so I don't claim an accuracy gain from it, even though test NDCG went up at λ = 0.5 on ML-100K.
6. Online per-user re-weighting (Hedge) did not help in a replay simulation. With a small learning rate it matches the static weights; larger rates make it worse.

## Running it

```bash
pip install -r requirements.txt     # add torch if you want NeuMF
python scripts/download_data.py     # MovieLens from GroupLens, into data/
pytest

make all DATASET=ml-100k            # tune -> benchmark -> analysis -> figures, ~20 min on a laptop
```

Or step by step:

```bash
cd experiments
python tune_components.py --dataset ml-100k   # per-component grid search on validation
python benchmark.py --dataset ml-100k         # main table + significance tests
python analysis.py --dataset ml-100k          # ablation, normalisation, popularity, activity, online
python plot_benchmark.py
```

Fitted components are cached in `artifacts/` so re-runs are quick.

A note on ml-latest-small: my runs used the 2016 snapshot (100,004 ratings, 671 users). GroupLens now serves the 2018 version (100,836 ratings, 610 users), so a fresh download won't reproduce those numbers exactly. ML-100K doesn't change.

## API

```bash
python scripts/train.py --dataset ml-100k --no-torch   # writes artifacts/model.pkl
uvicorn api.app:app --port 8000                        # or: docker compose up --build
```

Without a trained model the API fits on ML-100K at startup, or on a small synthetic set if there's no data, so it always boots.

| Endpoint | |
|---|---|
| `GET /recommend?user_id=1&k=10&explain_items=true` | top-k with a one-line reason per item |
| `GET /explain?user_id=1&item_id=181` | exact per-component contributions plus evidence |
| `GET /similar?item_id=50&by=itemknn` | item neighbours (`by=content` also works) |
| `GET /trending?k=10` | time-decayed popularity |
| `POST /feedback` | `{"user_id": 1, "item_id": 181, "clicked": true}`, updates that user's blend weights |
| `GET /health` | |

Real response from `/explain?user_id=1&item_id=179` with the ML-100K model (`recent` list trimmed):

```json
{
  "item_id": 179,
  "title": "Clockwork Orange, A (1971)",
  "score": 2.544,
  "reason": "Because you liked Taxi Driver (1976).",
  "main_signal": "itemknn",
  "contributions": {"ease": 0.1298, "itemknn": 1.0955, "als": 0.3133, "content": -0.0657,
                    "graph": 0.0707, "sequential": 1.0003, "trending": 0.0001},
  "share_of_positive_score": {"ease": 0.05, "itemknn": 0.42, "als": 0.12, "graph": 0.027,
                              "sequential": 0.383, "trending": 0.0},
  "evidence": {
    "similar_to": {"item_id": 23, "title": "Taxi Driver (1976)", "similarity": 0.51},
    "shared_genres": ["Sci-Fi"],
    "leads_here_from": "When the Cats Away (Chacun cherche son chat) (1996)"
  }
}
```

The contributions add up to the score. The sentence comes from the largest one.

## Layout

```
hybridrec/          library: data, split, metrics, models/, hybrid, explain, feedback
experiments/        tuning, benchmark, analysis, plots
results/            CSVs, tuned params, blend weights, significance tests, figures
api/                FastAPI service
scripts/            data download, model training
tests/              pytest (metrics by hand, splits, every model, hybrid, API)
docs/REPORT.md      write-up
```

## Limitations

Offline evaluation on two small, old MovieLens datasets. Ratings >= 4 are treated as implicit positives, which throws away the negative signal in low ratings. The online experiment is a replay simulation, not live traffic. ALS still picked the largest factor count in its grid on both datasets, so it might gain a little from a wider search.

## License

MIT
