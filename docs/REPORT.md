# When does a hybrid recommender beat its best component?

Aranya Ghosh

## Question

Hybrid recommenders are usually presented as "combine everything and it gets better". I wanted to check that claim against strong, tuned single models, and to find out which components carry the gain, how the blend should be built, and who benefits from it.

## Setup

Data. MovieLens-100K and MovieLens latest-small (2016 snapshot). Ratings >= 4 are positives and everything else is dropped. Users and items with fewer than 5 positives are removed (three passes of the filter).

| | users | items | interactions | density |
|---|---|---|---|---|
| ML-100K | 938 | 1,008 | 54,413 | 0.0575 |
| ml-latest-small | 659 | 2,078 | 44,413 | 0.0324 |

Split. For every user, the latest 20% of their positives are the test set. The latest 10% of what remains is the validation set for tuning. All tuning (component hyperparameters, blend weights, the stacker, the popularity penalty) uses only the part before validation and the validation set; components are then refit on everything before test. A random split would let the sequential model see the future, and it would also make the popularity of test items unrealistically close to training popularity.

Metrics. NDCG, Recall, Precision, MAP and hit rate at 10, ranked over the whole catalogue minus items the user already has. I don't use sampled negatives, since Krichene & Rendle (KDD 2020) showed they can reverse model orderings. Beyond accuracy: catalogue coverage, average popularity of recommended items (ARP), and novelty (mean self-information).

Baselines are tuned. Every component gets its own grid search on validation NDCG@10 before it is compared or blended (`experiments/tune_components.py`, logs in `results/*/tuning_log.csv`). Where a best value landed on the edge of a grid I widened it once. ALS still ended on the largest factor count (300) on both sets, but validation NDCG was flattening by then.

Seeds. ALS, NeuMF and everything that contains them run with seeds 0, 1 and 2. The split is deterministic.

Significance. Per-user NDCG@10 for the tuned hybrid against each other model (seed 0): paired t-test, Wilcoxon signed-rank, and a 5,000-sample bootstrap 95% CI on the mean difference.

## Blending

Each component's scores for one user are masked (seen items removed) and normalised, then summed with weights w on the simplex:

    score(u, i) = sum_c  w_c * norm_c(u, i)  -  λ * z(log(1 + pop_i))

Weights: 300 Dirichlet(0.5) samples plus each single component, then up to three rounds of coordinate refinement (scaling one weight by 0, 0.5, 0.75, 1.25, 1.5 or 2 and renormalising). It takes about 10 seconds because the normalised component scores for validation users are computed once.

The stacker takes the union of every component's top-50 as candidates. For each candidate it uses the z-scored and rank-normalised score from every component plus log popularity, and trains a `HistGradientBoostingClassifier` to predict whether the item appears in the user's validation period.

## Results

Test NDCG@10 (mean ± std over seeds where applicable):

| | ML-100K | ml-latest-small |
|---|---|---|
| best single (EASE) | 0.1559 | 0.1053 |
| ItemKNN | 0.1498 | 0.0979 |
| ALS | 0.1362 ± 0.0044 | 0.0901 ± 0.0021 |
| NeuMF | 0.1340 ± 0.0024 | 0.0883 ± 0.0031 |
| sequential | 0.1295 | 0.0872 |
| hybrid, equal weights | 0.1625 ± 0.0013 | 0.1144 ± 0.0012 |
| stacked (GBDT) | 0.1649 ± 0.0041 | 0.0869 ± 0.0046 |
| hybrid, tuned | 0.1730 ± 0.0035 | 0.1167 ± 0.0010 |

Tuned hybrid against EASE (seed 0, per user):

| | mean diff | 95% CI | t-test p | Wilcoxon p | users better / worse |
|---|---|---|---|---|---|
| ML-100K | +0.0150 | [0.0073, 0.0226] | 0.0002 | 0.00005 | 345 / 267 |
| ml-latest-small | +0.0125 | [0.0015, 0.0237] | 0.024 | 0.067 | 199 / 180 |

Against the equal-weight hybrid, tuning is significant on ML-100K (p = 0.0003) and not on ml-latest-small (p = 0.23). The full set of tests is in `results/*/significance.json`.

So on these datasets a hybrid does beat a tuned EASE, by around 11%. How much of that needs weight tuning depends on the data: equal weights already get about 80% of the gain on ml-latest-small but only about 40% on ML-100K.

## What carries the gain

Leave-one-out ablation, each time re-tuning the weights without the removed component (`results/*/ablation.csv`):

| removed | ML-100K | ml-latest-small |
|---|---|---|
| sequential | -0.0152 | -0.0095 |
| itemknn | +0.0018 | -0.0078 |
| content | +0.0001 | -0.0069 |
| graph | -0.0008 | -0.0032 |
| ease | +0.0028 | -0.0016 |
| neumf | +0.0020 | -0.0012 |
| als | -0.0004 | -0.0003 |
| trending | +0.0034 | -0.0008 |

The seed-to-seed std of the tuned hybrid is about 0.0035 on ML-100K, so only the sequential row there is clearly outside noise. The collaborative models (EASE, ItemKNN, ALS, NeuMF) substitute for each other: remove one and another takes its weight. That also explains why the tuned weights jump between seeds on ML-100K (NeuMF gets 0.07 in one seed and 0.41 in another) while the score barely moves.

The sequential model is weak alone (rank 5 on ML-100K) but adds the most to the blend. It is the only component that knows the order of a user's history, and the test set is by construction the user's future.

Content helps only with real metadata. ML-100K items have 18 genre flags and a title; ml-latest-small adds free-text user tags, and there content becomes the third most important component and gets about 0.29 of the weight in all three seeds.

Taking a "collaborative + content" hybrid (EASE + content) as the usual first attempt: it gets 0.1563 on ML-100K, the same as EASE alone.

## Normalisation

| | ML-100K tuned | ML-100K equal | latest-small tuned | latest-small equal |
|---|---|---|---|---|
| none (raw) | 0.1580 | 0.0930 | 0.1129 | 0.0971 |
| min-max | 0.1702 | 0.1611 | 0.1161 | 0.1124 |
| z-score | 0.1709 | 0.1619 | 0.1178 | 0.1130 |
| rank (1/log2) | 0.1603 | 0.1569 | 0.1016 | 0.1084 |

Raw scores differ in scale by orders of magnitude (PPR around 1e-4, EASE around 1), so with equal weights one component simply dominates. Tuning can partly undo that, but it is searching in a badly scaled space. Rank normalisation throws away how confident each component is, and it loses to z-score by 0.011-0.016 even after tuning.

## Who benefits

Per-user NDCG@10 by quartile of training-history size (`results/*/by_activity.csv`):

| ML-100K | EASE | hybrid | change |
|---|---|---|---|
| Q1, 4-16 items | 0.153 | 0.179 | +17% |
| Q2, 17-32 | 0.131 | 0.156 | +19% |
| Q3, 33-64 | 0.133 | 0.143 | +8% |
| Q4, 65-292 | 0.204 | 0.202 | -1% |

ml-latest-small shows the same shape (+44%, +22%, +3%, -10%). The gain goes to users with short histories, where the sequential and content signals fill gaps EASE can't. For the heaviest users the hybrid is slightly worse. The weights are tuned for the average user, and heavy users would be better served by weights closer to pure EASE. Per-segment weights, or a weight vector conditioned on history length, is the change I'd try next.

## Popularity bias

Sweeping the popularity penalty λ on the tuned hybrid (`results/*/popularity_bias.csv`):

| λ | ML-100K val NDCG | test NDCG | coverage | ARP |
|---|---|---|---|---|
| 0 | 0.1319 | 0.1709 | 0.406 | 181 |
| 0.3 | 0.1302 | 0.1751 | 0.522 | 164 |
| 0.5 | 0.1306 | 0.1767 | 0.635 | 149 |
| 0.75 | 0.1260 | 0.1672 | 0.792 | 117 |
| 1.0 | 0.0801 | 0.1049 | 0.736 | 46 |

Up to λ = 0.5, validation NDCG drops by about 1% while coverage goes from 41% to 64%. On the ML-100K test set NDCG even rises with λ. I don't count that as a result, because validation selects λ = 0 there; my guess is that the test period, being later, is less dominated by the blockbusters that drive training popularity. On ml-latest-small validation picks λ = 0.3 and test NDCG drops slightly (0.1178 to 0.1140). In practice λ around 0.3 seems a reasonable default if you care about coverage at all.

## Things that did not work

The stacker. On ML-100K it reaches 0.1649, between the equal-weight and tuned blends, with the highest coverage (0.594). On ml-latest-small it falls to 0.0869, below EASE alone. Its training data is small and very imbalanced (about 156k candidate rows with 1.6% positives on ML-100K, from around 4 validation items per user), and it is trained on components fit on less data than the ones it scores at test time, so the feature distributions shift. A linear blend with eight parameters is much less exposed to both problems. With more interactions per user, or a pairwise LTR objective, this might turn around.

Online re-weighting. Each user's weights are updated with Hedge (exponentiated gradient) after every click or skip. In a replay over 10 rounds of 10 recommendations, where a click means the item is in the user's test set, cumulative recall is:

| | ML-100K | ml-latest-small |
|---|---|---|
| static tuned weights | 0.4826 | 0.2956 |
| Hedge, η = 0.5 | 0.4832 | 0.2998 |
| Hedge, η = 2 | 0.4617 | 0.2735 |
| Hedge, η = 8 | 0.4231 | 0.2341 |

With a small learning rate it is a wash; with larger ones the per-user weights overfit to a few clicks. Ten rounds give each user very few clicks, and the held-out set doesn't react to what was shown, which a real user would. The first version of this repository described a LinUCB bandit for this, which needs even more interactions per user, so I replaced it with Hedge and kept the negative result.

NeuMF. Tuned NeuMF is slightly below tuned ALS on both sets and well below EASE, consistent with Rendle et al. (RecSys 2020). It never carries the hybrid; I kept it for the ablation.

## Limitations

Two small and old datasets from one domain. Binarising at rating 4 discards dislikes, which a hybrid could use. The temporal split is per user, not global, so different users' test periods overlap in calendar time. The online result is a simulation. I did not tune the stacker's own hyperparameters beyond a reasonable default.

## Reproducing

    python scripts/download_data.py
    make all DATASET=ml-100k
    make all DATASET=ml-latest-small

About 20 minutes for ML-100K and 35 for ml-latest-small on a 2-core machine, mostly the ALS and NeuMF grid searches. Note that GroupLens now ships the 2018 version of ml-latest-small, so those numbers will differ somewhat from the ones above.

## References

- Steck. Embarrassingly Shallow Autoencoders for Sparse Data. WWW 2019.
- Hu, Koren, Volinsky. Collaborative Filtering for Implicit Feedback Datasets. ICDM 2008.
- He et al. Neural Collaborative Filtering. WWW 2017.
- Rendle, Krichene, Zhang, Anderson. Neural Collaborative Filtering vs. Matrix Factorization Revisited. RecSys 2020.
- Rendle, Zhang, Koren. On the Difficulty of Evaluating Baselines. arXiv:1905.01395, 2019.
- Krichene, Rendle. On Sampled Metrics for Item Recommendation. KDD 2020.
- Paudel, Christoffel, Newell, Bernstein. Updatable, Accurate, Diverse, and Scalable Recommendations for Interactive Applications. ACM TiiS 2017.
- Sarwar, Karypis, Konstan, Riedl. Item-Based Collaborative Filtering Recommendation Algorithms. WWW 2001.
- Burke. Hybrid Recommender Systems: Survey and Experiments. UMUAI 2002.
