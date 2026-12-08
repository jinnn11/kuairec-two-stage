# Two-stage short-video recommender on KuaiRec: logged vs full-information evaluation

A retrieval + ranking recommender (the architecture behind most feeds) built on
[KuaiRec](https://github.com/chongminggao/KuaiRec), a short-video dataset from Kuaishou, plus a
question most offline evaluations can't answer: **would the model ranking change if we could see
how users react to every video, not only the ones the old system chose to show them?**

KuaiRec makes that testable. Its **big matrix** (7,176 users x 10,728 videos, 16% dense) is ordinary
logged data, biased by what the production system chose to show. Its **small matrix** (1,411 users x
3,327 videos) is **~99.6% observed**: those users watched almost every one of those videos. All models train
on the big matrix only; the small matrix's pairs never enter training. The same models are then scored two ways:

| Protocol | Test set | What it measures |
|---|---|---|
| **Logged** (the usual one) | big-matrix views after a time cutoff (2,060,194 views) | agreement with what the old system showed and users then watched |
| **Full information** | the small matrix (4,676,570 user-video pairs) | how users react to every video, not just the ones they were shown |

## Headline results

Source: `results/headline.json`, `results/retrieval_metrics.csv`, `results/ranking_metrics.csv`.

**1. Retrieval: the logged test picks the wrong model.** Recall@100 (liked = watch ratio > 2.0):

| Model | Logged | Full information |
|---|---|---|
| Two-tower (log-Q corrected) | **0.0141** (1st) | 0.2620 (3rd) |
| Two-tower (no log-Q) | 0.0136 (2nd) | 0.1304 (4th) |
| Item-kNN | 0.0108 (4th) | **0.3585** (1st) |
| Popularity | 0.0071 (5th, below random) | 0.3163 (2nd) |
| Random | 0.0115 (3rd) | 0.0546 (5th) |

Kendall tau between the two model orderings: **-0.2**. Under full information item-kNN beats the
two-tower model by 37%; the logged test ranks the two-tower model first and puts popularity below random.

**Why:** the catalog turns over fast. 43.7% of test-period views are of videos never seen in the
training history, and the history's 100 most-viewed videos get 7.2% of history views but only 0.1% of
test views (Spearman correlation of per-video views, history vs test: -0.358). The logged test scores
"recommend what people liked before" as a miss because the old system **stopped showing** those videos,
not because users stopped liking them. The fully observed matrix shows they still like them.

**2. Ranking: same winner, very different margin.** NDCG@10 on watch ratio (gain capped at 5):

| Ranker | Logged (re-rank the user's logged test views) | Full information (re-rank 200 two-tower candidates) |
|---|---|---|
| LightGBM regression | **0.598** | **0.684** |
| LightGBM LambdaRank | 0.594 | 0.683 |
| Two-tower score | 0.422 | 0.506 |
| Popularity | 0.334 | 0.646 |
| Random | 0.286 | 0.349 |

The logged test says LightGBM improves on popularity by **+79%**; the fully observed test says **+5.8%**.
That overstates the gain by **13.6x**. An inverse-propensity-weighted logged NDCG (propensity = video's
share of history views) did not fix it (Kendall tau with full information 0.2; see `results/protocol_comparison.md`).

**3. End to end.** On the fully observed matrix, the two-stage pipeline's top 10 (two-tower retrieval -> LightGBM)
has a **62.5% like rate**, against a 4.6% base rate in the small matrix and 54.5% when the same candidates are ranked by popularity.

**4. Serving.** FastAPI endpoint (two-tower retrieval over 10.7K videos -> 57 features -> LightGBM over 200 candidates):
**p50 4.3 ms, p95 6.6 ms** end to end, 1,000 sequential requests on an Apple M3 Pro CPU (`results/serving_latency.json`).

![retrieval](figures/retrieval_protocols.png)
![ranking](figures/ranking_protocols.png)
![serving](figures/serving_latency.png)

## Pipeline

```
big_matrix.csv ──(drop small-matrix pairs, first view per pair)──> time split
   history (60%)       → popularity, item-kNN, two-tower; all feature statistics
   ranker-train (20%)  → LightGBM labels (watch ratio), features from history only
   test (20%)          → logged evaluation
small_matrix.csv ───────────────────────────────────────────────> full-information evaluation
```

- **Retrieval** (`src/k2s/retrieval.py`, `src/k2s/two_tower.py`): popularity; item-kNN (cosine on the like
  matrix, top-200 neighbours); two-tower in PyTorch (user/video ID embeddings + side features, in-batch
  softmax with log-Q correction; 41 s to train on Apple-silicon MPS). Metrics: Recall@K and catalog coverage@K.
- **Ranking** (`src/k2s/features.py`, `src/k2s/pipeline.py`): LightGBM regression on watch ratio and
  LambdaRank on graded watch ratio; 57 features: user profile, video metadata and platform engagement
  rates (up to the history cutoff), user and video history stats, user x tag and user x author affinity,
  hour/weekday, and the two-tower score. Early stopping on held-out users from the ranker-train period.
- **Serving** (`src/k2s/serve.py`): `GET /recommend/{user_id}?k=10` returns items, scores and per-stage timings.

Recall@K here is hits / min(K, #liked), which is 1.0 for a perfect list on either test set; plain
hits / #liked is also in `results/retrieval_metrics.csv`. Absolute values are not comparable across the
two protocols (different pools: 10.7K vs 3.3K videos; different like rates: 7.8% vs 4.6%). The comparison
is about **orderings and relative gains**.

## Caveats

- Watch ratio rewards short videos (people loop them); video duration is the ranker's top feature.
- One time split, one seed, fixed hyperparameters (not tuned on either test set).
- The logged ranking test can only re-rank videos the user was actually shown; the full-information test
  re-ranks retrieved candidates, which is what a deployed ranker does.
- The small matrix covers 1,411 users and 3,327 videos chosen by the dataset authors, so it is a
  cleaner test, not a perfect one.

## How to run

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), ~3.5 GB free disk (data 2.1 GB, venv 1 GB), ~3.5 GB RAM peak.

```bash
cd kuairec-two-stage
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
source scripts/env.sh          # venv + OpenMP runtime for LightGBM on macOS
./scripts/download_data.sh     # KuaiRec.zip from Zenodo (432 MB), CSVs only
python scripts/prepare_data.py # ~10 s
python scripts/run_retrieval.py  # ~3 min
python scripts/run_ranking.py    # ~1 min
python scripts/bench_serving.py  # ~10 s
python scripts/make_report.py    # tables + figures
python -m pytest -q              # tests on a synthetic KuaiRec-shaped sample
```

Run the API yourself: `uvicorn k2s.serve:create_app --factory --port 8000`, then
`curl localhost:8000/recommend/14?k=10`.

Data: KuaiRec, Gao et al., "KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender
Systems", CIKM 2022 ([Zenodo record](https://zenodo.org/records/18164998)).
