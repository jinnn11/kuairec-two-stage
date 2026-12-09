# Two-stage short-video recommender on KuaiRec: logged vs full-information evaluation

A retrieval + ranking recommender (the architecture behind most feeds) built on
[KuaiRec](https://github.com/chongminggao/KuaiRec), a short-video dataset from Kuaishou, plus a
question most offline evaluations can't answer: **would the model ranking change if we could see
how users react to every video, not only the ones the old system chose to show them?**
It does, and choosing the pipeline with the better evaluation lifts the like rate of what users see.

KuaiRec makes that testable. Its **big matrix** (7,176 users x 10,728 videos, 16% dense) is ordinary
logged data, biased by what the production system chose to show. Its **small matrix** (1,411 users x
3,327 videos) is **~99.6% observed**: those users watched almost every one of those videos. All models train
on the big matrix only; the small matrix's pairs never enter training. The same models are then scored two ways:

| Protocol | Test set | What it measures |
|---|---|---|
| **Logged** (the usual one) | big-matrix views after a time cutoff (2,060,194 views) | agreement with what the old system showed and users then watched |
| **Full information** | the small matrix (4,676,570 user-video pairs) | how users react to every video, not just the ones they were shown |

![Overview: (a) the two-stage recommender, from candidate retrieval to LightGBM ranking, served by FastAPI; (b) the same trained models scored on the logged big matrix and on the fully observed small matrix](figures/overview.png)
*Figure 1. (a) The selected pipeline: item-kNN and two-tower candidates are interleaved, scored with 57 features by a LightGBM ranker and returned as a top-10 list by one FastAPI endpoint. (b) The same trained models are tested on KuaiRec's logged big matrix (split by time) and on its fully observed small matrix (users split into validation and test halves); red notes mark the key results.*

All intervals are 95% bootstrap CIs over users (2,000 resamples). Sources: `results/headline.json`,
`results/bootstrap_ci.json`, `results/selection.json`, `results/two_tower_seeds.csv`.

## Headline results

**1. Retrieval: the logged test picks the wrong model.** Recall@100 (liked = watch ratio > 2.0):

| Model | Logged (6,832 users) | Full information (1,411 users) |
|---|---|---|
| Two-tower (log-Q corrected) | **0.0142** [0.0132, 0.0153] (1st) | 0.2633 [0.2540, 0.2724] (3rd) |
| Two-tower (no log-Q) | 0.0138 [0.0128, 0.0150] (2nd) | 0.1314 [0.1246, 0.1382] (4th) |
| Random | 0.0115 [0.0107, 0.0125] (3rd) | 0.0546 [0.0522, 0.0570] (5th) |
| Item-kNN | 0.0108 [0.0100, 0.0117] (4th) | **0.3585** [0.3500, 0.3664] (1st) |
| Popularity | 0.0071 [0.0065, 0.0077] (5th) | 0.3163 [0.3090, 0.3233] (2nd) |

Under full information item-kNN beats the two-tower model by **36% [33.5%, 39.1%]**; the logged test ranks
the two-tower model first and puts popularity below random. The flip (two-tower > item-kNN on logged data,
item-kNN > two-tower under full information) holds in **100% of bootstrap resamples** and for **3 of 3
two-tower training seeds** (logged 0.0133–0.0141 vs item-kNN 0.0108; full information 0.258–0.262 vs 0.3585).

**Why popularity falls below random:** the catalog turns over fast. 43.7% of test-period views are of videos never seen in the
training history, and the history's 100 most-viewed videos get 7.2% of history views but only 0.1% of
test views (Spearman correlation of per-video views, history vs test: -0.358). The logged test scores
"recommend what people liked before" as a miss because the old system **stopped showing** those videos,
not because users stopped liking them. The fully observed matrix shows they still like them. Churn also widens
the two-tower's logged lead, but the flip itself persists without it (next paragraph).

**Robustness: random split.** Splitting the big matrix at random by interaction instead (same 60/20/20 shares,
split seeds 7/8/9; platform engagement features keep the time split's window) removes the churn (0.0% of test views
are of unseen videos) but **not the retrieval flip**: two-tower is still 1st logged and 3rd under full information
for all three seeds, and item-kNN still beats it by +20.0% to +21.9%. The pipeline-selection gain (result 3) does
not survive it: +0.0 to +1.2 points, with near-tied validation picks. A random split leaks future views into
training, so it flatters logged evaluation (`results/random_split_summary.md`).

**2. Ranking: same winner, a 13.5x different margin.** NDCG@10 on watch ratio (gain capped at 5):

| Ranker | Logged (re-rank the user's logged test views) | Full information (re-rank 200 two-tower candidates) |
|---|---|---|
| LightGBM regression | **0.598** [0.592, 0.604] | **0.686** [0.678, 0.695] |
| LightGBM LambdaRank | 0.594 [0.588, 0.600] | 0.681 [0.673, 0.690] |
| Two-tower score | 0.421 [0.416, 0.427] | 0.507 [0.495, 0.518] |
| Popularity | 0.334 [0.331, 0.338] | 0.648 [0.639, 0.657] |
| Random | 0.286 [0.283, 0.289] | 0.344 [0.338, 0.349] |

The logged test says LightGBM improves on popularity by **+78.9% [77.4%, 80.3%]**; full information says
**+5.8% [5.2%, 6.5%]**: the logged test overstates the gain **13.5x [12.1x, 15.1x]**. Weighting the logged NDCG by
inverse exposure (propensity = video's share of history views) did not help: its model ordering agrees with
full information less well (Kendall tau 0.4) than the unweighted one (0.8); see `results/protocol_comparison.md`.
Dropping test views of unseen videos within the time split halves it to 7.0x [6.3, 7.8] (`results/ablation_seen_videos.json`); a random split with no unseen videos gives 2.7x–4.4x.

**3. Fixing the choice, measured on held-out users.** The 1,411 fully observed users were split 50/50 with a fixed
seed. On the **validation half** only, 32 pipelines (4 candidate sources x 4 candidate counts x 2 rankers) were scored
by top-10 like rate; the winner was **item-kNN and two-tower candidates interleaved (400) + LightGBM regression**.
On the **test half** (706 users):

| Pipeline | Top-10 like rate |
|---|---|
| Base rate (all videos) | 4.3% [4.0%, 4.7%] |
| Two-tower 200 + popularity ranking | 55.6% [54.1%, 57.2%] |
| What logged evaluation picks: two-tower 200 + LightGBM | 63.4% [61.9%, 65.0%] |
| What full-information validation picks: kNN∪two-tower 400 + LightGBM | **67.4%** [65.9%, 68.9%] |

Gain: **+3.9 points [3.0, 4.9]**, i.e. **+6.2% relative [4.7%, 7.8%]**, paired over the same test users.

**4. Serving.** FastAPI endpoint, 1,000 sequential requests on an Apple M3 Pro CPU (`results/serving_latency*.json`):
two-tower 200 -> LightGBM **p50 3.9 ms, p95 4.6 ms**; the selected kNN∪two-tower 400 -> LightGBM **p50 6.0 ms, p95 8.0 ms**.
Under concurrent load (`results/serving_load.json`; 5 runs per level, 120,000 requests, 0 errors, client on the same laptop),
one uvicorn worker saturates at ~265–300 req/s; 4 workers serve 434 req/s [408–483] at p95 10.1 ms with 4 requests
in flight and 590 req/s [552–595] at p95 196 ms with 64 in flight (median [min–max]); multi-worker numbers depend
on how keep-alive connections land on workers.

![retrieval](figures/retrieval_protocols.png)
![ranking](figures/ranking_protocols.png)
![selection](figures/pipeline_selection.png)

## Pipeline

```
big_matrix.csv ──(drop small-matrix pairs, first view per pair)──> time split
   history (60%)       → popularity, item-kNN, two-tower; all feature statistics
   ranker-train (20%)  → LightGBM labels (watch ratio), features from history only
   test (20%)          → logged evaluation
small_matrix.csv ──> users split 50/50: validation (pipeline choice) | test (reported gain)
                     all 1,411 users: full-information evaluation of each stage
```

- **Retrieval** (`src/k2s/retrieval.py`, `src/k2s/two_tower.py`): popularity; item-kNN (cosine on the like
  matrix, top-200 neighbours); two-tower in PyTorch (user/video ID embeddings + side features, in-batch
  softmax with log-Q correction; 82 s to train on Apple-silicon MPS in the latest run). Metrics: Recall@K and catalog coverage@K.
- **Ranking** (`src/k2s/features.py`, `src/k2s/pipeline.py`): LightGBM regression on watch ratio and
  LambdaRank on graded watch ratio; 57 features: user profile, video metadata and platform engagement
  rates (up to the history cutoff), user and video history stats, user x tag and user x author affinity,
  hour/weekday, and the two-tower score. Early stopping on held-out users from the ranker-train period.
- **Uncertainty and selection** (`src/k2s/analysis.py`): user-level bootstrap, seed check, validation/test selection.
- **Serving** (`src/k2s/serve.py`): `GET /recommend/{user_id}?k=10` returns items, scores and per-stage timings.

Recall@K here is hits / min(K, #liked), which is 1.0 for a perfect list on either test set; plain
hits / #liked is also in `results/retrieval_metrics.csv`. Absolute values are not comparable across the
two protocols (different pools: 10.7K vs 3.3K videos; different like rates: 7.8% vs 4.6%). The comparison
is about **orderings and relative gains**.

## Caveats

- Watch ratio rewards short videos (people loop them); video duration is the ranker's top feature.
- One time split; fixed hyperparameters (not tuned on either test set). Two-tower training on MPS is not
  bit-for-bit deterministic, so its metrics move in the third decimal between runs (the seed check covers this).
- The logged ranking test can only re-rank videos the user was actually shown; the full-information test
  re-ranks retrieved candidates, which is what a deployed ranker does.
- The small matrix covers 1,411 users and 3,327 videos chosen by the dataset authors, so it is a
  cleaner test, not a perfect one; the selected pipeline's gain is measured on those videos.

## How to run

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), ~3.5 GB free disk (data 2.1 GB, venv 1 GB), ~3.5 GB RAM peak.

```bash
cd kuairec-two-stage
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python -e ".[dev]"
source scripts/env.sh            # venv + OpenMP runtime for LightGBM on macOS
./scripts/download_data.sh       # KuaiRec.zip from Zenodo (432 MB), CSVs only
python scripts/prepare_data.py   # ~10 s
python scripts/run_retrieval.py  # ~3 min
python scripts/run_ranking.py    # ~1 min
python scripts/run_analysis.py   # bootstrap, selection, 3-seed check
python scripts/bench_serving.py && python scripts/bench_serving.py --pipeline union
python scripts/make_report.py    # tables, figures, results/headline.json
python scripts/run_random_split.py  # robustness: random split, seeds 7/8/9 (~5 min)
python scripts/ablation_seen_videos.py  # time split without unseen-video test views
python scripts/bench_load.py     # concurrent load test, 1/2/4 workers x 5 repeats
python -m pytest -q              # tests on a synthetic KuaiRec-shaped sample
```

Run the API yourself: `uvicorn k2s.serve:create_app --factory --port 8000` (add `K2S_PIPELINE=union` in
front for the selected pipeline), then `curl localhost:8000/recommend/14?k=10`.

Data: KuaiRec, Gao et al., "KuaiRec: A Fully-observed Dataset and Insights for Evaluating Recommender
Systems", CIKM 2022 ([Zenodo record](https://zenodo.org/records/18164998)).
