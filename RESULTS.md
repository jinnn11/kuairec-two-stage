# Results

Every number below is copied from a file under `results/` (regenerate with `python scripts/run_analysis.py`
and `python scripts/make_report.py`). Intervals are 95% bootstrap CIs over users (2,000 resamples).

## Headline claims

1. Built a two-stage recommender on KuaiRec (12.5M views): two-tower + item-kNN retrieval, 57-feature LightGBM ranker, FastAPI serving at 6.0 ms p50 / 8.0 ms p95.
2. Showed logged offline eval picks the wrong retriever: two-tower ranked 1st on held-out logs but 3rd on fully observed data, where item-kNN beat it by 36% (95% CI 33.5–39.1%; 3/3 seeds).
3. Logged eval overstated the ranker's NDCG@10 gain over popularity 13.5x (95% CI 12.1–15.1x; +79% vs +5.8%); 43.7% of logged test views were of videos unseen in history, and a random split with none still gives 2.7–4.4x.
4. Re-chose the pipeline on fully observed validation users; on 706 held-out users, top-10 like rate rose from 63.4% to 67.4% (+3.9 pts, 95% CI 3.0–4.9) over the logged-eval choice.

## Where each number comes from

| Number | File | Key |
|---|---|---|
| 12.5M views | `results/data_split.json` | `big_csv.rows_raw` = 12,530,806 |
| 57 features | `results/ranking_train_info.json` | `n_features` |
| 6.0 ms p50 / 8.0 ms p95 (selected pipeline) | `results/serving_latency_union.json` | `client_latency_ms.p50` = 6.03, `.p95` = 7.96 (1,000 requests, Apple M3 Pro CPU) |
| two-tower 1st logged / 3rd full information | `results/bootstrap_ci.json` | `retrieval_recall@100.logged.two_tower` = 0.0142 (highest); `.full_info`: item_knn 0.3585 > popularity 0.3163 > two_tower 0.2633 |
| 36% (33.5–39.1%) | `results/bootstrap_ci.json` | `full_info_item_knn_over_two_tower` = 0.3616 [0.335, 0.3912] |
| 3/3 seeds | `results/two_tower_seeds.csv`, `results/headline.json` | `two_tower_seeds.flip_holds_for_all_seeds` = true |
| 13.5x (12.1–15.1x) | `results/bootstrap_ci.json` | `lift_ratio_logged_over_full_info` = 13.53 [12.1154, 15.1183] |
| +79% / +5.8% | `results/bootstrap_ci.json` | `lgbm_lift_over_popularity_logged` = 0.7891; `..._full_info_two_stage` = 0.0583 |
| 43.7% of test views unseen | `results/headline.json` | `item_churn.test_views_on_items_unseen_in_history` = 0.4374 |
| 2.7–4.4x under a random split | `results/random_split_summary.json` | `lift_ratio_logged_over_full_info.point` = 2.73 / 4.37 / 3.47 (split seeds 7 / 8 / 9) |
| 706 users, 63.4% → 67.4%, +3.9 pts (3.0–4.9) | `results/selection.json` | `n_test_users`; `test_like_rate@10.logged_pick.mean` = 0.6344, `.full_info_pick.mean` = 0.6737; `gain_full_info_pick_minus_logged_pick` = 0.0392 [0.0297, 0.0487] |

"Like" = watch ratio > 2.0 (the dataset authors' suggested binary signal).

## How the selection was kept honest

- Fully observed users split 50/50 with a fixed seed (2026): 705 validation, 706 test.
- 32 pipelines scored on validation only (`results/selection_grid_validation.csv`): candidate source
  {two-tower, item-kNN, popularity, item-kNN and two-tower interleaved} x {50, 100, 200, 400} candidates x
  {LightGBM regression, LambdaRank}. Winner: interleaved, 400, regression (validation like rate 65.5%).
- The comparison pipeline is what logged evaluation picks at each stage (two-tower retrieval, LightGBM
  regression), at the default 200 candidates. Both are scored once on the test half; the CI is paired over users.

## Other findings

- Popularity scores below random on the logged test (Recall@100 0.0071 vs 0.0115) but 2nd of 5 under full information (0.3163).
  The history's top-100 videos drew 7.2% of history views and 0.1% of test views: the old system stopped showing them.
- The retrieval rank flip appears in 100% of bootstrap resamples (`share_of_resamples_with_rank_flip` = 1.0).
- Log-Q correction doubles the two-tower's full-information recall (0.2633 vs 0.1314) but is within noise on the logged test (0.0142 vs 0.0138).
- Inverse-propensity weighting the logged NDCG made its ordering agree less with full information (Kendall tau 0.4 vs 0.8 unweighted).
- On all 1,411 fully observed users, two-tower 200 + LightGBM gives a 62.5% [61.3%, 63.7%] top-10 like rate vs 54.7% with popularity ranking and a 4.65% base rate.
- LightGBM regression and LambdaRank are within each other's CIs under both protocols.
- Video duration is the ranker's top feature by gain: watch ratio rewards short, looped videos.
- The selected pipeline costs about 2 ms more per request (p50 6.0 ms vs 3.9 ms for two-tower only).

## Robustness checks

### Random split instead of time split (`results/random_split_summary.md`, `results/random_split/seed*/`)

The big matrix is split at random by interaction (same 60/20/20 shares; split seeds 7, 8, 9; features, models,
hyperparameters and model seed unchanged). The platform engagement features (item_daily_features) use the time
split's window, days before the time-split history cutoff, under every split. A random split still leaks future
views into training, so it flatters logged evaluation; it tests whether the logged-vs-full-information gap needs
the time split. 95% bootstrap CIs over users (2,000 resamples).

| | Time split (main) | Random, seed 7 | Random, seed 8 | Random, seed 9 |
|---|---|---|---|---|
| Test views of videos unseen in history | 43.7% | 0.0% | 0.0% | 0.0% |
| Two-tower rank, logged / full information | 1 / 3 | 1 / 3 | 1 / 3 | 1 / 3 |
| Item-kNN over two-tower, full information | +36.2% [33.5, 39.1] | +21.3% [19.6, 23.1] | +21.9% [20.0, 23.8] | +20.0% [18.3, 21.8] |
| LightGBM gain over popularity, logged | +78.9% [77.4, 80.3] | +12.5% [12.0, 12.9] | +12.4% [11.9, 12.8] | +12.8% [12.4, 13.3] |
| LightGBM gain over popularity, full information | +5.8% [5.2, 6.5] | +4.6% [4.0, 5.1] | +2.8% [2.3, 3.4] | +3.7% [3.1, 4.3] |
| Overstatement ratio | 13.5x [12.1, 15.1] | 2.7x [2.4, 3.1] | 4.4x [3.6, 5.5] | 3.5x [3.0, 4.2] |
| Validation pick (lead over 2nd, pts) | kNN∪two-tower 400 + regression (0.54) | popularity 50 + regression (0.03) | popularity 50 + regression (0.03) | kNN∪two-tower 400 + LambdaRank (0.35) |
| Test like rate: logged pick → validation pick | 63.4% → 67.4% | 66.2% → 66.9% | 65.6% → 66.9% | 66.6% → 66.6% |
| Gain (points) | +3.9 [+3.0, +4.9] | +0.7 [-0.0, +1.5] | +1.2 [+0.4, +2.0] | +0.0 [-0.7, +0.7] |

The logged pick is two-tower 200 + LightGBM regression under every split.

### Within the time split: drop test views of unseen videos (`results/ablation_seen_videos.json`, `scripts/ablation_seen_videos.py`)

No retraining; the logged test keeps only views of videos seen in the history period. The ranking overstatement falls
from 13.5x to **7.0x [6.3, 7.8]** (LightGBM gain over popularity on logged data
+40.7% instead of +78.9%). Logged Recall@100 counting only seen
videos as relevant: two-tower 0.0352, item-kNN 0.0336 (CIs overlap), popularity
0.0192, random 0.0104.

What this changes:
- **Churn explains popularity falling below random, and widens the two-tower's logged lead; the flip persists without
  it.** Under all three random splits (no unseen test videos) two-tower is still 1st logged and 3rd under full
  information (100% of bootstrap resamples), and item-kNN still beats it under full information by
  20.0–21.9% (time split: 36.2%).
- **Churn accounts for about half of the ranking overstatement, not all of it.** Dropping unseen-video views within
  the time split halves it (7.0x); a random split with none gives 2.7x–4.4x, every CI above 1.
- **The selection gain does not survive the random split.** Gains are +0.7, +1.2, +0.0 points
  (CIs [-0.0, +1.5], [+0.4, +2.0], [-0.7, +0.7]). The top validation pipelines are near-ties
  (the winner leads the runner-up by 0.03, 0.03, 0.35 points), so
  the pick is not stable: two-tower training on MPS is not bit-for-bit deterministic, and a same-code rerun can pick a
  different pipeline. The +3.9-point gain [3.0, 4.9] holds for the time split, where logged evaluation is most misleading.
- **Logged Recall@100 is 26.3–26.6x higher under the random split for two-tower
  (32.0–32.2x item-kNN, 42.2–42.3x popularity).** Dropping unseen videos within the time
  split raises it only 2.5x / 3.1x / 2.7x, so most of the jump comes from history and test
  sharing a period, not from videos being already in history.

### Concurrent load (`results/serving_load.json`, `scripts/bench_load.py`)

Selected pipeline (kNN∪two-tower 400 + LightGBM), same uvicorn defaults as the sequential benchmark, with
`--workers` 1, 2 and 4; Apple M3 Pro CPU. Client: asyncio + httpx spread over up to 4 processes that start at a
barrier, on the same machine. 2,000 requests per run, every level run 5 times with a fresh client pool;
120,000 timed requests, 0 errors.

| Workers | In flight | Throughput, req/s: median [min–max] | p95 ms: median [min–max] | Connection layouts (runs) |
|---|---|---|---|---|
| 1 | 1 | 139 [136–140] | 7.9 [7.8–8.2] | [1]×5 |
| 1 | 4 | 298 [296–300] | 15.5 [15.4–15.6] | [4]×5 |
| 1 | 16 | 266 [265–267] | 75.1 [74.5–75.7] | [16]×5 |
| 1 | 64 | 265 [246–273] | 297.0 [295.8–351.7] | [64]×5 |
| 2 | 1 | 144 [140–146] | 7.7 [7.5–8.0] | [1]×5 |
| 2 | 4 | 408 [390–446] | 11.3 [10.4–12.5] | [3, 1]×1, [2, 2]×4 |
| 2 | 16 | 410 [350–416] | 55.9 [51.0–68.7] | [10, 6]×2, [8, 8]×3 |
| 2 | 64 | 400 [397–418] | 245.6 [214.7–261.5] | [35, 29]×2, [32, 32]×2, [34, 30]×1 |
| 4 | 1 | 150 [135–158] | 7.9 [7.0–8.8] | [1]×5 |
| 4 | 4 | 434 [408–483] | 10.1 [9.2–12.9] | [3, 1]×2, [2, 1, 1]×2, [1, 1, 1, 1]×1 |
| 4 | 16 | 590 [558–616] | 44.9 [37.5–65.4] | [5, 5, 3, 3]×1, [4, 4, 4, 4]×1, [5, 5, 5, 2]×2, [5, 4, 4, 2]×1 |
| 4 | 64 | 590 [552–595] | 196.1 [188.3–214.6] | [17, 17, 16, 14]×2, [19, 16, 15, 14]×1, [17, 16, 16, 15]×1, [17, 17, 17, 12]×1 |

- One worker saturates at ~265–300 req/s (the endpoint is CPU-bound Python).
- **Placement matters.** uvicorn workers share one socket and each keep-alive connection stays on the worker that
  accepted it, so multi-worker results depend on where the client's connections land (layout column: connections per
  worker, estimated from the worker pid in each response). With 4 workers and 4 in flight, all four connections hit
  distinct workers in 1 of 5 runs. Throughput ranges above include this spread.
- With 1 request in flight there is one connection, so the 2- and 4-worker rows at 1 in flight measure one worker.
- At 1 in flight the client p50 is 7.1 ms against 6.0 ms in the sequential benchmark: about half of the gap is
  server handler time (p50 5.7 vs 5.3 ms) and half is client overhead (async httpx vs a reused sync connection).

## Not done / next

- Main results use one time split; no hyperparameter search for either retriever.
- Load test from a separate machine (here the client shares the laptop's CPU with the server).
