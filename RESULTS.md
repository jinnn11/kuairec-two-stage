# Results and résumé bullets

Every number below is copied from a file under `results/` (regenerate with `python scripts/run_analysis.py`
and `python scripts/make_report.py`). Intervals are 95% bootstrap CIs over users (2,000 resamples).

## Candidate résumé bullets

1. Built a two-stage recommender on KuaiRec (12.5M views): two-tower + item-kNN retrieval, 57-feature LightGBM ranker, FastAPI serving at 6.0 ms p50 / 8.0 ms p95.
2. Showed logged offline eval picks the wrong retriever: two-tower ranked 1st on held-out logs but 3rd on fully observed data, where item-kNN beat it by 36% (95% CI 33.5–39.1%; 3/3 seeds).
3. Found logged eval overstated the ranker's NDCG@10 gain over popularity 13.5x (95% CI 12.1–15.1x; +79% vs +5.8%), traced to catalog churn: 44% of test views were of unseen videos.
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
| 44% of test views unseen | `results/headline.json` | `item_churn.test_views_on_items_unseen_in_history` = 0.4374 |
| 706 users, 63.4% → 67.4%, +3.9 pts (3.0–4.9) | `results/selection.json` | `n_test_users`; `test_like_rate@10.logged_pick.mean` = 0.6344, `.full_info_pick.mean` = 0.6737; `gain_full_info_pick_minus_logged_pick` = 0.0392 [0.0297, 0.0487] |

"Like" = watch ratio > 2.0 (the dataset authors' suggested binary signal).

## How the selection was kept honest

- Fully observed users split 50/50 with a fixed seed (2026): 705 validation, 706 test.
- 32 pipelines scored on validation only (`results/selection_grid_validation.csv`): candidate source
  {two-tower, item-kNN, popularity, item-kNN and two-tower interleaved} x {50, 100, 200, 400} candidates x
  {LightGBM regression, LambdaRank}. Winner: interleaved, 400, regression (validation like rate 65.5%).
- The comparison pipeline is what logged evaluation picks at each stage (two-tower retrieval, LightGBM
  regression), at the default 200 candidates. Both are scored once on the test half; the CI is paired over users.

## Other findings (for interviews)

- Popularity scores below random on the logged test (Recall@100 0.0071 vs 0.0115) but 2nd of 5 under full information (0.3163).
  The history's top-100 videos drew 7.2% of history views and 0.1% of test views: the old system stopped showing them.
- The retrieval rank flip appears in 100% of bootstrap resamples (`share_of_resamples_with_rank_flip` = 1.0).
- Log-Q correction doubles the two-tower's full-information recall (0.2633 vs 0.1314) but is within noise on the logged test (0.0142 vs 0.0138).
- Inverse-propensity weighting the logged NDCG made its ordering agree less with full information (Kendall tau 0.4 vs 0.8 unweighted).
- On all 1,411 fully observed users, two-tower 200 + LightGBM gives a 62.5% [61.3%, 63.7%] top-10 like rate vs 54.7% with popularity ranking and a 4.65% base rate.
- LightGBM regression and LambdaRank are within each other's CIs under both protocols.
- Video duration is the ranker's top feature by gain: watch ratio rewards short, looped videos.
- The selected pipeline costs about 2 ms more per request (p50 6.0 ms vs 3.9 ms for two-tower only).

## Not done / next

- One time split; no hyperparameter search for either retriever.
- A random (non-temporal) logged split, to separate catalog churn from exposure bias.
- Concurrency/throughput testing of the API (latency here is single-client).
