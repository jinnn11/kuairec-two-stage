# Results and résumé bullets

Every number below is copied from a file under `results/` (regenerate with `python scripts/make_report.py`).

## Candidate résumé bullets

1. Built a two-stage recommender on KuaiRec (12.5M views): two-tower + item-kNN retrieval, 57-feature LightGBM ranker, FastAPI serving at 4.3 ms p50.
2. Showed logged offline eval picks the wrong retriever: two-tower ranked 1st on held-out logs but 3rd on fully observed data, where item-kNN beat it by 37%.
3. Found logged eval overstated the ranker's NDCG@10 gain over popularity 13.6x (+79% vs +5.8%), traced to catalog churn (44% of test views on unseen videos).
4. Two-stage top-10 lists reached a 62% like rate on fully observed data, vs a 4.6% base rate and 54.5% with popularity ranking.

## Where each number comes from

| Number | File | Key / row |
|---|---|---|
| 12.5M logged views | `results/data_split.json` | `big_csv.rows_raw` = 12,530,806 |
| 57 features | `results/ranking_train_info.json` | `n_features` |
| 4.3 ms p50, 6.6 ms p95 | `results/serving_latency.json` | `client_latency_ms.p50` = 4.31, `.p95` = 6.63 (1,000 requests, Apple M3 Pro CPU) |
| two-tower 1st of 5 logged, 3rd of 5 full-info | `results/retrieval_metrics.csv` | `trecall@100`: logged 0.0141 (best); full_info 0.2620 behind item_knn 0.3585 and popularity 0.3163 |
| item-kNN beats two-tower by 37% | `results/headline.json` | `retrieval_item_knn_over_two_tower_full_info` = 0.3684 |
| +79% / +5.8% / 13.6x | `results/headline.json` | `ranking_lgbm_lift_over_popularity_logged` = 0.7894, `..._full_info` = 0.058, `ranking_lift_overstatement_factor` = 13.6 |
| 44% of test views unseen | `results/headline.json` | `item_churn.test_views_on_items_unseen_in_history` = 0.4374 |
| 62% like rate (54.5% popularity) | `results/headline.json` | `two_stage_full_info_like_rate@10` = 0.6248, `..._popularity` = 0.5452 |
| 4.6% base rate | `results/data_split.json` | `small_like_rate` = 0.0464 |

"Like" = watch ratio > 2.0 (the dataset authors' suggested binary signal).

## Other findings (for interviews)

- Popularity scores below random on the logged test (Recall@100 0.0071 vs 0.0115) but 2nd of 5 under full information (0.3163).
  The history's top-100 videos drew 7.2% of history views and 0.1% of test views: the old system stopped showing them.
- Log-Q correction helped the two-tower model under full information (0.2620 vs 0.1304 without it) but barely changed it on the logged test (0.0141 vs 0.0136).
- A simple inverse-propensity-weighted NDCG (propensity = video's share of history views) did not recover the full-information ordering (Kendall tau 0.2).
- LightGBM regression and LambdaRank tie under both protocols (0.598 vs 0.594 logged; 0.684 vs 0.683 full information).
- Video duration is the ranker's top feature by gain: watch ratio rewards short, looped videos.
- The logged test has a higher like rate (7.8%) than the fully observed matrix (4.6%): the old system already filtered toward videos users like.

## Not done / next

- One time split and one seed; no confidence intervals (bootstrap over users is the natural next step).
- No hyperparameter search for either retriever.
- End-to-end comparison of retrievers as candidate sources for the ranker (only two-tower candidates were ranked).
- A random (non-temporal) logged split, to separate catalog churn from exposure bias.
