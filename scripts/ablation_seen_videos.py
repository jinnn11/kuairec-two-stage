"""Ablation within the time split: drop logged test views of videos unseen in the history period.

Uses the trained time-split artifacts (no retraining). Reports, with 95% bootstrap CIs over
users (2,000 resamples):
  - ranking: LightGBM (regression) NDCG@10 gain over popularity on the logged test with and
    without unseen-video rows, and the ratio to the full-information gain;
  - retrieval: logged Recall@100 per retriever when only history-seen videos count as relevant.
Output: results/ablation_seen_videos.json
"""
from __future__ import annotations

import argparse
import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

from k2s.analysis import PREC, boot_means, ci
from k2s.config import Config
from k2s.data import HIST, TEST, load_processed
from k2s.features import FeatureBuilder  # noqa: F401  (needed to unpickle)
from k2s.metrics import ndcg_per_group, trecall_per_user
from k2s.pipeline import RandomRetriever, _sample_per_user, retrieval_protocols, sizes
from k2s.retrieval import ItemKNN, Popularity, topk
from k2s.two_tower import EmbeddingScorer


def main() -> None:
    argparse.ArgumentParser(description=__doc__.split("\n")[0]).parse_args()
    cfg = Config()
    rng = np.random.default_rng(cfg.seed)
    big, small = load_processed(cfg)
    n_users, n_items = sizes(big, small)
    hist = big[big.period == HIST]
    seen_items = np.unique(hist.video_id.to_numpy())
    with open(cfg.artifact_dir / "features.pkl", "rb") as f:
        fb = pickle.load(f)
    emb = np.load(cfg.artifact_dir / "two_tower.npz")
    tt = EmbeddingScorer(emb["user_emb"], emb["item_emb"])
    pop = np.load(cfg.artifact_dir / "popularity.npy")
    reg = lgb.Booster(model_file=str(cfg.artifact_dir / "lgbm_regression.txt"))
    out: dict = {"split": "time", "n_boot": 2000}

    # ---- ranking: same logged eval sample as run_ranking, with and without unseen-video rows
    test = _sample_per_user(big[big.period == TEST], cfg.eval_rows_per_user, cfg.seed)
    full = pd.read_parquet(cfg.artifact_dir / "per_user_ranking.parquet")
    full = full[full.eval_set == "full_info_two_stage"].pivot(index="user_id", columns="model", values="ndcg@10").dropna()
    Bf = boot_means(full[["lgbm_regression", "popularity"]].to_numpy(), rng)
    lift_full = Bf[:, 0] / Bf[:, 1] - 1
    point_full = full.lgbm_regression.mean() / full.popularity.mean() - 1
    for name, df in [("all_logged_rows", test), ("history_seen_videos_only", test[test.video_id.isin(seen_items)])]:
        df = df.reset_index(drop=True)
        u, i = df.user_id.to_numpy(), df.video_id.to_numpy()
        X = fb.build(u, i, df.timestamp.to_numpy(), tt.pair_score(u, i))
        gains = np.minimum(df.watch_ratio.to_numpy(), cfg.gain_cap)
        per = pd.DataFrame({"lgbm": ndcg_per_group(reg.predict(X, num_iteration=reg.best_iteration), gains, u, cfg.ndcg_k),
                            "pop": ndcg_per_group(pop[i], gains, u, cfg.ndcg_k)}).dropna()
        B = boot_means(per.to_numpy(), rng)
        lift = B[:, 0] / B[:, 1] - 1
        point = per.lgbm.mean() / per["pop"].mean() - 1
        out[f"ranking_{name}"] = {
            "rows": int(len(df)), "users": int(len(per)),
            "lgbm_lift_over_popularity_logged": {"point": round(float(point), PREC), "ci95": ci(lift)},
            "lift_ratio_logged_over_full_info": {"point": round(float(point / point_full), PREC), "ci95": ci(lift / lift_full)}}
    out["ranking_full_info_lift"] = {"point": round(float(point_full), PREC), "ci95": ci(lift_full)}

    # ---- retrieval: logged Recall@100 counting only history-seen videos as relevant
    positives = hist[hist.watch_ratio > cfg.like_threshold]
    emb_nq = np.load(cfg.artifact_dir / "two_tower_no_logq.npz")
    models = {"two_tower": tt, "two_tower_no_logq": EmbeddingScorer(emb_nq["user_emb"], emb_nq["item_emb"]),
              "item_knn": ItemKNN(n_users, n_items, cfg.knn_neighbors).fit(positives),
              "popularity": Popularity(n_items).fit(positives), "random": RandomRetriever(n_items, cfg.seed)}
    p = retrieval_protocols(cfg, big, small, n_users)[0]["logged"]
    rel = [r[np.isin(r, seen_items)] for r in p["rel"]]
    keep = np.array([len(r) > 0 for r in rel])
    users, rel = p["users"][keep], [r for r, k in zip(rel, keep) if k]
    cols = {}
    for name, m in models.items():
        cols[name] = trecall_per_user(topk(m, users, p["pool"], 100, p["seen"]), rel, 100)
    W = pd.DataFrame(cols)
    B = boot_means(W.to_numpy(), rng)
    out["retrieval_logged_recall@100_history_seen_videos_only"] = {
        "n_users": int(len(W)),
        **{m: {"mean": round(float(W[m].mean()), PREC), "ci95": ci(B[:, j])} for j, m in enumerate(W.columns)}}
    with open(cfg.results_dir / "ablation_seen_videos.json", "w") as f:
        json.dump(out, f, indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
