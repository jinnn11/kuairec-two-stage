"""Uncertainty and decision analysis.

1. Bootstrap 95% CIs (resampling users) for the headline comparisons.
2. Two-tower seed check: does the retrieval rank flip hold across seeds?
3. Pipeline selection without touching the test users: split the fully observed
   users 50/50; choose retriever x candidate count x ranker on the validation half
   with full-information metrics; report both the pipeline logged evaluation would
   ship and the selected one on the test half.
"""
from __future__ import annotations

import json
import pickle

import lightgbm as lgb
import numpy as np
import pandas as pd

from .config import Config
from .data import HIST, load_processed
from .metrics import trecall_per_user
from .pipeline import sizes
from .retrieval import ItemKNN, Popularity, topk
from .two_tower import EmbeddingScorer

N_BOOT = 2000


PREC = 6  # stored precision; text and tables round once from these


def ci(samples: np.ndarray) -> list[float]:
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [round(float(lo), PREC), round(float(hi), PREC)]


def boot_means(M: np.ndarray, rng, n_boot: int = N_BOOT) -> np.ndarray:
    """M: (n_users, n_cols) per-user values -> (n_boot, n_cols) bootstrap means over users."""
    idx = rng.integers(0, len(M), size=(n_boot, len(M)))
    return np.stack([M[i].mean(axis=0) for i in idx])


def wide(df: pd.DataFrame, key: str, value: str) -> pd.DataFrame:
    return df.pivot(index="user_id", columns=key, values=value).dropna()


# ----------------------------------------------------------------------------- 1. bootstrap
def bootstrap(cfg: Config, save: bool = True) -> dict:
    rng = np.random.default_rng(cfg.seed)
    ret = pd.read_parquet(cfg.artifact_dir / "per_user_retrieval.parquet")
    rank = pd.read_parquet(cfg.artifact_dir / "per_user_ranking.parquet")
    _, small = load_processed(cfg)
    out: dict = {"n_boot": N_BOOT, "resampling_unit": "user", "retrieval_recall@100": {}}

    bs = {}
    for proto in ["logged", "full_info"]:
        W = wide(ret[ret.protocol == proto], "model", "trecall@100")
        B = boot_means(W.to_numpy(), rng)
        bs[proto] = pd.DataFrame(B, columns=W.columns)
        out["retrieval_recall@100"][proto] = {
            m: {"mean": round(float(W[m].mean()), PREC), "ci95": ci(bs[proto][m])} for m in W.columns}
        out["retrieval_recall@100"][proto]["n_users"] = int(len(W))
    gap = bs["full_info"]["item_knn"] / bs["full_info"]["two_tower"] - 1
    out["full_info_item_knn_over_two_tower"] = {"point": round(float(
        out["retrieval_recall@100"]["full_info"]["item_knn"]["mean"]
        / out["retrieval_recall@100"]["full_info"]["two_tower"]["mean"] - 1), PREC), "ci95": ci(gap)}
    out["logged_two_tower_minus_item_knn"] = {"ci95": ci(bs["logged"]["two_tower"] - bs["logged"]["item_knn"])}
    out["share_of_resamples_with_rank_flip"] = round(float(np.mean(
        (bs["logged"]["two_tower"] > bs["logged"]["item_knn"]).to_numpy()
        & (bs["full_info"]["item_knn"] > bs["full_info"]["two_tower"]).to_numpy())), 4)

    # ranking: LightGBM (regression) NDCG@10 gain over popularity, each protocol, and their ratio
    lifts, points = {}, {}
    for es in ["logged", "full_info_two_stage"]:
        W = wide(rank[rank.eval_set == es], "model", "ndcg@10")
        B = boot_means(W.to_numpy(), rng)
        j_l, j_p = list(W.columns).index("lgbm_regression"), list(W.columns).index("popularity")
        lifts[es] = B[:, j_l] / B[:, j_p] - 1
        points[es] = float(W.lgbm_regression.mean() / W.popularity.mean() - 1)
        out[f"ndcg@10_{es}"] = {c: {"mean": round(float(W[c].mean()), PREC), "ci95": ci(B[:, j])}
                                for j, c in enumerate(W.columns)}
        out[f"ndcg@10_{es}"]["n_users"] = int(len(W))
        out[f"lgbm_lift_over_popularity_{es}"] = {"point": round(points[es], PREC), "ci95": ci(lifts[es])}
    out["lift_ratio_logged_over_full_info"] = {
        "point": round(points["logged"] / points["full_info_two_stage"], PREC),
        "ci95": ci(lifts["logged"] / lifts["full_info_two_stage"])}

    # two-stage like rate (top 10) vs popularity ranking vs the user's base like rate
    W = wide(rank[rank.eval_set == "full_info_two_stage"], "model", "like@10")[["lgbm_regression", "popularity"]]
    base = (small.assign(like=small.watch_ratio > cfg.like_threshold).groupby("user_id").like.mean())
    W["base_rate"] = base.reindex(W.index).to_numpy()
    B = boot_means(W.to_numpy(), rng)
    out["two_stage_like_rate@10"] = {c: {"mean": round(float(W[c].mean()), PREC), "ci95": ci(B[:, j])}
                                     for j, c in enumerate(W.columns)}
    out["two_stage_like_rate@10"]["lgbm_minus_popularity"] = {
        "point": round(float((W.lgbm_regression - W.popularity).mean()), PREC), "ci95": ci(B[:, 0] - B[:, 1])}
    out["two_stage_like_rate@10"]["n_users"] = int(len(W))
    if save:
        with open(cfg.results_dir / "bootstrap_ci.json", "w") as f:
            json.dump(out, f, indent=2)
    return out


# ----------------------------------------------------------------------------- 2. seeds
def seed_check(cfg: Config, seeds=(7, 8, 9)) -> pd.DataFrame:
    from .features import FeatureBuilder  # noqa: F401  (needed to unpickle)
    from .pipeline import retrieval_protocols
    from .two_tower import TwoTower

    big, small = load_processed(cfg)
    n_users, n_items = sizes(big, small)
    with open(cfg.artifact_dir / "features.pkl", "rb") as f:
        fb = pickle.load(f)
    hist = big[big.period == HIST]
    positives = hist[hist.watch_ratio > cfg.like_threshold]
    protocols, _ = retrieval_protocols(cfg, big, small, n_users)
    knn = ItemKNN(n_users, n_items, cfg.knn_neighbors).fit(positives)
    rows = []
    for proto in ["logged", "full_info"]:
        p = protocols[proto]
        top = topk(knn, p["users"], p["pool"], 100, p["seen"])
        rows.append({"protocol": proto, "model": "item_knn", "seed": -1,
                     "recall@100": float(trecall_per_user(top, p["rel"], 100).mean())})
    for seed in seeds:
        m = TwoTower(fb.u_mat.to_numpy(), fb.i_mat.drop(columns=["i_author_id", "i_tag_id"]).to_numpy(),
                     fb.items["i_first_tag"].to_numpy(), cfg.tt_dim, cfg.tt_temperature, seed)
        m.fit(positives, cfg.tt_epochs, cfg.tt_batch, cfg.tt_lr, verbose=False)
        for proto in ["logged", "full_info"]:
            p = protocols[proto]
            top = topk(m, p["users"], p["pool"], 100, p["seen"])
            rows.append({"protocol": proto, "model": "two_tower", "seed": seed,
                         "recall@100": float(trecall_per_user(top, p["rel"], 100).mean())})
        print(f"seed {seed} done", flush=True)
    out = pd.DataFrame(rows).round(4)
    out.to_csv(cfg.results_dir / "two_tower_seeds.csv", index=False)
    return out


# ----------------------------------------------------------------------------- 3. selection
def interleave(a: np.ndarray, b: np.ndarray, n: int) -> np.ndarray:
    seen, out = set(), []
    for x in np.column_stack([a, b]).ravel():
        if x not in seen:
            seen.add(x)
            out.append(x)
            if len(out) == n:
                break
    return np.asarray(out)


def selection(cfg: Config, ns=(50, 100, 200, 400), split_seed: int = 2026) -> dict:
    from .features import FeatureBuilder  # noqa: F401  (needed to unpickle)

    big, small = load_processed(cfg)
    n_users, n_items = sizes(big, small)
    with open(cfg.artifact_dir / "features.pkl", "rb") as f:
        fb = pickle.load(f)
    hist = big[big.period == HIST]
    positives = hist[hist.watch_ratio > cfg.like_threshold]
    emb = np.load(cfg.artifact_dir / "two_tower.npz")
    tt = EmbeddingScorer(emb["user_emb"], emb["item_emb"])
    retrievers = {"two_tower": tt, "item_knn": ItemKNN(n_users, n_items, cfg.knn_neighbors).fit(positives),
                  "popularity": Popularity(n_items).fit(positives)}
    users = np.load(cfg.artifact_dir / "full_info_users.npy")
    pool = np.sort(small.video_id.unique())
    nmax = max(ns)
    tops = {k: topk(m, users, pool, nmax) for k, m in retrievers.items()}
    tops["union_knn_two_tower"] = np.stack([interleave(tops["item_knn"][r], tops["two_tower"][r], nmax)
                                            for r in range(len(users))])

    # one feature/prediction pass over the union of every candidate list
    pos = []
    for name, top in tops.items():
        pos.append(pd.DataFrame({"user_id": np.repeat(users, nmax), "video_id": top.ravel(),
                                 "retriever": name, "position": np.tile(np.arange(nmax), len(users))}))
    pos = pd.concat(pos)
    cand = pos[["user_id", "video_id"]].drop_duplicates()
    lab = small.set_index(["user_id", "video_id"]).reindex(pd.MultiIndex.from_frame(cand))
    cand = cand.assign(watch_ratio=lab.watch_ratio.to_numpy(), timestamp=lab.timestamp.to_numpy())
    n_unlabeled = int(cand.watch_ratio.isna().sum())
    cand = cand.dropna(subset=["watch_ratio"]).reset_index(drop=True)
    u, i = cand.user_id.to_numpy(), cand.video_id.to_numpy()
    X = fb.build(u, i, cand.timestamp.to_numpy(), tt.pair_score(u, i))
    for r in ["lgbm_regression", "lgbm_lambdarank"]:
        b = lgb.Booster(model_file=str(cfg.artifact_dir / f"{r}.txt"))
        cand[r] = b.predict(X, num_iteration=b.best_iteration if b.best_iteration > 0 else None)
    del X
    cand["popularity_score"] = retrievers["popularity"].item_score[i]
    cand["like"] = (cand.watch_ratio > cfg.like_threshold).astype(float)
    pos = pos.merge(cand, on=["user_id", "video_id"])

    rng = np.random.default_rng(split_seed)
    perm = rng.permutation(users)
    val_users, test_users = set(perm[: len(users) // 2]), set(perm[len(users) // 2:])

    def evaluate(retriever, n, ranker, user_set) -> pd.Series:
        d = pos[(pos.retriever == retriever) & (pos.position < n) & pos.user_id.isin(user_set)]
        d = d.sort_values(["user_id", ranker], ascending=[True, False])
        top10 = d[d.groupby("user_id").cumcount() < cfg.ndcg_k]
        return top10.groupby("user_id").like.mean()

    grid = []
    for retriever in tops:
        for n in ns:
            for ranker in ["lgbm_regression", "lgbm_lambdarank"]:
                v = evaluate(retriever, n, ranker, val_users)
                grid.append({"retriever": retriever, "n_candidates": n, "ranker": ranker,
                             "val_like_rate@10": round(float(v.mean()), PREC)})
    grid = pd.DataFrame(grid).sort_values("val_like_rate@10", ascending=False)
    grid.to_csv(cfg.results_dir / "selection_grid_validation.csv", index=False)
    best = grid.iloc[0]
    # The pipeline logged evaluation would ship: its best retriever (among the candidate sources
    # above) and its best LightGBM ranker, at the default candidate count.
    rm = pd.read_csv(cfg.results_dir / "retrieval_metrics.csv")
    rm = rm[(rm.protocol == "logged") & rm.model.isin(["two_tower", "item_knn", "popularity"])]
    km = pd.read_csv(cfg.results_dir / "ranking_metrics.csv")
    km = km[(km.eval_set == "logged") & km.model.isin(["lgbm_regression", "lgbm_lambdarank"])]
    col = "trecall@100" if "trecall@100" in rm.columns else f"trecall@{max(cfg.ks)}"
    logged_pick = (rm.loc[rm[col].idxmax(), "model"], cfg.n_candidates,
                   km.loc[km[f"ndcg@{cfg.ndcg_k}"].idxmax(), "model"])
    full_pick = (best.retriever, int(best.n_candidates), best.ranker)

    a = evaluate(*logged_pick, test_users)
    b = evaluate(*full_pick, test_users)
    pop = evaluate("two_tower", cfg.n_candidates, "popularity_score", test_users)
    base = small[small.user_id.isin(test_users)].assign(like=lambda d: d.watch_ratio > cfg.like_threshold
                                                        ).groupby("user_id").like.mean()
    idx = a.index.intersection(b.index)
    M = np.column_stack([a[idx], b[idx], pop.reindex(idx), base.reindex(idx)])
    B = boot_means(M, np.random.default_rng(cfg.seed))
    out = {
        "split_seed": split_seed, "n_validation_users": len(val_users), "n_test_users": int(len(idx)),
        "unlabeled_candidate_pairs_dropped": n_unlabeled, "grid_size": int(len(grid)),
        "logged_eval_pick": dict(zip(["retriever", "n_candidates", "ranker"], logged_pick)),
        "full_info_pick_on_validation": {"retriever": full_pick[0], "n_candidates": full_pick[1],
                                         "ranker": full_pick[2], "val_like_rate@10": float(best["val_like_rate@10"])},
        "test_like_rate@10": {
            "logged_pick": {"mean": round(float(M[:, 0].mean()), PREC), "ci95": ci(B[:, 0])},
            "full_info_pick": {"mean": round(float(M[:, 1].mean()), PREC), "ci95": ci(B[:, 1])},
            "two_tower_candidates_popularity_ranked": {"mean": round(float(M[:, 2].mean()), PREC), "ci95": ci(B[:, 2])},
            "base_rate": {"mean": round(float(M[:, 3].mean()), PREC), "ci95": ci(B[:, 3])},
        },
        "gain_full_info_pick_minus_logged_pick": {"points": round(float(M[:, 1].mean() - M[:, 0].mean()), PREC),
                                                  "ci95": ci(B[:, 1] - B[:, 0])},
        "relative_gain": {"point": round(float(M[:, 1].mean() / M[:, 0].mean() - 1), PREC),
                          "ci95": ci(B[:, 1] / B[:, 0] - 1)},
    }
    with open(cfg.results_dir / "selection.json", "w") as f:
        json.dump(out, f, indent=2)
    return out
