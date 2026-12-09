"""End-to-end stages: retrieval training + evaluation, ranker training + evaluation.

Two evaluation protocols, same trained models:
  logged     held-out big-matrix interactions (the test period: after the time cutoff in the main
             results, a random 20% under the random split); sparse and exposure-biased
  full_info  the small matrix: 1.4K users x 3.3K videos, ~99.6% of pairs observed
"""
from __future__ import annotations

import json
import pickle
import time

import numpy as np
import pandas as pd

from .config import Config
from .data import HIST, RANK, TEST, load_processed
from .features import FeatureBuilder
from .metrics import (coverage_at_k, ndcg_groups, ndcg_per_group, recall_at_k, topk_mean_gain, topk_per_group,
                      trecall_per_user)
from .retrieval import ItemKNN, Popularity, seen_lists, topk


class RandomRetriever:
    name = "random"

    def __init__(self, n_items: int, seed: int = 7):
        self.n_items, self.rng = n_items, np.random.default_rng(seed)

    def score(self, users):
        return self.rng.random((len(users), self.n_items), dtype=np.float32)


def sizes(big: pd.DataFrame, small: pd.DataFrame) -> tuple[int, int]:
    n_users = int(max(big.user_id.max(), small.user_id.max())) + 1
    n_items = int(max(big.video_id.max(), small.video_id.max())) + 1
    return n_users, n_items


def relevant_lists(df: pd.DataFrame, users: np.ndarray, thr: float) -> list[np.ndarray]:
    pos = df[df.watch_ratio > thr].groupby("user_id").video_id.apply(lambda s: s.to_numpy())
    return [pos.get(u, np.empty(0, dtype=np.int64)) for u in users]


def retrieval_protocols(cfg: Config, big: pd.DataFrame, small: pd.DataFrame, n_users: int) -> tuple[dict, list]:
    """Test users, relevant items, candidate pool and seen-item exclusions for each protocol."""
    seen = seen_lists(big[big.period != TEST], n_users)
    # Logged protocols also skip the small-matrix pairs: they were removed from the big matrix,
    # so they can never be logged test positives and would be scored as misses.
    seen_logged = seen_lists(pd.concat([big.loc[big.period != TEST, ["user_id", "video_id"]],
                                        small[["user_id", "video_id"]]]), n_users)
    test = big[big.period == TEST]
    small_users = np.sort(small.user_id.unique())
    protocols = {
        "logged": dict(df=test, pool=np.sort(big.video_id.unique()), seen=seen_logged),
        "logged_small_users": dict(df=test[test.user_id.isin(small_users)], pool=np.sort(big.video_id.unique()),
                                   seen=seen_logged),
        "full_info": dict(df=small, pool=np.sort(small.video_id.unique()), seen=seen),
    }
    for p in protocols.values():
        users = np.sort(p["df"].user_id.unique())
        rel = relevant_lists(p["df"], users, cfg.like_threshold)
        # relevant = liked and not already seen before the test period
        rel = [np.setdiff1d(r, seen[u]) for r, u in zip(rel, users)]
        keep = np.array([len(r) > 0 for r in rel])
        p["users"], p["rel"] = users[keep], [r for r, k in zip(rel, keep) if k]
    return protocols, seen


# ----------------------------------------------------------------------------- retrieval
def run_retrieval(cfg: Config, models: tuple[str, ...] = ("random", "popularity", "item_knn", "two_tower",
                                                         "two_tower_no_logq")) -> pd.DataFrame:
    cfg.ensure_dirs()
    big, small = load_processed(cfg)
    n_users, n_items = sizes(big, small)
    hist = big[big.period == HIST]
    positives = hist[hist.watch_ratio > cfg.like_threshold]
    print(f"history rows {len(hist):,}; history likes {len(positives):,}", flush=True)

    fb = FeatureBuilder(cfg, big, n_users, n_items)
    with open(cfg.artifact_dir / "features.pkl", "wb") as f:
        pickle.dump(fb, f)

    fitted, train_info = {}, {}
    for name in models:
        t0 = time.time()
        if name == "random":
            m = RandomRetriever(n_items, cfg.seed)
        elif name == "popularity":
            m = Popularity(n_items).fit(positives)
            np.save(cfg.artifact_dir / "popularity.npy", m.item_score)
        elif name == "item_knn":
            m = ItemKNN(n_users, n_items, cfg.knn_neighbors).fit(positives)
        elif name in ("two_tower", "two_tower_no_logq"):
            from .two_tower import TwoTower
            m = TwoTower(fb.u_mat.to_numpy(), fb.i_mat.drop(columns=["i_author_id", "i_tag_id"]).to_numpy(),
                         fb.items["i_first_tag"].to_numpy(), cfg.tt_dim, cfg.tt_temperature, cfg.seed,
                         logq=(name == "two_tower"))
            m.fit(positives, cfg.tt_epochs, cfg.tt_batch, cfg.tt_lr)
            np.savez(cfg.artifact_dir / f"{name}.npz", user_emb=m.user_emb, item_emb=m.item_emb)
            train_info[f"{name}_epochs"] = m.log
        else:
            raise ValueError(name)
        train_info[f"{name}_fit_seconds"] = round(time.time() - t0, 2)
        fitted[name] = m

    protocols, seen = retrieval_protocols(cfg, big, small, n_users)
    kmax = max(cfg.ks)
    rows, small_topk, per_user = [], {}, []
    for proto, p in protocols.items():
        users, rel = p["users"], p["rel"]
        for name, m in fitted.items():
            t0 = time.time()
            top = topk(m, users, p["pool"], kmax, p["seen"])
            res = recall_at_k(top, rel, cfg.ks)
            res.update({f"coverage@{k}": coverage_at_k(top, k, len(p["pool"])) for k in cfg.ks})
            res.update(protocol=proto, model=name, pool_size=len(p["pool"]), seconds=round(time.time() - t0, 2))
            rows.append(res)
            per_user.append(pd.DataFrame({"protocol": proto, "model": name, "user_id": users,
                                          "trecall@100": trecall_per_user(top, rel, 100)}))
            print(f"[{proto}] {name}: " + ", ".join(f"{k}={v:.4f}" for k, v in res.items()
                                                    if k.startswith(("trecall@100", "recall@100", "coverage@100"))), flush=True)
            if proto == "full_info":
                small_topk[name] = top
                fi_users = users
    out = pd.DataFrame(rows)
    lead = ["protocol", "model", "n_users", "pool_size", "mean_relevant_per_user"]
    out = out[lead + [c for c in out.columns if c not in lead]]
    out.to_csv(cfg.results_dir / "retrieval_metrics.csv", index=False)
    pd.concat(per_user).to_parquet(cfg.artifact_dir / "per_user_retrieval.parquet", index=False)
    np.savez(cfg.artifact_dir / "full_info_topk.npz", **small_topk)
    # users kept for full-info (with >=1 relevant item), in the same order as the top-k rows
    np.save(cfg.artifact_dir / "full_info_users.npy", fi_users)
    with open(cfg.results_dir / "retrieval_train_info.json", "w") as f:
        json.dump(train_info, f, indent=2)
    return out


# ----------------------------------------------------------------------------- ranking
GRADE_BINS = np.array([0.5, 1.0, 2.0, 3.0])  # watch ratio -> relevance grade 0..4 for lambdarank


def _sample_per_user(df: pd.DataFrame, cap: int, seed: int) -> pd.DataFrame:
    df = df.sample(frac=1.0, random_state=seed)
    df = df[df.groupby("user_id").cumcount() < cap]
    return df.sort_values(["user_id", "timestamp"], kind="stable").reset_index(drop=True)


def run_ranking(cfg: Config, retriever_for_candidates: str = "two_tower") -> pd.DataFrame:
    import lightgbm as lgb

    from .two_tower import EmbeddingScorer

    cfg.ensure_dirs()
    big, small = load_processed(cfg)
    with open(cfg.artifact_dir / "features.pkl", "rb") as f:
        fb: FeatureBuilder = pickle.load(f)
    emb = np.load(cfg.artifact_dir / "two_tower.npz")
    tt = EmbeddingScorer(emb["user_emb"], emb["item_emb"])
    pop = np.load(cfg.artifact_dir / "popularity.npy")

    def frame(df: pd.DataFrame) -> pd.DataFrame:
        u, i = df.user_id.to_numpy(), df.video_id.to_numpy()
        return fb.build(u, i, df.timestamp.to_numpy(), tt.pair_score(u, i))

    # --- training data: ranker-train period labels, features from history only
    tr = _sample_per_user(big[big.period == RANK], cfg.rank_rows_per_user, cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    uu = tr.user_id.unique()
    val_users = rng.choice(uu, size=max(1, len(uu) // 10), replace=False)
    is_val = tr.user_id.isin(val_users).to_numpy()
    X = frame(tr)
    y_reg = np.minimum(tr.watch_ratio.to_numpy(), cfg.gain_cap)
    y_grade = np.digitize(tr.watch_ratio.to_numpy(), GRADE_BINS)

    def groups(mask):
        return tr.loc[mask].groupby("user_id", sort=False).size().to_numpy()

    common = dict(learning_rate=0.05, num_leaves=63, min_data_in_leaf=100, feature_fraction=0.8,
                  bagging_fraction=0.8, bagging_freq=1, seed=cfg.seed, verbose=-1, num_threads=6)
    t0 = time.time()
    reg = lgb.train({**common, "objective": "regression", "metric": "l2"},
                    lgb.Dataset(X[~is_val], y_reg[~is_val]), num_boost_round=1000,
                    valid_sets=[lgb.Dataset(X[is_val], y_reg[is_val])],
                    callbacks=[lgb.early_stopping(50, verbose=False)])
    t_reg = time.time() - t0
    t0 = time.time()
    rank = lgb.train({**common, "objective": "lambdarank", "metric": "ndcg", "eval_at": [cfg.ndcg_k],
                      "lambdarank_truncation_level": 20},
                     lgb.Dataset(X[~is_val], y_grade[~is_val], group=groups(~is_val)), num_boost_round=1000,
                     valid_sets=[lgb.Dataset(X[is_val], y_grade[is_val], group=groups(is_val))],
                     callbacks=[lgb.early_stopping(50, verbose=False)])
    t_rank = time.time() - t0
    reg.save_model(str(cfg.artifact_dir / "lgbm_regression.txt"))
    rank.save_model(str(cfg.artifact_dir / "lgbm_lambdarank.txt"))
    imp = pd.DataFrame({"feature": X.columns, "gain_regression": reg.feature_importance("gain"),
                        "gain_lambdarank": rank.feature_importance("gain")}).sort_values("gain_lambdarank", ascending=False)
    imp.to_csv(cfg.results_dir / "ranker_feature_importance.csv", index=False)
    info = {"train_rows": int((~is_val).sum()), "val_rows": int(is_val.sum()), "train_users": int(len(uu) - len(val_users)),
            "regression_best_iter": reg.best_iteration, "lambdarank_best_iter": rank.best_iteration,
            "regression_fit_seconds": round(t_reg, 1), "lambdarank_fit_seconds": round(t_rank, 1),
            "n_features": int(X.shape[1])}
    del X

    # --- eval sets
    test = _sample_per_user(big[big.period == TEST], cfg.eval_rows_per_user, cfg.seed)
    small_idx = small.set_index(["user_id", "video_id"])
    cand = np.load(cfg.artifact_dir / "full_info_topk.npz")
    fi_users = np.load(cfg.artifact_dir / "full_info_users.npy")
    top = cand[retriever_for_candidates][:, :cfg.n_candidates]
    cands = pd.DataFrame({"user_id": np.repeat(fi_users, top.shape[1]), "video_id": top.ravel()})
    small_items = np.sort(small.video_id.unique())
    rand_items = np.stack([rng.choice(small_items, cfg.n_candidates, replace=False) for _ in fi_users])
    rand = pd.DataFrame({"user_id": np.repeat(fi_users, cfg.n_candidates), "video_id": rand_items.ravel()})

    def attach_small(c: pd.DataFrame) -> pd.DataFrame:
        lab = small_idx.reindex(pd.MultiIndex.from_frame(c[["user_id", "video_id"]]))
        c = c.assign(watch_ratio=lab.watch_ratio.to_numpy(), timestamp=lab.timestamp.to_numpy())
        c = c.dropna(subset=["watch_ratio"])  # ~0.4% of small-matrix pairs are blocked (unobserved)
        return c.sort_values("user_id", kind="stable").reset_index(drop=True)

    eval_sets = {
        "logged": test,
        "full_info_two_stage": attach_small(cands),
        "full_info_random_candidates": attach_small(rand),
    }
    # inverse-propensity weights for the logged set: item exposure share in history (clipped)
    expo = np.bincount(big.loc[big.period == HIST, "video_id"], minlength=len(pop)).astype(float)
    prop = np.clip(expo / expo.max(), 0.01, 1.0)

    rows, per_user = [], []
    for name, df in eval_sets.items():
        Xe = frame(df)
        labels = df.watch_ratio.to_numpy()
        gains = np.minimum(labels, cfg.gain_cap)
        grp = df.user_id.to_numpy()
        scorers = {
            "random": rng.random(len(df)),
            "popularity": pop[df.video_id.to_numpy()],
            "two_tower": Xe["tt_score"].to_numpy(),
            "lgbm_regression": reg.predict(Xe, num_iteration=reg.best_iteration),
            "lgbm_lambdarank": rank.predict(Xe, num_iteration=rank.best_iteration),
        }
        w = 1.0 / prop[df.video_id.to_numpy()]
        for m, s in scorers.items():
            r = {"eval_set": name, "model": m, "n_users": int(df.user_id.nunique()), "rows": int(len(df)),
                 f"ndcg@{cfg.ndcg_k}": ndcg_groups(s, gains, grp, cfg.ndcg_k)}
            if name == "logged":
                r[f"ipw_ndcg@{cfg.ndcg_k}"] = ndcg_groups(s, gains, grp, cfg.ndcg_k, weights=w)
            r.update(topk_mean_gain(s, labels, grp, cfg.ndcg_k, cfg.like_threshold))
            rows.append(r)
            wr_u, like_u = topk_per_group(s, labels, grp, cfg.ndcg_k, cfg.like_threshold)
            per_user.append(pd.DataFrame({"eval_set": name, "model": m, "user_id": np.unique(grp),
                                          "ndcg@10": ndcg_per_group(s, gains, grp, cfg.ndcg_k),
                                          "like@10": like_u, "watch_ratio@10": wr_u}))
            print(f"[{name}] {m}: ndcg@{cfg.ndcg_k}={r[f'ndcg@{cfg.ndcg_k}']:.4f}", flush=True)
        del Xe
    out = pd.DataFrame(rows)
    out.to_csv(cfg.results_dir / "ranking_metrics.csv", index=False)
    pd.concat(per_user).to_parquet(cfg.artifact_dir / "per_user_ranking.parquet", index=False)
    info["candidate_retriever"] = retriever_for_candidates
    with open(cfg.results_dir / "ranking_train_info.json", "w") as f:
        json.dump(info, f, indent=2)
    return out
