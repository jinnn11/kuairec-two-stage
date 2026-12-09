"""Load KuaiRec, remove small-matrix pairs from the big matrix, and split it into periods.

The main results split by time (timestamp quantiles); cfg.split = "random" assigns each
interaction to a period at random with the same shares (robustness check).

Periods in the big matrix (logged, ~16% dense):
  0 = history      fit retrieval models and all feature statistics
  1 = ranker-train labels for the LightGBM ranker
  2 = test         held-out logged interactions ("usual" offline evaluation)
The small matrix (~99.6% dense) is the full-information test set; none of its
(user, video) pairs are used for training.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import Config

INTERACTION_COLS = ["user_id", "video_id", "timestamp", "watch_ratio"]
DTYPES = {"user_id": "int32", "video_id": "int32", "timestamp": "float64", "watch_ratio": "float32"}
HIST, RANK, TEST = 0, 1, 2


def pair_key(users, items) -> np.ndarray:
    return np.asarray(users, dtype=np.int64) * 1_000_000 + np.asarray(items, dtype=np.int64)


def read_matrix(path: Path, need_time: bool) -> tuple[pd.DataFrame, dict]:
    """need_time: drop rows without a timestamp (the big matrix is split by time).
    The small matrix keeps them: its labels are what matter; context features go NaN."""
    df = pd.read_csv(path, usecols=INTERACTION_COLS, dtype=DTYPES)
    info = {"rows_raw": int(len(df)), "rows_missing_timestamp": int(df.timestamp.isna().sum()),
            "rows_missing_watch_ratio": int(df.watch_ratio.isna().sum())}
    df = df.dropna(subset=["timestamp", "watch_ratio"] if need_time else ["watch_ratio"])
    return df.reset_index(drop=True), info


def prepare(cfg: Config) -> dict:
    """Build processed parquet files and return split statistics (time or random split, see Config.split)."""
    cfg.ensure_dirs()
    big, big_info = read_matrix(cfg.raw_dir / "big_matrix.csv", need_time=True)
    small, small_info = read_matrix(cfg.raw_dir / "small_matrix.csv", need_time=False)
    stats: dict = {"big_csv": big_info, "small_csv": small_info}

    # Small matrix: one label per pair (mean watch ratio, first timestamp).
    small = (
        small.groupby(["user_id", "video_id"], as_index=False)
        .agg(timestamp=("timestamp", "min"), watch_ratio=("watch_ratio", "mean"))
    )
    stats["small_pairs"] = int(len(small))

    # Remove every small-matrix pair from the big matrix (no train/test overlap).
    in_small = np.isin(pair_key(big.user_id, big.video_id), pair_key(small.user_id, small.video_id))
    stats["big_rows_overlapping_small_pairs"] = int(in_small.sum())
    big = big.loc[~in_small]

    # Keep the first view of each pair in the big matrix.
    big = big.sort_values("timestamp", kind="stable")
    dup = big.duplicated(["user_id", "video_id"], keep="first")
    stats["big_repeat_views_dropped"] = int(dup.sum())
    big = big.loc[~dup].reset_index(drop=True)

    stats["big_rows_used"] = int(len(big))
    if cfg.split == "time":
        t1, t2 = np.quantile(big.timestamp.to_numpy(), [cfg.q_hist, cfg.q_rank])
        big["period"] = np.where(big.timestamp < t1, HIST, np.where(big.timestamp < t2, RANK, TEST)).astype("int8")
        stats.update(cutoff_hist=str(pd.to_datetime(t1, unit="s")), cutoff_test=str(pd.to_datetime(t2, unit="s")))
    elif cfg.split == "random":
        r = np.random.default_rng(cfg.random_split_seed).random(len(big))
        big["period"] = np.where(r < cfg.q_hist, HIST, np.where(r < cfg.q_rank, RANK, TEST)).astype("int8")
        stats.update(split="random", random_split_seed=cfg.random_split_seed)
    else:
        raise ValueError(cfg.split)
    stats.update(
        rows_per_period={int(k): int(v) for k, v in big.period.value_counts().sort_index().items()},
        big_users=int(big.user_id.nunique()),
        big_items=int(big.video_id.nunique()),
        small_users=int(small.user_id.nunique()),
        small_items=int(small.video_id.nunique()),
        small_like_rate=float((small.watch_ratio > cfg.like_threshold).mean()),
        test_like_rate=float((big.loc[big.period == TEST, "watch_ratio"] > cfg.like_threshold).mean()),
        small_users_in_history=int(np.isin(small.user_id.unique(), big.loc[big.period == HIST, "user_id"].unique()).sum()),
        small_items_in_history=int(np.isin(small.video_id.unique(), big.loc[big.period == HIST, "video_id"].unique()).sum()),
    )
    big.to_parquet(cfg.work_dir / "big.parquet", index=False)
    small.to_parquet(cfg.work_dir / "small.parquet", index=False)
    with open(cfg.results_dir / "data_split.json", "w") as f:
        json.dump(stats, f, indent=2)
    return stats


def load_processed(cfg: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    return pd.read_parquet(cfg.work_dir / "big.parquet"), pd.read_parquet(cfg.work_dir / "small.parquet")


# --------------------------------------------------------------------------
# Synthetic KuaiRec-shaped sample for tests (same files, columns and density
# pattern: a dense small block inside a sparse, popularity-biased big matrix).
# --------------------------------------------------------------------------
def write_synthetic(raw_dir: Path, n_users: int = 80, n_items: int = 120, n_small_users: int = 20,
                    n_small_items: int = 30, density: float = 0.25, seed: int = 0) -> None:
    rng = np.random.default_rng(seed)
    raw_dir.mkdir(parents=True, exist_ok=True)
    u_f = rng.normal(size=(n_users, 4))
    i_f = rng.normal(size=(n_items, 4))
    pop = rng.zipf(1.6, n_items).clip(1, 50).astype(float)
    t0 = 1593878400.0  # 2020-07-05

    def ratio(u, i):
        return np.clip(np.exp(0.6 * (u_f[u] * i_f[i]).sum(-1) + rng.normal(0, 0.3, len(u))), 0.0, 8.0)

    small_users, small_items = np.arange(n_small_users), np.arange(n_small_items)
    uu, ii = np.meshgrid(small_users, small_items, indexing="ij")
    uu, ii = uu.ravel(), ii.ravel()
    keep = rng.random(len(uu)) < 0.99
    uu, ii = uu[keep], ii[keep]

    def frame(u, i):
        ts = t0 + rng.uniform(0, 60 * 86400, len(u))
        dur = rng.integers(5000, 60000, len(u))
        wr = ratio(u, i)
        return pd.DataFrame({
            "user_id": u, "video_id": i, "play_duration": (wr * dur).astype(int), "video_duration": dur,
            "time": pd.to_datetime(ts, unit="s").astype(str), "date": pd.to_datetime(ts, unit="s").strftime("%Y%m%d").astype(int),
            "timestamp": ts, "watch_ratio": wr,
        })

    frame(uu, ii).to_csv(raw_dir / "small_matrix.csv", index=False)
    # Big matrix: popularity-biased exposure; includes a few small-matrix pairs to test removal.
    p = pop / pop.sum()
    rows_u, rows_i = [], []
    for u in range(n_users):
        n = max(5, int(density * n_items))
        items = rng.choice(n_items, size=n, replace=False, p=p)
        rows_u.append(np.full(n, u)), rows_i.append(items)
    bu, bi = np.concatenate(rows_u), np.concatenate(rows_i)
    big = frame(bu, bi)
    big = pd.concat([big, big.iloc[:5]])  # repeat views
    big.to_csv(raw_dir / "big_matrix.csv", index=False)

    uf = pd.DataFrame({
        "user_id": np.arange(n_users),
        "user_active_degree": rng.choice(["high_active", "full_active", "middle_active", "UNKNOWN"], n_users),
        "is_lowactive_period": rng.integers(0, 2, n_users), "is_live_streamer": rng.integers(0, 2, n_users),
        "is_video_author": rng.integers(0, 2, n_users), "follow_user_num": rng.integers(0, 500, n_users),
        "fans_user_num": rng.integers(0, 500, n_users), "friend_user_num": rng.integers(0, 50, n_users),
        "register_days": rng.integers(1, 2000, n_users),
    })
    for k in range(18):
        uf[f"onehot_feat{k}"] = rng.integers(0, 5, n_users)
    uf.to_csv(raw_dir / "user_features.csv", index=False)
    pd.DataFrame({"video_id": np.arange(n_items),
                  "feat": [str(sorted(rng.choice(30, rng.integers(1, 3), replace=False).tolist())) for _ in range(n_items)]}
                 ).to_csv(raw_dir / "item_categories.csv", index=False)
    days = pd.date_range("2020-07-05", periods=60).strftime("%Y%m%d").astype(int)
    d = pd.DataFrame([(i, day) for i in range(n_items) for day in days[::10]], columns=["video_id", "date"])
    n = len(d)
    d["author_id"] = d.video_id % 17
    d["video_type"] = np.where(d.video_id % 9 == 0, "AD", "NORMAL")
    d["upload_dt"] = "2020-06-01"
    d["upload_type"] = rng.choice(["ShortImport", "Web"], n)
    d["video_duration"] = rng.integers(5000, 60000, n).astype(float)
    d["video_tag_id"] = d.video_id % 11
    for c in ["show_cnt", "play_cnt", "complete_play_cnt", "valid_play_cnt", "like_cnt", "comment_cnt",
              "share_cnt", "follow_cnt", "collect_cnt"]:
        d[c] = rng.integers(0, 1000, n)
    d["play_progress"] = rng.random(n)
    d.to_csv(raw_dir / "item_daily_features.csv", index=False)
