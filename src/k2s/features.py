"""User, item, user-x-item and context features.

User/video history statistics come from the history period only (period 0). Platform-wide
engagement (item_daily_features) is cut at the time-split history cutoff for every split, so
the random-split robustness check does not see later days of platform data either.
"""
from __future__ import annotations

import ast

import numpy as np
import pandas as pd

from .config import Config
from .data import HIST

CN_OFFSET = 8 * 3600  # Kuaishou timestamps; local hour in China (UTC+8)

DAILY_SUM_COLS = ["show_cnt", "play_cnt", "complete_play_cnt", "valid_play_cnt", "like_cnt", "comment_cnt",
                  "share_cnt", "follow_cnt", "collect_cnt"]


def user_static(cfg: Config, n_users: int) -> pd.DataFrame:
    uf = pd.read_csv(cfg.raw_dir / "user_features.csv")
    out = pd.DataFrame(index=pd.RangeIndex(n_users, name="user_id"))
    uf = uf.set_index("user_id").reindex(out.index)
    deg = {"full_active": 3, "high_active": 2, "middle_active": 1, "low_active": 0}
    out["u_active_degree"] = uf["user_active_degree"].map(deg)
    for c in ["is_lowactive_period", "is_live_streamer", "is_video_author"]:
        out[f"u_{c}"] = uf[c]
    for c in ["follow_user_num", "fans_user_num", "friend_user_num", "register_days"]:
        out[f"u_log_{c}"] = np.log1p(uf[c])
    for c in [c for c in uf.columns if c.startswith("onehot_feat")]:
        out[f"u_{c}"] = uf[c]
    return out.astype("float32")


def _first_tag(s) -> int:
    try:
        v = ast.literal_eval(s) if isinstance(s, str) else []
        return int(v[0]) if len(v) else -1
    except (ValueError, SyntaxError):
        return -1


def item_static(cfg: Config, n_items: int, hist_end_ts: float) -> pd.DataFrame:
    out = pd.DataFrame(index=pd.RangeIndex(n_items, name="video_id"))
    cats = pd.read_csv(cfg.raw_dir / "item_categories.csv").set_index("video_id").reindex(out.index)
    out["i_first_tag"] = cats["feat"].map(_first_tag).fillna(-1)
    out["i_n_tags"] = cats["feat"].map(lambda s: len(ast.literal_eval(s)) if isinstance(s, str) else 0)

    daily = pd.read_csv(cfg.raw_dir / "item_daily_features.csv")
    first = daily.sort_values("date").groupby("video_id").first()
    first = first.reindex(out.index)
    out["i_author_id"] = first["author_id"].fillna(-1)
    out["i_is_ad"] = (first["video_type"] == "AD").astype(float)
    out["i_upload_type"] = first["upload_type"].astype("category").cat.codes.astype(float)
    out["i_log_duration"] = np.log1p(daily.groupby("video_id")["video_duration"].median().reindex(out.index))
    out["i_tag_id"] = first["video_tag_id"].fillna(-1)

    # Platform-wide engagement before the time-split history cutoff (the same window for every split).
    end_date = int(pd.to_datetime(hist_end_ts, unit="s").strftime("%Y%m%d"))
    past = daily[daily.date < end_date]
    cols = [c for c in DAILY_SUM_COLS if c in past.columns]
    agg = past.groupby("video_id")[cols].sum().reindex(out.index)
    show = agg["show_cnt"].replace(0, np.nan)
    out["i_log_show_cnt"] = np.log1p(agg["show_cnt"])
    for c in cols:
        if c != "show_cnt":
            out[f"i_{c.replace('_cnt', '')}_per_show"] = agg[c] / show
    if "play_progress" in past.columns:
        out["i_play_progress"] = past.groupby("video_id")["play_progress"].mean().reindex(out.index)
    return out.astype("float32")


def history_tables(hist: pd.DataFrame, items: pd.DataFrame, like_threshold: float) -> dict:
    h = hist[["user_id", "video_id", "watch_ratio"]].copy()
    h["like"] = (h.watch_ratio > like_threshold).astype("float32")
    h["wr"] = h.watch_ratio.clip(upper=10.0)
    u = h.groupby("user_id").agg(uh_n=("wr", "size"), uh_mean_wr=("wr", "mean"), uh_like_rate=("like", "mean"))
    u["uh_n"] = np.log1p(u["uh_n"])
    i = h.groupby("video_id").agg(ih_n=("wr", "size"), ih_mean_wr=("wr", "mean"), ih_like_rate=("like", "mean"))
    i["ih_n"] = np.log1p(i["ih_n"])
    h["tag"] = items["i_first_tag"].to_numpy()[h.video_id.to_numpy()]
    h["author"] = items["i_author_id"].to_numpy()[h.video_id.to_numpy()]
    ut = h.groupby(["user_id", "tag"]).agg(ut_n=("wr", "size"), ut_mean_wr=("wr", "mean"))
    ua = h.groupby(["user_id", "author"]).agg(ua_n=("wr", "size"), ua_mean_wr=("wr", "mean"))
    return {"user": u.astype("float32"), "item": i.astype("float32"), "user_tag": ut.astype("float32"),
            "user_author": ua.astype("float32")}


class FeatureBuilder:
    """Assembles the ranker's feature matrix for (user, video, timestamp) rows."""

    def __init__(self, cfg: Config, big: pd.DataFrame, n_users: int, n_items: int):
        hist = big[big.period == HIST]
        self.users = user_static(cfg, n_users)
        # time-split history cutoff (data.py's t1), whatever split produced `big`
        self.items = item_static(cfg, n_items, float(np.quantile(big.timestamp.to_numpy(), cfg.q_hist)))
        self.hist = history_tables(hist, self.items, cfg.like_threshold)
        # dense lookups for speed at serving time
        self.u_mat = self.users.join(self.hist["user"]).astype("float32")
        self.i_mat = self.items.join(self.hist["item"]).astype("float32")
        self.ut = self.hist["user_tag"]
        self.ua = self.hist["user_author"]
        self.columns = None

    def build(self, user_ids: np.ndarray, video_ids: np.ndarray, timestamps: np.ndarray,
              retrieval_score: np.ndarray | None = None) -> pd.DataFrame:
        user_ids = np.asarray(user_ids)
        video_ids = np.asarray(video_ids)
        U = self.u_mat.to_numpy()[user_ids]
        I = self.i_mat.to_numpy()[video_ids]
        df = pd.DataFrame(np.hstack([U, I]), columns=list(self.u_mat.columns) + list(self.i_mat.columns))
        tag = self.items["i_first_tag"].to_numpy()[video_ids]
        author = self.items["i_author_id"].to_numpy()[video_ids]
        ut = self.ut.reindex(pd.MultiIndex.from_arrays([user_ids, tag]))
        ua = self.ua.reindex(pd.MultiIndex.from_arrays([user_ids, author]))
        df["ut_n"], df["ut_mean_wr"] = np.log1p(ut["ut_n"].to_numpy()), ut["ut_mean_wr"].to_numpy()
        df["ua_n"], df["ua_mean_wr"] = np.log1p(ua["ua_n"].to_numpy()), ua["ua_mean_wr"].to_numpy()
        df["ut_wr_lift"] = df["ut_mean_wr"] - df["uh_mean_wr"]
        local = np.asarray(timestamps, dtype=np.float64) + CN_OFFSET
        df["ctx_hour"] = (local % 86400) // 3600
        df["ctx_weekday"] = (local // 86400 + 3) % 7  # 1970-01-01 was a Thursday
        df["tt_score"] = np.nan if retrieval_score is None else retrieval_score
        if self.columns is None:
            self.columns = list(df.columns)
        return df[self.columns].astype("float32")
