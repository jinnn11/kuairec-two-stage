"""FastAPI endpoint for the two-stage path: two-tower retrieval -> LightGBM ranking.

Run:  uvicorn k2s.serve:create_app --factory --port 8000
Set K2S_PIPELINE=union to serve the pipeline chosen on full-information validation users
(item-kNN and two-tower candidates interleaved, 400 in total) instead of two-tower top-200.
"""
from __future__ import annotations

import os
import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from .config import Config
from .data import HIST, TEST


def load_or_fit_knn(cfg: Config, big: pd.DataFrame | None = None, n_users: int | None = None,
                    n_items: int | None = None):
    """Item-kNN for serving, cached in artifacts/item_knn.npz so each worker process just loads it.

    The cache stores the settings and a fingerprint of the training likes; any mismatch refits it.
    """
    import hashlib

    import scipy.sparse as sp

    from .retrieval import ItemKNN

    if big is None:
        big = pd.read_parquet(cfg.work_dir / "big.parquet", columns=["user_id", "video_id", "period", "watch_ratio"])
    if n_users is None or n_items is None:
        emb = np.load(cfg.artifact_dir / "two_tower.npz")
        n_users, n_items = emb["user_emb"].shape[0], emb["item_emb"].shape[0]
    hist = big[(big.period == HIST) & (big.watch_ratio > cfg.like_threshold)]
    h = hashlib.sha1()
    h.update(np.ascontiguousarray(hist.user_id.to_numpy(np.int64)).tobytes())
    h.update(np.ascontiguousarray(hist.video_id.to_numpy(np.int64)).tobytes())
    meta = {"knn_neighbors": cfg.knn_neighbors, "like_threshold": cfg.like_threshold, "n_users": n_users,
            "n_items": n_items, "fingerprint": h.hexdigest()}
    path = cfg.artifact_dir / "item_knn.npz"
    if path.exists():
        z = np.load(path)
        stored = {k: z[k].item() if k in z.files else None for k in meta}
        if stored == meta:
            m = ItemKNN(n_users, n_items, cfg.knn_neighbors)
            m.S = sp.csr_matrix((z["S_data"], z["S_indices"], z["S_indptr"]), shape=(n_items, n_items))
            m.X = sp.csr_matrix((z["X_data"], z["X_indices"], z["X_indptr"]), shape=(n_users, n_items))
            m.pop = z["pop"]
            m.loaded_from_cache = True
            return m
    m = ItemKNN(n_users, n_items, cfg.knn_neighbors).fit(hist)
    np.savez(path, S_data=m.S.data, S_indices=m.S.indices, S_indptr=m.S.indptr,
             X_data=m.X.data, X_indices=m.X.indices, X_indptr=m.X.indptr, pop=m.pop, **meta)
    m.loaded_from_cache = False
    return m


def create_app(cfg: Config | None = None, pipeline: str | None = None) -> FastAPI:
    cfg = cfg or Config()
    pipeline = pipeline or os.environ.get("K2S_PIPELINE", "two_tower")
    default_n = 400 if pipeline == "union" else cfg.n_candidates
    with open(cfg.artifact_dir / "features.pkl", "rb") as f:
        fb = pickle.load(f)
    emb = np.load(cfg.artifact_dir / "two_tower.npz")
    user_emb, item_emb = emb["user_emb"], emb["item_emb"]
    ranker = lgb.Booster(model_file=str(cfg.artifact_dir / "lgbm_regression.txt"))
    big = pd.read_parquet(cfg.work_dir / "big.parquet", columns=["user_id", "video_id", "period", "watch_ratio"])
    knn = load_or_fit_knn(cfg, big, user_emb.shape[0], item_emb.shape[0]) if pipeline == "union" else None
    seen_df = big[big.period != TEST]
    seen = {int(u): g.to_numpy() for u, g in seen_df.groupby("user_id").video_id}
    catalog = np.sort(big.video_id.unique())
    del big, seen_df
    in_catalog = np.zeros(item_emb.shape[0], dtype=bool)
    in_catalog[catalog] = True

    app = FastAPI(title="KuaiRec two-stage recommender")

    @app.get("/health")
    def health():
        return {"status": "ok", "users": int(user_emb.shape[0]), "catalog": int(in_catalog.sum())}

    @app.get("/recommend/{user_id}")
    def recommend(user_id: int, k: int = 10, n_candidates: int = default_n):
        if not 0 <= user_id < user_emb.shape[0]:
            raise HTTPException(404, "unknown user")
        t0 = time.perf_counter()
        scores = item_emb @ user_emb[user_id]
        scores[~in_catalog] = -np.inf
        s = seen.get(user_id)
        if s is not None:
            scores[s] = -np.inf
        if knn is None:
            cand = np.argpartition(-scores, n_candidates - 1)[:n_candidates]
        else:  # interleave item-kNN and two-tower lists, n_candidates unique items
            ks = knn.score(np.array([user_id]))[0]
            ks[~np.isfinite(scores)] = -np.inf
            half = n_candidates
            a = np.argpartition(-ks, half - 1)[:half]
            a = a[np.argsort(-ks[a])]
            b = np.argpartition(-scores, half - 1)[:half]
            b = b[np.argsort(-scores[b])]
            _, first = np.unique(np.column_stack([a, b]).ravel(), return_index=True)
            cand = np.column_stack([a, b]).ravel()[np.sort(first)][:n_candidates]
        t1 = time.perf_counter()
        X = fb.build(np.full(len(cand), user_id), cand, np.full(len(cand), time.time()), scores[cand])
        t2 = time.perf_counter()
        pred = ranker.predict(X, num_threads=1)
        order = np.argsort(-pred)[:k]
        t3 = time.perf_counter()
        return {
            "user_id": user_id, "pipeline": pipeline, "worker_pid": os.getpid(),
            "items": [int(i) for i in cand[order]],
            "scores": [round(float(p), 4) for p in pred[order]],
            "timings_ms": {"retrieval": (t1 - t0) * 1e3, "features": (t2 - t1) * 1e3,
                           "ranking": (t3 - t2) * 1e3, "total": (t3 - t0) * 1e3},
        }

    return app
