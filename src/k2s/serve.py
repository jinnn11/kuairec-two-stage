"""FastAPI endpoint for the two-stage path: two-tower retrieval -> LightGBM ranking.

Run:  uvicorn k2s.serve:create_app --factory --port 8000
"""
from __future__ import annotations

import pickle
import time

import lightgbm as lgb
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException

from .config import Config
from .data import TEST


def create_app(cfg: Config | None = None) -> FastAPI:
    cfg = cfg or Config()
    with open(cfg.artifact_dir / "features.pkl", "rb") as f:
        fb = pickle.load(f)
    emb = np.load(cfg.artifact_dir / "two_tower.npz")
    user_emb, item_emb = emb["user_emb"], emb["item_emb"]
    ranker = lgb.Booster(model_file=str(cfg.artifact_dir / "lgbm_lambdarank.txt"))
    big = pd.read_parquet(cfg.work_dir / "big.parquet", columns=["user_id", "video_id", "period"])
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
    def recommend(user_id: int, k: int = 10, n_candidates: int = cfg.n_candidates):
        if not 0 <= user_id < user_emb.shape[0]:
            raise HTTPException(404, "unknown user")
        t0 = time.perf_counter()
        scores = item_emb @ user_emb[user_id]
        scores[~in_catalog] = -np.inf
        s = seen.get(user_id)
        if s is not None:
            scores[s] = -np.inf
        cand = np.argpartition(-scores, n_candidates - 1)[:n_candidates]
        t1 = time.perf_counter()
        X = fb.build(np.full(len(cand), user_id), cand, np.full(len(cand), time.time()), scores[cand])
        t2 = time.perf_counter()
        pred = ranker.predict(X, num_threads=1)
        order = np.argsort(-pred)[:k]
        t3 = time.perf_counter()
        return {
            "user_id": user_id,
            "items": [int(i) for i in cand[order]],
            "scores": [round(float(p), 4) for p in pred[order]],
            "timings_ms": {"retrieval": (t1 - t0) * 1e3, "features": (t2 - t1) * 1e3,
                           "ranking": (t3 - t2) * 1e3, "total": (t3 - t0) * 1e3},
        }

    return app
