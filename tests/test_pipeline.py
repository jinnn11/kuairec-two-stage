"""Pipeline tests on a tiny synthetic KuaiRec-shaped sample."""
from __future__ import annotations

import importlib.util
import json

import numpy as np
import pandas as pd
import pytest

from k2s.config import Config
from k2s.data import load_processed, pair_key, prepare, write_synthetic
from k2s.metrics import coverage_at_k, ndcg_groups, recall_at_k

HAS_TORCH = importlib.util.find_spec("torch") is not None
HAS_LGB = importlib.util.find_spec("lightgbm") is not None


@pytest.fixture(scope="module")
def cfg(tmp_path_factory):
    root = tmp_path_factory.mktemp("k2s")
    write_synthetic(root / "raw")
    c = Config(raw_dir=root / "raw", work_dir=root / "work", artifact_dir=root / "art",
               results_dir=root / "results", figures_dir=root / "fig", ks=(5, 10), n_candidates=10,
               ndcg_k=5, knn_neighbors=20, tt_epochs=2, tt_batch=256, rank_rows_per_user=30, eval_rows_per_user=30)
    prepare(c)
    return c


def test_metrics_basic():
    top = np.array([[1, 2, 3, 4], [9, 8, 7, 6]])
    rel = [np.array([1, 3]), np.array([5])]
    r = recall_at_k(top, rel, ks=(2, 4))
    assert r["recall@2"] == pytest.approx((0.5 + 0.0) / 2)
    assert r["trecall@4"] == pytest.approx((1.0 + 0.0) / 2)
    assert coverage_at_k(top, 2, 10) == pytest.approx(0.4)
    gains = np.array([3.0, 1.0, 0.0, 2.0])
    grp = np.array([0, 0, 1, 1])
    assert ndcg_groups(gains, gains, grp, k=2) == pytest.approx(1.0)
    assert ndcg_groups(-gains, gains, grp, k=2) < 1.0


def test_small_pairs_removed_and_split(cfg):
    big, small = load_processed(cfg)
    assert not np.isin(pair_key(big.user_id, big.video_id), pair_key(small.user_id, small.video_id)).any()
    assert not big.duplicated(["user_id", "video_id"]).any()
    assert set(big.period.unique()) == {0, 1, 2}
    t = big.groupby("period").timestamp.agg(["min", "max"])
    assert t.loc[0, "max"] <= t.loc[1, "min"] and t.loc[1, "max"] <= t.loc[2, "min"]
    stats = json.loads((cfg.results_dir / "data_split.json").read_text())
    assert stats["big_rows_overlapping_small_pairs"] > 0


def test_features_no_future_leak(cfg):
    from k2s.features import FeatureBuilder

    big, small = load_processed(cfg)
    fb = FeatureBuilder(cfg, big, 80, 120)
    hist_users = big[big.period == 0].user_id.unique()
    X = fb.build(np.array([hist_users[0]]), np.array([0]), np.array([1.6e9]))
    assert X.shape[0] == 1 and "uh_mean_wr" in X.columns and "ctx_hour" in X.columns
    # history stats must equal a direct recomputation from the history period only
    h = big[(big.period == 0) & (big.user_id == hist_users[0])]
    assert X["uh_mean_wr"].iloc[0] == pytest.approx(h.watch_ratio.clip(upper=10).mean(), rel=1e-5)


def test_retrieval_baselines(cfg):
    from k2s.pipeline import run_retrieval

    models = ("random", "popularity", "item_knn") + (("two_tower",) if HAS_TORCH else ())
    out = run_retrieval(cfg, models=models)
    assert set(out.protocol) == {"logged", "logged_small_users", "full_info"}
    assert out["trecall@10"].between(0, 1).all() and out["coverage@10"].between(0, 1).all()
    full = out[out.protocol == "full_info"]
    assert (full.pool_size == 30).all()


@pytest.mark.skipif(not (HAS_TORCH and HAS_LGB), reason="needs torch + lightgbm")
def test_ranking_and_serving(cfg):
    from k2s.pipeline import run_ranking

    out = run_ranking(cfg)
    assert set(out.eval_set) == {"logged", "full_info_two_stage", "full_info_random_candidates"}
    assert out["ndcg@5"].between(0, 1).all()

    from fastapi.testclient import TestClient

    from k2s.serve import create_app

    client = TestClient(create_app(cfg, pipeline="union"))
    r = client.get("/recommend/3", params={"k": 5, "n_candidates": 10})
    assert r.status_code == 200
    body = r.json()
    assert len(body["items"]) == 5 and "timings_ms" in body


@pytest.mark.skipif(not (HAS_TORCH and HAS_LGB), reason="needs torch + lightgbm")
def test_analysis(cfg):
    from k2s.analysis import bootstrap, interleave, selection

    assert list(interleave(np.array([1, 2, 3]), np.array([2, 4, 5]), 4)) == [1, 2, 4, 3]
    b = bootstrap(cfg)
    lo, hi = b["two_stage_like_rate@10"]["lgbm_regression"]["ci95"]
    assert lo <= b["two_stage_like_rate@10"]["lgbm_regression"]["mean"] <= hi
    s = selection(cfg, ns=(5, 10))
    assert s["n_validation_users"] > 0 and s["grid_size"] == 4 * 2 * 2
    assert s["logged_eval_pick"]["retriever"] == "two_tower"
