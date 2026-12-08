"""Retrieval and ranking metrics."""
from __future__ import annotations

import numpy as np


def recall_at_k(topk: np.ndarray, relevant: list[np.ndarray], ks) -> dict:
    """topk: (n_users, Kmax) item ids, best first. relevant: per-user arrays of relevant ids.

    Returns, per K, the standard recall (hits / |rel|) and the truncated recall
    (hits / min(K, |rel|)), which is 1.0 for a perfect list whatever |rel| is and so
    can be compared across test sets with very different numbers of relevant items.
    Users with no relevant items are skipped.
    """
    out = {}
    mask = np.array([len(r) > 0 for r in relevant])
    n_rel = np.array([len(r) for r in relevant], dtype=float)
    hits_at = np.zeros((len(relevant), topk.shape[1]), dtype=np.int32)
    for u, rel in enumerate(relevant):
        if len(rel):
            hits_at[u] = np.cumsum(np.isin(topk[u], rel))
    for k in ks:
        h = hits_at[mask, k - 1].astype(float)
        out[f"recall@{k}"] = float(np.mean(h / n_rel[mask]))
        out[f"trecall@{k}"] = float(np.mean(h / np.minimum(k, n_rel[mask])))
    out["n_users"] = int(mask.sum())
    out["mean_relevant_per_user"] = float(n_rel[mask].mean()) if mask.any() else 0.0
    return out


def trecall_per_user(topk: np.ndarray, relevant: list[np.ndarray], k: int) -> np.ndarray:
    """Per-user truncated recall@k (hits / min(k, |rel|)); users must have >=1 relevant item."""
    hits = np.array([np.isin(topk[u, :k], r).sum() for u, r in enumerate(relevant)], dtype=float)
    return hits / np.minimum(k, np.array([len(r) for r in relevant], dtype=float))


def coverage_at_k(topk: np.ndarray, k: int, pool_size: int) -> float:
    return float(len(np.unique(topk[:, :k])) / pool_size)


def dcg(gains_sorted: np.ndarray, k: int) -> float:
    g = gains_sorted[:k]
    return float(np.sum(g / np.log2(np.arange(2, len(g) + 2))))


def ndcg_groups(scores: np.ndarray, gains: np.ndarray, group: np.ndarray, k: int,
                weights: np.ndarray | None = None) -> float:
    v = ndcg_per_group(scores, gains, group, k, weights)
    v = v[np.isfinite(v)]
    return float(np.mean(v)) if len(v) else float("nan")


def ndcg_per_group(scores: np.ndarray, gains: np.ndarray, group: np.ndarray, k: int,
                   weights: np.ndarray | None = None) -> np.ndarray:
    """Mean NDCG@k over groups (users). Rows of one group must be contiguous.

    weights (optional): per-row importance weights applied to the gains (used for
    the inverse-propensity variant); the ideal ordering uses the same weighted gains.
    """
    g = gains if weights is None else gains * weights
    bounds = np.flatnonzero(np.r_[True, group[1:] != group[:-1], True])
    vals = []
    for s, e in zip(bounds[:-1], bounds[1:]):
        gg = g[s:e]
        ideal = dcg(np.sort(gg)[::-1], k)
        if ideal <= 0:
            vals.append(np.nan)
            continue
        order = np.argsort(-scores[s:e], kind="stable")
        vals.append(dcg(gg[order], k) / ideal)
    return np.asarray(vals, dtype=float)


def topk_mean_gain(scores: np.ndarray, labels: np.ndarray, group: np.ndarray, k: int, like_threshold: float) -> dict:
    """Mean watch ratio and like rate of the top-k items per group (what the user would see)."""
    wr, like = topk_per_group(scores, labels, group, k, like_threshold)
    return {f"mean_watch_ratio@{k}": float(np.mean(wr)), f"like_rate@{k}": float(np.mean(like))}


def topk_per_group(scores, labels, group, k: int, like_threshold: float) -> tuple[np.ndarray, np.ndarray]:
    bounds = np.flatnonzero(np.r_[True, group[1:] != group[:-1], True])
    wr, like = [], []
    for s, e in zip(bounds[:-1], bounds[1:]):
        order = np.argsort(-scores[s:e], kind="stable")[:k]
        lab = labels[s:e][order]
        wr.append(lab.mean())
        like.append((lab > like_threshold).mean())
    return np.asarray(wr), np.asarray(like)
