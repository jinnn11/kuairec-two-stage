"""Candidate retrieval: popularity and item-kNN baselines, plus shared top-K search.

Every retriever exposes `score(users) -> (len(users), n_items) float32` over the
full item id space; `topk` restricts that to a candidate pool and removes items a
user has already seen.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import scipy.sparse as sp


def interaction_matrix(df: pd.DataFrame, n_users: int, n_items: int, values=None) -> sp.csr_matrix:
    v = np.ones(len(df), dtype=np.float32) if values is None else np.asarray(values, dtype=np.float32)
    return sp.csr_matrix((v, (df.user_id.to_numpy(), df.video_id.to_numpy())), shape=(n_users, n_items))


class Popularity:
    name = "popularity"

    def __init__(self, n_items: int):
        self.n_items = n_items

    def fit(self, positives: pd.DataFrame) -> "Popularity":
        cnt = np.bincount(positives.video_id.to_numpy(), minlength=self.n_items).astype(np.float32)
        self.item_score = cnt / max(cnt.max(), 1.0)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        return np.broadcast_to(self.item_score, (len(users), self.n_items)).copy()


class ItemKNN:
    """Cosine item-item similarity on the binary 'like' matrix, top-N neighbours kept."""

    name = "item_knn"

    def __init__(self, n_users: int, n_items: int, neighbors: int = 200):
        self.n_users, self.n_items, self.neighbors = n_users, n_items, neighbors

    def fit(self, positives: pd.DataFrame) -> "ItemKNN":
        X = interaction_matrix(positives.drop_duplicates(["user_id", "video_id"]), self.n_users, self.n_items)
        norms = np.sqrt(np.asarray(X.power(2).sum(axis=0)).ravel())
        norms[norms == 0] = 1.0
        Xn = X @ sp.diags(1.0 / norms)
        S = (Xn.T @ Xn).toarray().astype(np.float32)
        np.fill_diagonal(S, 0.0)
        if self.neighbors < self.n_items:
            # keep the top-N neighbours of each item (per row), in row chunks to bound memory
            rows, cols, vals = [], [], []
            for s in range(0, self.n_items, 1024):
                blk = S[s:s + 1024]
                keep = np.argpartition(-blk, self.neighbors - 1, axis=1)[:, :self.neighbors]
                v = np.take_along_axis(blk, keep, axis=1)
                r = np.repeat(np.arange(s, s + len(blk)), self.neighbors)
                rows.append(r), cols.append(keep.ravel()), vals.append(v.ravel())
            del S
            vals = np.concatenate(vals)
            nz = vals > 0
            self.S = sp.csr_matrix((vals[nz], (np.concatenate(rows)[nz], np.concatenate(cols)[nz])),
                                   shape=(self.n_items, self.n_items))
        else:
            self.S = sp.csr_matrix(S)
        self.X = X.tocsr()
        pop = np.asarray(X.sum(axis=0)).ravel().astype(np.float32)
        self.pop = pop / max(pop.max(), 1.0)
        return self

    def score(self, users: np.ndarray) -> np.ndarray:
        s = (self.X[users] @ self.S).toarray().astype(np.float32)
        return s + 1e-4 * self.pop  # popularity breaks ties for users with no likes


def seen_lists(df: pd.DataFrame, n_users: int) -> list[np.ndarray]:
    out = [np.empty(0, dtype=np.int64) for _ in range(n_users)]
    for u, g in df.groupby("user_id").video_id:
        out[u] = g.to_numpy()
    return out


def topk(model, users: np.ndarray, pool: np.ndarray, k: int, seen: list[np.ndarray] | None = None,
         batch: int = 512) -> np.ndarray:
    """Top-k item ids from `pool` for each user, best first; seen items are excluded."""
    pool = np.asarray(pool)
    pos_in_pool = np.full(pool.max() + 1, -1, dtype=np.int64)
    pos_in_pool[pool] = np.arange(len(pool))
    out = np.empty((len(users), k), dtype=np.int64)
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        sc = model.score(ub)[:, pool]
        if seen is not None:
            for r, u in enumerate(ub):
                si = seen[u]
                si = si[si < len(pos_in_pool)]
                p = pos_in_pool[si]
                sc[r, p[p >= 0]] = -np.inf
        part = np.argpartition(-sc, k - 1, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(sc, part, axis=1), axis=1, kind="stable")
        out[s:s + batch] = pool[np.take_along_axis(part, order, axis=1)]
    return out
