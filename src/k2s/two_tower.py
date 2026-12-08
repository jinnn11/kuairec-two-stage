"""Two-tower retrieval model (PyTorch, MPS or CPU).

User tower: user-id embedding + user features. Item tower: video-id embedding,
first-tag embedding + item features. Trained on history-period likes with an
in-batch softmax and log-Q correction for popularity sampling bias.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F


def device() -> torch.device:
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def standardize(X: np.ndarray) -> np.ndarray:
    X = X.astype(np.float32).copy()
    mu = np.nanmean(X, axis=0)
    sd = np.nanstd(X, axis=0)
    sd[~np.isfinite(sd) | (sd == 0)] = 1.0
    mu[~np.isfinite(mu)] = 0.0
    X = (X - mu) / sd
    X[~np.isfinite(X)] = 0.0
    return X


class Tower(nn.Module):
    def __init__(self, n_ids: int, n_feats: int, dim: int, n_tags: int = 0):
        super().__init__()
        self.id_emb = nn.Embedding(n_ids, dim)
        nn.init.normal_(self.id_emb.weight, std=0.05)
        self.tag_emb = nn.Embedding(n_tags + 1, 16) if n_tags else None
        in_dim = dim + n_feats + (16 if n_tags else 0)
        self.mlp = nn.Sequential(nn.Linear(in_dim, 2 * dim), nn.ReLU(), nn.Linear(2 * dim, dim))

    def forward(self, ids, feats, tags=None):
        parts = [self.id_emb(ids), feats]
        if self.tag_emb is not None:
            parts.append(self.tag_emb(tags))
        return F.normalize(self.mlp(torch.cat(parts, dim=-1)), dim=-1)


class TwoTower:
    name = "two_tower"

    def __init__(self, user_feats: np.ndarray, item_feats: np.ndarray, item_tags: np.ndarray, dim: int = 64,
                 temperature: float = 0.05, seed: int = 7, logq: bool = True):
        torch.manual_seed(seed)
        np.random.seed(seed)
        self.dev = device()
        self.uf = torch.tensor(standardize(user_feats), device=self.dev)
        self.itf = torch.tensor(standardize(item_feats), device=self.dev)
        tags = np.asarray(item_tags, dtype=np.int64)
        tags = np.where(tags < 0, tags.max() + 1, tags)
        self.tags = torch.tensor(tags, device=self.dev)
        self.n_users, self.n_items = len(user_feats), len(item_feats)
        self.user_tower = Tower(self.n_users, self.uf.shape[1], dim).to(self.dev)
        self.item_tower = Tower(self.n_items, self.itf.shape[1], dim, n_tags=int(tags.max()) + 1).to(self.dev)
        self.temperature = temperature
        self.logq_correction = logq
        self.log = []

    def _users(self, u):
        return self.user_tower(u, self.uf[u])

    def _items(self, i):
        return self.item_tower(i, self.itf[i], self.tags[i])

    def fit(self, positives: pd.DataFrame, epochs: int = 8, batch: int = 4096, lr: float = 3e-3,
            verbose: bool = True) -> "TwoTower":
        u = torch.tensor(positives.user_id.to_numpy(), dtype=torch.long)
        i = torch.tensor(positives.video_id.to_numpy(), dtype=torch.long)
        freq = np.bincount(positives.video_id.to_numpy(), minlength=self.n_items).astype(np.float64) + 1.0
        logq = torch.tensor(np.log(freq / freq.sum()), dtype=torch.float32, device=self.dev)
        if not self.logq_correction:
            logq = torch.zeros_like(logq)
        params = list(self.user_tower.parameters()) + list(self.item_tower.parameters())
        opt = torch.optim.Adam(params, lr=lr)
        n = len(u)
        for ep in range(epochs):
            t0, total, steps = time.time(), 0.0, 0
            perm = torch.randperm(n)
            for s in range(0, n, batch):
                idx = perm[s:s + batch]
                ub, ib = u[idx].to(self.dev), i[idx].to(self.dev)
                q, c = self._users(ub), self._items(ib)
                logits = q @ c.T / self.temperature - logq[ib][None, :]
                same = ib[None, :] == ib[:, None]
                logits = logits.masked_fill(same & ~torch.eye(len(ib), dtype=torch.bool, device=self.dev), -1e9)
                loss = F.cross_entropy(logits, torch.arange(len(ib), device=self.dev))
                opt.zero_grad()
                loss.backward()
                opt.step()
                total += loss.detach()
                steps += 1
            self.log.append({"epoch": ep + 1, "loss": float(total) / steps, "seconds": time.time() - t0})
            if verbose:
                print(f"two-tower epoch {ep + 1}: loss {float(total) / steps:.4f} ({time.time() - t0:.1f}s)", flush=True)
        self.export()
        return self

    @torch.no_grad()
    def export(self) -> None:
        self.user_tower.eval(), self.item_tower.eval()
        U, I = [], []
        for s in range(0, self.n_users, 8192):
            U.append(self._users(torch.arange(s, min(s + 8192, self.n_users), device=self.dev)).cpu())
        for s in range(0, self.n_items, 8192):
            I.append(self._items(torch.arange(s, min(s + 8192, self.n_items), device=self.dev)).cpu())
        self.user_emb = torch.cat(U).numpy().astype(np.float32)
        self.item_emb = torch.cat(I).numpy().astype(np.float32)
        self.user_tower.train(), self.item_tower.train()

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.user_emb[users] @ self.item_emb.T

    def pair_score(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", self.user_emb[users], self.item_emb[items])


class EmbeddingScorer:
    """Score from exported embeddings only (used at serving time; no torch needed)."""

    name = "two_tower"

    def __init__(self, user_emb: np.ndarray, item_emb: np.ndarray):
        self.user_emb, self.item_emb = user_emb, item_emb

    def score(self, users: np.ndarray) -> np.ndarray:
        return self.user_emb[users] @ self.item_emb.T

    def pair_score(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.einsum("ij,ij->i", self.user_emb[users], self.item_emb[items])
