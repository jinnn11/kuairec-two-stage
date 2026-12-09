"""Shared settings for the pipeline."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    raw_dir: Path = Path("data/raw/KuaiRec/data")  # unzipped KuaiRec CSVs
    work_dir: Path = Path("data/processed")  # parquet splits, features
    artifact_dir: Path = Path("artifacts")  # trained models, embeddings
    results_dir: Path = Path("results")
    figures_dir: Path = Path("figures")

    # Temporal split of the big matrix (after removing small-matrix pairs):
    # history (fit retrieval + feature stats) < q_hist <= ranker-train < q_rank <= test
    q_hist: float = 0.6
    q_rank: float = 0.8
    # "time": split by timestamp quantiles (main results). "random": assign each big-matrix
    # interaction to a period at random with the same 60/20/20 shares (robustness check;
    # leaks future interactions into training).
    split: str = "time"
    random_split_seed: int = 7

    # "Like" proxy suggested by the dataset authors: watch_ratio > 2.0
    like_threshold: float = 2.0
    gain_cap: float = 5.0  # NDCG gain = min(watch_ratio, gain_cap)

    ks: tuple[int, ...] = (20, 50, 100, 200)
    n_candidates: int = 200  # retrieval -> ranking hand-off
    ndcg_k: int = 10

    # Ranker training rows: cap per user in the ranker-train period
    rank_rows_per_user: int = 200
    # Logged ranking eval: cap logged test impressions per user
    eval_rows_per_user: int = 300

    # Two-tower
    tt_dim: int = 64
    tt_epochs: int = 8
    tt_batch: int = 4096
    tt_lr: float = 3e-3
    tt_temperature: float = 0.05

    knn_neighbors: int = 200
    seed: int = 7

    extra: dict = field(default_factory=dict)

    def ensure_dirs(self) -> None:
        for d in (self.work_dir, self.artifact_dir, self.results_dir, self.figures_dir):
            Path(d).mkdir(parents=True, exist_ok=True)
