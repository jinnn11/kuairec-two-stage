"""Robustness check: split the big matrix at random by interaction instead of by time.

Same 60/20/20 history / ranker-train / test shares, split seeds 7, 8, 9; features, models,
hyperparameters and the model seed are unchanged. The platform engagement features
(item_daily_features) use the time split's window (days before the time-split history
cutoff) under every split. Each seed gets its own processed data, artifacts and results
under results/random_split/seed<N>/; the summary next to the time-split numbers goes to
results/random_split_summary.json and .md.

A random split puts future interactions into training (later views of a video inform its
history statistics and embeddings), so it flatters logged evaluation; it tests whether the
logged-vs-full-information gap needs the time split, not which protocol is right.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from k2s.analysis import bootstrap, selection
from k2s.config import Config
from k2s.data import HIST, TEST, prepare
from k2s.pipeline import run_ranking, run_retrieval

R = Path("results")
RETRIEVERS = ["two_tower", "two_tower_no_logq", "item_knn", "popularity", "random"]


def cfg_for(seed: int) -> Config:
    return Config(split="random", random_split_seed=seed, work_dir=Path(f"data/processed_random_s{seed}"),
                  artifact_dir=Path(f"artifacts/random_s{seed}"), results_dir=R / "random_split" / f"seed{seed}")


def churn(cfg: Config) -> dict:
    big = pd.read_parquet(cfg.work_dir / "big.parquet", columns=["video_id", "period"])
    h, te = big[big.period == HIST], big[big.period == TEST]
    return {"test_views_on_items_unseen_in_history": float(1 - te.video_id.isin(h.video_id.unique()).mean())}


def run(seed: int) -> None:
    cfg = cfg_for(seed)
    cfg.ensure_dirs()
    print(f"=== random split seed {seed}", flush=True)
    prepare(cfg)
    run_retrieval(cfg)
    run_ranking(cfg)
    bootstrap(cfg)
    selection(cfg)
    with open(cfg.results_dir / "churn.json", "w") as f:
        json.dump(churn(cfg), f, indent=2)


def summarize(label: str, b: dict, s: dict, grid: pd.DataFrame, churn_share: float) -> dict:
    r = b["retrieval_recall@100"]
    lo = sorted(RETRIEVERS, key=lambda m: -r["logged"][m]["mean"])
    fo = sorted(RETRIEVERS, key=lambda m: -r["full_info"][m]["mean"])
    top = grid.sort_values("val_like_rate@10", ascending=False).head(3)
    return {
        "split": label, "test_views_on_items_unseen_in_history": churn_share,
        "retrieval_recall@100": {p: {m: r[p][m] for m in RETRIEVERS} for p in ["logged", "full_info"]},
        "retrieval_order_logged": lo, "retrieval_order_full_info": fo,
        "two_tower_rank_logged": lo.index("two_tower") + 1, "two_tower_rank_full_info": fo.index("two_tower") + 1,
        "full_info_item_knn_over_two_tower": b["full_info_item_knn_over_two_tower"],
        "share_of_resamples_with_rank_flip": b["share_of_resamples_with_rank_flip"],
        "lgbm_lift_over_popularity_logged": b["lgbm_lift_over_popularity_logged"],
        "lgbm_lift_over_popularity_full_info": b["lgbm_lift_over_popularity_full_info_two_stage"],
        "lift_ratio_logged_over_full_info": b["lift_ratio_logged_over_full_info"],
        "selection": {"logged_pick": s["logged_eval_pick"], "full_info_pick": s["full_info_pick_on_validation"],
                      "validation_top3": top.to_dict("records"),
                      "validation_gap_first_to_second": float(top["val_like_rate@10"].iloc[0] - top["val_like_rate@10"].iloc[1]),
                      "test_like_rate@10": s["test_like_rate@10"],
                      "gain_points": s["gain_full_info_pick_minus_logged_pick"], "relative_gain": s["relative_gain"],
                      "n_validation_users": s["n_validation_users"], "n_test_users": s["n_test_users"]},
    }


def summary(seeds) -> None:
    # Time-split row: recompute the published bootstrap in memory (same rng, unrounded values).
    main = Config()
    rows = [summarize("time (main results)", bootstrap(main, save=False),
                      json.loads((R / "selection.json").read_text()),
                      pd.read_csv(R / "selection_grid_validation.csv"),
                      json.loads((R / "headline.json").read_text())["item_churn"]["test_views_on_items_unseen_in_history"])]
    for seed in seeds:
        c = cfg_for(seed)
        rows.append(summarize(f"random, seed {seed}", json.loads((c.results_dir / "bootstrap_ci.json").read_text()),
                              json.loads((c.results_dir / "selection.json").read_text()),
                              pd.read_csv(c.results_dir / "selection_grid_validation.csv"),
                              json.loads((c.results_dir / "churn.json").read_text())["test_views_on_items_unseen_in_history"]))
    with open(R / "random_split_summary.json", "w") as f:
        json.dump(rows, f, indent=2)

    def pct(x):
        m = x.get("point", x.get("mean"))
        lo, hi = x["ci95"]
        return f"{m * 100:+.1f}% [{lo * 100:+.1f}, {hi * 100:+.1f}]"

    def num(x, d):
        m = x.get("point", x.get("mean"))
        lo, hi = x["ci95"]
        return f"{m:.{d}f} [{lo:.{d}f}, {hi:.{d}f}]"

    def pick(p):
        return f"{p['retriever']} {p['n_candidates']} + {p['ranker']}"

    lines = ["# Random split vs time split", "",
             "Generated by scripts/run_random_split.py. 95% bootstrap CIs over users (2,000 resamples).",
             "Platform engagement features use the time split's window under every split.", "",
             "| Split | Test views of videos unseen in history | Two-tower rank (logged / full info) | "
             "Item-kNN over two-tower, full info | LightGBM gain over popularity, logged | ... full info | "
             "Overstatement ratio | Validation pick (gap to 2nd, pts) | Test like rate: logged pick | ... full-info pick | Gain (pts) |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        s = r["selection"]
        t, g = s["test_like_rate@10"], s["gain_points"]
        lines.append(
            f"| {r['split']} | {r['test_views_on_items_unseen_in_history']:.1%} | "
            f"{r['two_tower_rank_logged']} / {r['two_tower_rank_full_info']} | {pct(r['full_info_item_knn_over_two_tower'])} | "
            f"{pct(r['lgbm_lift_over_popularity_logged'])} | {pct(r['lgbm_lift_over_popularity_full_info'])} | "
            f"{num(r['lift_ratio_logged_over_full_info'], 1)}x | {pick(s['full_info_pick'])} "
            f"({s['validation_gap_first_to_second'] * 100:.2f}) | {pick(s['logged_pick'])}: {num(t['logged_pick'], 3)} | "
            f"{num(t['full_info_pick'], 3)} | {g['points'] * 100:+.1f} [{g['ci95'][0] * 100:+.1f}, {g['ci95'][1] * 100:+.1f}] |")
    lines += ["", "## Retriever order by Recall@100", "", "| Split | Logged | Full information |", "|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['split']} | {' > '.join(r['retrieval_order_logged'])} | {' > '.join(r['retrieval_order_full_info'])} |")
    lines += ["", "## Recall@100 per retriever", "", "| Split | Protocol | " + " | ".join(RETRIEVERS) + " |",
              "|---|---|" + "---|" * len(RETRIEVERS)]
    for r in rows:
        for p in ["logged", "full_info"]:
            lines.append(f"| {r['split']} | {p} | " + " | ".join(num(r["retrieval_recall@100"][p][m], 4)
                                                               for m in RETRIEVERS) + " |")
    (R / "random_split_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("seeds", nargs="*", type=int, default=[7, 8, 9], help="random split seeds (default: 7 8 9)")
    ap.add_argument("--summary-only", action="store_true", help="only rebuild the summary from existing seed results")
    args = ap.parse_args()
    if not args.summary_only:
        for sd in args.seeds:
            run(sd)
    summary(args.seeds)
