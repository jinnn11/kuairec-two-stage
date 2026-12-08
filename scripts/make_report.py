"""Compare evaluation protocols per stage and draw the figures.

Reads results/retrieval_metrics.csv, results/ranking_metrics.csv and (if present)
results/serving_latency.json. Writes results/protocol_comparison.csv,
results/protocol_comparison.md and figures/*.png.
"""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from scipy.stats import kendalltau

R, F = Path("results"), Path("figures")
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 150, "savefig.bbox": "tight"})

RET_LABEL = {"random": "Random", "popularity": "Popularity", "item_knn": "Item-kNN", "two_tower": "Two-tower (log-Q)",
             "two_tower_no_logq": "Two-tower (no log-Q)"}
RANK_LABEL = {"random": "Random", "popularity": "Popularity", "two_tower": "Two-tower score",
              "lgbm_regression": "LightGBM regression", "lgbm_lambdarank": "LightGBM LambdaRank"}


def compare(df: pd.DataFrame, a: str, b: str, metric: str, baseline: str, stage: str) -> tuple[pd.DataFrame, dict]:
    t = df.pivot(index="model", columns="col", values=metric)[[a, b]]
    t["rank_" + a] = t[a].rank(ascending=False).astype(int)
    t["rank_" + b] = t[b].rank(ascending=False).astype(int)
    t["ratio_" + b + "_over_" + a] = t[b] / t[a]
    t["lift_vs_" + baseline + "_" + a] = t[a] / t.loc[baseline, a] - 1
    t["lift_vs_" + baseline + "_" + b] = t[b] / t.loc[baseline, b] - 1
    tau = kendalltau(t[a], t[b]).statistic
    best_a, best_b = t[a].idxmax(), t[b].idxmax()
    summary = {"stage": stage, "metric": metric, "protocol_a": a, "protocol_b": b, "kendall_tau": round(float(tau), 3),
               "best_a": best_a, "best_b": best_b, "same_winner": bool(best_a == best_b)}
    return t.sort_values(b, ascending=False), summary


def bar_pair(ax, labels, a_vals, b_vals, a_name, b_name, title, xlabel):
    import numpy as np

    y = np.arange(len(labels))
    h = 0.36
    ax.barh(y - h / 2 - 0.01, a_vals, height=h, color=BLUE, label=a_name)
    ax.barh(y + h / 2 + 0.01, b_vals, height=h, color=ORANGE, label=b_name)
    for yy, v in zip(y, a_vals):
        ax.text(v, yy - h / 2, f" {v:.3f}", va="center", fontsize=8, color=INK)
    for yy, v in zip(y, b_vals):
        ax.text(v, yy + h / 2, f" {v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(max(a_vals), max(b_vals)) * 1.22)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1, fontsize=8)


def panels(ax, labels, vals, color, title, xlabel):
    import numpy as np

    y = np.arange(len(labels))
    ax.barh(y, vals, height=0.6, color=color)
    best = int(np.argmax(vals))
    for yy, v in zip(y, vals):
        ax.text(v, yy, f" {v:.3f}" + ("  best" if yy == best else ""), va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_title(title, loc="left", color=INK, fontsize=10)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(vals) * 1.45)


def main() -> None:
    F.mkdir(exist_ok=True)
    ret = pd.read_csv(R / "retrieval_metrics.csv").rename(columns={"protocol": "col"})
    rank = pd.read_csv(R / "ranking_metrics.csv").rename(columns={"eval_set": "col"})
    split = json.loads((R / "data_split.json").read_text())

    tables, summaries = [], []
    for metric in ["trecall@100", "recall@100", "coverage@100", "trecall@20"]:
        t, s = compare(ret, "logged", "full_info", metric, "popularity", "retrieval")
        tables.append((f"Retrieval, {metric}", t)), summaries.append(s)
    t, s = compare(ret, "logged_small_users", "full_info", "trecall@100", "popularity", "retrieval (same users)")
    tables.append(("Retrieval, trecall@100, logged restricted to small-matrix users", t)), summaries.append(s)
    for b in ["full_info_two_stage", "full_info_random_candidates"]:
        t, s = compare(rank, "logged", b, "ndcg@10", "popularity", "ranking")
        tables.append((f"Ranking, NDCG@10, logged vs {b}", t)), summaries.append(s)
    lg = rank[rank.col == "logged"].assign(col="logged_ipw").drop(columns=["ndcg@10"]).rename(columns={"ipw_ndcg@10": "ndcg@10"})
    t, s = compare(pd.concat([rank, lg]), "logged_ipw", "full_info_two_stage", "ndcg@10", "popularity", "ranking (IPW logged)")
    tables.append(("Ranking, NDCG@10, IPW-weighted logged vs full_info_two_stage", t)), summaries.append(s)

    summ = pd.DataFrame(summaries)
    summ.to_csv(R / "protocol_comparison.csv", index=False)
    with open(R / "protocol_comparison.md", "w") as f:
        f.write("# Logged vs full-information evaluation\n\nGenerated by scripts/make_report.py from the CSVs in results/.\n\n")
        f.write("## Data split\n\n```json\n" + json.dumps(split, indent=2) + "\n```\n\n")
        f.write("## Summary (Kendall tau between model orderings; winners per protocol)\n\n")
        f.write(summ.to_markdown(index=False) + "\n\n")
        for name, t in tables:
            f.write(f"## {name}\n\n" + t.round(4).to_markdown() + "\n\n")
        cols = [c for c in rank.columns if c not in ("n_users", "rows")]
        f.write("## Ranking metrics (all eval sets)\n\n" + rank[cols].round(4).to_markdown(index=False) + "\n")

    # Figure 1: retrieval, truncated recall@100 by protocol
    order = [m for m in ["two_tower", "two_tower_no_logq", "item_knn", "popularity", "random"] if m in set(ret.model)]
    p = ret.pivot(index="model", columns="col", values="trecall@100").loc[order]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.0), sharey=True)
    labels = [RET_LABEL[m] for m in order]
    panels(a1, labels, p["logged"].to_numpy(), BLUE,
           f"Logged test: {split['rows_per_period']['2']:,} held-out views", "Recall@100")
    panels(a2, labels, p["full_info"].to_numpy(), ORANGE,
           f"Full information: {split['small_pairs']:,} observed pairs", "Recall@100")
    fig.suptitle("Retrieval: the same five models, ranked by two test sets", x=0.02, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(F / "retrieval_protocols.png")
    plt.close(fig)

    # Figure 2: ranking NDCG@10
    order = [m for m in ["lgbm_lambdarank", "lgbm_regression", "two_tower", "popularity", "random"] if m in set(rank.model)]
    p = rank.pivot(index="model", columns="col", values="ndcg@10").loc[order]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bar_pair(ax, [RANK_LABEL[m] for m in order], p["logged"], p["full_info_two_stage"],
             "Logged: re-rank the user's logged test views", "Full information: re-rank 200 retrieved candidates",
             "Ranking: NDCG@10 on watch ratio", "NDCG@10 (gain = watch ratio, capped at 5)")
    fig.savefig(F / "ranking_protocols.png")
    plt.close(fig)

    # Figure 3: serving latency by stage
    lat_path = R / "serving_latency.json"
    if lat_path.exists():
        lat = json.loads(lat_path.read_text())
        st = lat["server_stage_ms"]
        stages = ["retrieval", "features", "ranking"]
        fig, ax = plt.subplots(figsize=(6.4, 1.6))
        left = 0.0
        colors = [BLUE, ORANGE, AQUA]
        for s_, c in zip(stages, colors):
            v = st[s_]["p50"]
            ax.barh([0], [v], left=left, color=c, height=0.6, label=f"{s_} {v:.1f} ms", edgecolor="white", linewidth=2)
            left += v
        cl = lat["client_latency_ms"]
        ax.set_yticks([])
        ax.set_xlabel("Median server time per request (ms)")
        ax.set_title(f"Serving: p50 {cl['p50']:.1f} ms, p95 {cl['p95']:.1f} ms end to end "
                     f"({lat['requests']} requests, 1 client)", loc="left", color=INK, fontsize=10)
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.legend(frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.6), fontsize=8)
        fig.savefig(F / "serving_latency.png")
        plt.close(fig)
    # Headline numbers (every figure quoted in README/RESULTS.md comes from this file)
    big = pd.read_parquet("data/processed/big.parquet", columns=["video_id", "period", "watch_ratio"])
    h, te = big[big.period == 0], big[big.period == 2]
    hc, tc = h.video_id.value_counts(), te.video_id.value_counts()
    r = ret.set_index(["col", "model"])
    k = rank.set_index(["col", "model"])
    lg_lift = k.loc[("logged", "lgbm_regression"), "ndcg@10"] / k.loc[("logged", "popularity"), "ndcg@10"] - 1
    fi_lift = (k.loc[("full_info_two_stage", "lgbm_regression"), "ndcg@10"]
               / k.loc[("full_info_two_stage", "popularity"), "ndcg@10"] - 1)
    lat = json.loads(lat_path.read_text()) if lat_path.exists() else {}
    head = {
        "item_churn": {
            "test_views_on_items_unseen_in_history": round(float(1 - te.video_id.isin(hc.index).mean()), 4),
            "test_views_on_history_top100_items": round(float(te.video_id.isin(hc.index[:100]).mean()), 4),
            "history_views_on_history_top100_items": round(float(h.video_id.isin(hc.index[:100]).mean()), 4),
            "spearman_item_views_history_vs_test": round(float(pd.concat([hc, tc], axis=1).fillna(0)
                                                                 .corr(method="spearman").iloc[0, 1]), 3),
        },
        "like_rate": {"logged_test": round(split["test_like_rate"], 4), "full_info": round(split["small_like_rate"], 4)},
        "retrieval_recall@100": {f"{c}/{m}": round(float(v), 4) for (c, m), v in r["trecall@100"].items()},
        "retrieval_kendall_tau_logged_vs_full": float(summ.loc[0, "kendall_tau"]),
        "retrieval_item_knn_over_two_tower_full_info": round(float(r.loc[("full_info", "item_knn"), "trecall@100"]
                                                                   / r.loc[("full_info", "two_tower"), "trecall@100"] - 1), 4),
        "ranking_ndcg@10": {f"{c}/{m}": round(float(v), 4) for (c, m), v in k["ndcg@10"].items()},
        "ranking_lgbm_lift_over_popularity_logged": round(float(lg_lift), 4),
        "ranking_lgbm_lift_over_popularity_full_info": round(float(fi_lift), 4),
        "ranking_lift_overstatement_factor": round(float(lg_lift / fi_lift), 1),
        "two_stage_full_info_like_rate@10": round(float(k.loc[("full_info_two_stage", "lgbm_regression"), "like_rate@10"]), 4),
        "two_stage_full_info_like_rate@10_popularity": round(float(k.loc[("full_info_two_stage", "popularity"), "like_rate@10"]), 4),
        "serving_p50_ms": lat.get("client_latency_ms", {}).get("p50"),
        "serving_p95_ms": lat.get("client_latency_ms", {}).get("p95"),
    }
    with open(R / "headline.json", "w") as f:
        json.dump(head, f, indent=2)
    print(summ.to_string(index=False))
    print(json.dumps(head, indent=2))


if __name__ == "__main__":
    main()
