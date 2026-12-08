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
import matplotlib.ticker  # noqa: E402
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


def err(vals, cis):
    import numpy as np

    vals, cis = np.asarray(vals), np.asarray(cis)
    return np.vstack([vals - cis[:, 0], cis[:, 1] - vals])


def bar_pair(ax, labels, a_vals, b_vals, a_name, b_name, title, xlabel, a_ci=None, b_ci=None):
    import numpy as np

    y = np.arange(len(labels))
    h = 0.36
    ek = dict(ecolor=INK2, elinewidth=1, capsize=2)
    ax.barh(y - h / 2 - 0.01, a_vals, height=h, color=BLUE, label=a_name,
            xerr=None if a_ci is None else err(a_vals, a_ci), error_kw=ek)
    ax.barh(y + h / 2 + 0.01, b_vals, height=h, color=ORANGE, label=b_name,
            xerr=None if b_ci is None else err(b_vals, b_ci), error_kw=ek)
    a_top = a_vals if a_ci is None else [c[1] for c in a_ci]
    b_top = b_vals if b_ci is None else [c[1] for c in b_ci]
    for yy, v, t in zip(y, a_vals, a_top):
        ax.text(t, yy - h / 2, f" {v:.3f}", va="center", fontsize=8, color=INK)
    for yy, v, t in zip(y, b_vals, b_top):
        ax.text(t, yy + h / 2, f" {v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()
    ax.set_xlabel(xlabel)
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.set_xlim(0, max(max(a_vals), max(b_vals)) * 1.22)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.45, -0.2), ncol=1, fontsize=8)


def panels(ax, labels, vals, color, title, xlabel, cis=None):
    import numpy as np

    y = np.arange(len(labels))
    ax.barh(y, vals, height=0.6, color=color, xerr=None if cis is None else err(vals, cis),
            error_kw=dict(ecolor=INK2, elinewidth=1, capsize=2))
    best = int(np.argmax(vals))
    tops = vals if cis is None else [c[1] for c in cis]
    for yy, v, t in zip(y, vals, tops):
        ax.text(t, yy, f" {v:.3f}" + ("  best" if yy == best else ""), va="center", fontsize=8, color=INK)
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

    boot = json.loads((R / "bootstrap_ci.json").read_text())
    sel = json.loads((R / "selection.json").read_text())
    seeds = pd.read_csv(R / "two_tower_seeds.csv")
    lat = json.loads((R / "serving_latency.json").read_text())
    latu = json.loads((R / "serving_latency_union.json").read_text())
    br = boot["retrieval_recall@100"]

    # Figure 1: retrieval Recall@100 by protocol, 95% bootstrap CIs
    order = [m for m in ["two_tower", "two_tower_no_logq", "item_knn", "popularity", "random"] if m in set(ret.model)]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.0, 3.0), sharey=True)
    labels = [RET_LABEL[m] for m in order]
    for ax, proto, color, title in [
            (a1, "logged", BLUE, f"Logged test: {split['rows_per_period']['2']:,} held-out views"),
            (a2, "full_info", ORANGE, f"Full information: {split['small_pairs']:,} observed pairs")]:
        panels(ax, labels, [br[proto][m]["mean"] for m in order], color, title, "Recall@100 (95% CI)",
               [br[proto][m]["ci95"] for m in order])
    fig.suptitle("Retrieval: the same five models, ranked by two test sets", x=0.02, ha="left", color=INK, fontsize=11)
    fig.tight_layout()
    fig.savefig(F / "retrieval_protocols.png")
    plt.close(fig)

    # Figure 2: ranking NDCG@10 with CIs
    order = [m for m in ["lgbm_lambdarank", "lgbm_regression", "two_tower", "popularity", "random"] if m in set(rank.model)]
    bl, bf = boot["ndcg@10_logged"], boot["ndcg@10_full_info_two_stage"]
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    bar_pair(ax, [RANK_LABEL[m] for m in order], [bl[m]["mean"] for m in order], [bf[m]["mean"] for m in order],
             "Logged: re-rank the user's logged test views", "Full information: re-rank 200 retrieved candidates",
             "Ranking: NDCG@10 on watch ratio", "NDCG@10 (gain = watch ratio, capped at 5; 95% CI)",
             [bl[m]["ci95"] for m in order], [bf[m]["ci95"] for m in order])
    fig.savefig(F / "ranking_protocols.png")
    plt.close(fig)

    # Figure 3: end-to-end like rate on held-out fully observed users, per selection rule
    t = sel["test_like_rate@10"]
    fp = sel["full_info_pick_on_validation"]
    rows3 = [("Base rate (all videos)", t["base_rate"]),
             ("Two-tower 200 + popularity ranking", t["two_tower_candidates_popularity_ranked"]),
             ("Logged-eval pick: two-tower 200 + LightGBM", t["logged_pick"]),
             (f"Full-info pick: kNN∪two-tower {fp['n_candidates']} + LightGBM", t["full_info_pick"])]
    fig, ax = plt.subplots(figsize=(6.4, 2.6))
    import numpy as np
    y = np.arange(len(rows3))
    vals = [r[1]["mean"] for r in rows3]
    cis = [r[1]["ci95"] for r in rows3]
    ax.barh(y, vals, height=0.6, color=[INK2, INK2, BLUE, ORANGE], xerr=err(vals, cis),
            error_kw=dict(ecolor=INK, elinewidth=1, capsize=2))
    for yy, v, c in zip(y, vals, cis):
        ax.text(c[1], yy, f" {v:.1%}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y, [r[0] for r in rows3])
    ax.invert_yaxis()
    ax.set_xlim(0, 0.8)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    g = sel["gain_full_info_pick_minus_logged_pick"]
    ax.set_title(f"Top-10 like rate on {sel['n_test_users']} held-out users: +{g['points'] * 100:.1f} pts "
                 f"(95% CI {g['ci95'][0] * 100:.1f}–{g['ci95'][1] * 100:.1f})", loc="left", color=INK, fontsize=10)
    ax.set_xlabel("Share of top-10 videos the user liked (watch ratio > 2), 95% CI")
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.savefig(F / "pipeline_selection.png")
    plt.close(fig)
    (F / "serving_latency.png").unlink(missing_ok=True)

    # Headline numbers (every figure quoted in README/RESULTS.md comes from this file)
    big = pd.read_parquet("data/processed/big.parquet", columns=["video_id", "period", "watch_ratio"])
    h, te = big[big.period == 0], big[big.period == 2]
    hc, tc = h.video_id.value_counts(), te.video_id.value_counts()
    tt_seeds = seeds[seeds.model == "two_tower"]
    knn_s = seeds[seeds.model == "item_knn"].set_index("protocol")["recall@100"]
    head = {
        "item_churn": {
            "test_views_on_items_unseen_in_history": round(float(1 - te.video_id.isin(hc.index).mean()), 4),
            "test_views_on_history_top100_items": round(float(te.video_id.isin(hc.index[:100]).mean()), 4),
            "history_views_on_history_top100_items": round(float(h.video_id.isin(hc.index[:100]).mean()), 4),
            "spearman_item_views_history_vs_test": round(float(pd.concat([hc, tc], axis=1).fillna(0)
                                                                 .corr(method="spearman").iloc[0, 1]), 3),
        },
        "like_rate": {"logged_test": round(split["test_like_rate"], 4), "full_info": round(split["small_like_rate"], 4)},
        "retrieval_recall@100_ci95": {p: {m: v for m, v in br[p].items()} for p in br},
        "retrieval_kendall_tau_logged_vs_full": float(summ.loc[0, "kendall_tau"]),
        "retrieval_item_knn_over_two_tower_full_info": boot["full_info_item_knn_over_two_tower"],
        "retrieval_rank_flip_share_of_bootstrap_resamples": boot["share_of_resamples_with_rank_flip"],
        "two_tower_seeds": {
            "seeds": tt_seeds.seed.unique().tolist(),
            "logged_recall@100_range": [float(tt_seeds[tt_seeds.protocol == "logged"]["recall@100"].min()),
                                        float(tt_seeds[tt_seeds.protocol == "logged"]["recall@100"].max())],
            "full_info_recall@100_range": [float(tt_seeds[tt_seeds.protocol == "full_info"]["recall@100"].min()),
                                           float(tt_seeds[tt_seeds.protocol == "full_info"]["recall@100"].max())],
            "item_knn_logged": float(knn_s["logged"]), "item_knn_full_info": float(knn_s["full_info"]),
            "flip_holds_for_all_seeds": bool(
                (tt_seeds[tt_seeds.protocol == "logged"]["recall@100"] > knn_s["logged"]).all()
                and (tt_seeds[tt_seeds.protocol == "full_info"]["recall@100"] < knn_s["full_info"]).all()),
        },
        "ranking_ndcg@10_logged": boot["ndcg@10_logged"],
        "ranking_ndcg@10_full_info_two_stage": boot["ndcg@10_full_info_two_stage"],
        "ranking_lgbm_lift_over_popularity_logged": boot["lgbm_lift_over_popularity_logged"],
        "ranking_lgbm_lift_over_popularity_full_info": boot["lgbm_lift_over_popularity_full_info_two_stage"],
        "ranking_lift_overstatement_factor": boot["lift_ratio_logged_over_full_info"],
        "two_stage_full_info_like_rate@10": boot["two_stage_like_rate@10"],
        "selection_test_half": {"logged_pick": sel["logged_eval_pick"], "full_info_pick": fp,
                                "like_rate@10": t, "gain_points": sel["gain_full_info_pick_minus_logged_pick"],
                                "relative_gain": sel["relative_gain"], "n_test_users": sel["n_test_users"]},
        "serving_p50_ms": lat["client_latency_ms"]["p50"],
        "serving_p95_ms": lat["client_latency_ms"]["p95"],
        "serving_union_p50_ms": latu["client_latency_ms"]["p50"],
        "serving_union_p95_ms": latu["client_latency_ms"]["p95"],
    }
    with open(R / "headline.json", "w") as f:
        json.dump(head, f, indent=2)
    print(summ.to_string(index=False))
    print(json.dumps(head, indent=2))


if __name__ == "__main__":
    main()
