"""Generate CRISP-DM publication-quality figures in reports_modern/figures/."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REPORT_DIR = Path("reports_modern")
FIG_DIR = REPORT_DIR / "figures"
DATA_DIR = Path("data_modern")

plt.rcParams.update(
    {
        "figure.dpi": 150,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "font.size": 10,
    }
)


def plot_01_playtime_and_bots(prep):
    bins = ["0", "1-14", "15-29", "30-59", "60-119", "120-240", ">240"]
    counts = [prep["players"]["playtime_bins_before"].get(b, 0) / 1e6 for b in bins]
    colors = ["#ef4444" if b in ("0", "1-14", "15-29", "30-59") else "#2563eb" for b in bins]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    axes[0].bar(bins, counts, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].axvline(3.5, color="#111827", linestyle="--", linewidth=1.4, label="60-min threshold (Kept ->)")
    axes[0].set_title("Playtime Distribution (Before vs. 60-Min Threshold)")
    axes[0].set_xlabel("Playtime Forever (minutes)")
    axes[0].set_ylabel("Raw User-Item Records (Millions)")
    axes[0].legend()

    sc = pd.DataFrame(prep["players"]["user_scatter_sample"])
    norm = sc[~sc["is_bot"]]
    bots = sc[sc["is_bot"]]
    axes[1].scatter(norm["n_nonzero"], norm["iqr_pt"], s=10, alpha=0.35, color="#3b82f6", label="Normal Users (sample)")
    axes[1].scatter(
        bots["n_nonzero"],
        bots["iqr_pt"],
        s=32,
        alpha=0.85,
        color="#dc2626",
        marker="^",
        label=f"Detected Card-Farming Bots (n={prep['players']['bots_detected_removed']})",
    )
    axes[1].set_xscale("log")
    axes[1].set_title("Card-Farming Bot Detection (Library Size vs. Playtime IQR)")
    axes[1].set_xlabel("Non-Zero Playtime Games (log scale)")
    axes[1].set_ylabel("Playtime IQR (minutes, capped at 2000)")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_before_after_playtime_and_bots.png")
    plt.close(fig)


def plot_02_catalog_and_libraries(prep):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    g = prep["games"]
    stages = ["Raw\nMetadata", "Removed:\nDLC Specs", "Removed:\nDemo/OST/SDK", "Removed:\nSoftware", "Cleaned\nBase Games"]
    vals = [
        g["raw_rows"],
        g["removed_dlc_spec"],
        g["removed_non_game_title"],
        g["removed_software_genre"],
        g["cleaned_games"],
    ]
    cols = ["#64748b", "#ef4444", "#f97316", "#eab308", "#10b981"]
    bars = axes[0].bar(stages, vals, color=cols, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 400, f"{v:,}", ha="center", va="bottom", fontsize=9)
    axes[0].set_title("Game Catalog Cleaning Breakdown")
    axes[0].set_ylabel("Number of Entries")

    raw_lib = np.array(prep["players"]["raw_lib_hist_sample"])
    cln_lib = np.array(prep["players"]["clean_lib_hist_sample"])
    axes[1].hist(raw_lib, bins=40, alpha=0.5, color="#94a3b8", density=True, label=f"Before (max={prep['players']['raw_lib_size_quantiles']['max']:,})")
    axes[1].hist(cln_lib, bins=30, alpha=0.65, color="#2563eb", density=True, label=f"After >=60m & cap=150 (p50={prep['players']['clean_lib_size_quantiles']['p50']:.0f})")
    axes[1].set_xlim(0, 220)
    axes[1].set_title("User Library Size Distribution (Before vs. After)")
    axes[1].set_xlabel("Games per User")
    axes[1].set_ylabel("Density")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "02_before_after_catalog_and_libraries.png")
    plt.close(fig)


def plot_03_mining_benchmark(bench):
    df = pd.DataFrame(bench)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    x = np.arange(len(df))
    w = 0.2
    axes[0].bar(x - 1.5 * w, df["apriori_sec"], width=w, label="Apriori", color="#ef4444")
    axes[0].bar(x - 0.5 * w, df["fpgrowth_sec"], width=w, label="FP-Growth", color="#2563eb")
    axes[0].bar(x + 0.5 * w, df["eclat_sec"], width=w, label="Eclat (Vertical)", color="#10b981")
    axes[0].bar(x + 1.5 * w, df["closed_maximal_sec"], width=w, label="Closed/Maximal Filter", color="#8b5cf6")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels([f"supp={s:.3f}" for s in df["min_support"]])
    axes[0].set_yscale("log")
    axes[0].set_title("Mining Runtime Comparison (Log Scale)")
    axes[0].set_ylabel("Runtime (seconds, log)")
    axes[0].legend()

    axes[1].bar(x - 0.25, df["n_frequent_itemsets"], width=0.25, label="All Frequent", color="#64748b")
    axes[1].bar(x, df["n_closed_itemsets"], width=0.25, label="Closed Itemsets", color="#0ea5e9")
    axes[1].bar(x + 0.25, df["n_maximal_itemsets"], width=0.25, label="Maximal Itemsets", color="#8b5cf6")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels([f"supp={s:.3f}" for s in df["min_support"]])
    axes[1].set_title("Itemset Compression (Frequent vs. Closed vs. Maximal)")
    axes[1].set_ylabel("Itemsets Count")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "03_mining_runtime_and_compression.png")
    plt.close(fig)


def plot_04_statistical_pruning(pruning):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))

    naive = pruning["naive_conf_top100k"]
    v4 = pruning.get("pruned_v4", pruning.get("pruned_v3"))
    labels = ["Unique Consequents\n(% of Catalog)", "Top-10 Consequent\nMonopoly Share (%)", "Mean Kulczynski\n(x100)"]
    naive_vals = [naive["catalog_consequent_pct"], 100.0 * naive["top10_consequent_share"], 100.0 * naive["mean_kulczynski"]]
    v4_vals = [v4["catalog_consequent_pct"], 100.0 * v4["top10_consequent_share"], 100.0 * v4["mean_kulczynski"]]

    x = np.arange(len(labels))
    axes[0].bar(x - 0.18, naive_vals, width=0.36, color="#ef4444", label="Naive Confidence Rules (v1/v2)")
    axes[0].bar(x + 0.18, v4_vals, width=0.36, color="#10b981", label="Dual-Bucket Pruned Rules (v4)")
    for i, (nv, vv) in enumerate(zip(naive_vals, v4_vals)):
        axes[0].text(i - 0.18, nv + 1.5, f"{nv:.1f}%", ha="center", fontsize=8.5)
        axes[0].text(i + 0.18, vv + 1.5, f"{vv:.1f}%", ha="center", fontsize=8.5)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels)
    axes[0].set_title("Fixing Rule Monopoly via Statistical Pruning")
    axes[0].set_ylabel("Percentage (%)")
    axes[0].legend()

    sp_data = pruning["scatter_sample"]
    ir = np.array(sp_data["ir"])
    kulc = np.array(sp_data["kulczynski"])
    kept = np.array(sp_data["kept"])
    axes[1].scatter(ir[~kept], kulc[~kept], s=8, alpha=0.3, color="#94a3b8", label="Pruned (Spurious / Unbalanced)")
    axes[1].scatter(ir[kept], kulc[kept], s=10, alpha=0.45, color="#2563eb", label="Kept (p<0.01, Lift>=1.2, Kulc>=0.05)")
    axes[1].set_title("Rule Quality Space: Imbalance Ratio vs. Kulczynski")
    axes[1].set_xlabel("Imbalance Ratio (IR) [0=symmetric, 1=skewed]")
    axes[1].set_ylabel("Kulczynski Measure")
    axes[1].legend()

    fig.tight_layout()
    fig.savefig(FIG_DIR / "04_statistical_pruning_impact.png")
    plt.close(fig)


def plot_05_paradigm_benchmark(bench_res):
    test_b = bench_res["test_benchmark"]
    names = list(test_b.keys())
    short_names = [
        n.replace(" (v1/v2)", "").replace(" (FPMax)", "").replace(" (BM25, k=128)", "").replace(" (Linear Ceiling)", "")
        for n in names
    ]

    ndcg = [test_b[n]["NDCG@10"] for n in names]
    ndcg_err = [
        [test_b[n]["NDCG@10"] - test_b[n]["ci95"]["NDCG@10"][0] for n in names],
        [test_b[n]["ci95"]["NDCG@10"][1] - test_b[n]["NDCG@10"] for n in names],
    ]
    ips = [test_b[n]["IPS_NDCG@10"] for n in names]
    tail = [test_b[n]["Tail_NDCG@10"] for n in names]
    cov = [100.0 * test_b[n]["Coverage@10"] for n in names]
    nov = [test_b[n]["Novelty@10"] for n in names]

    colors = [
        "#ef4444" if "Naive" in n else ("#10b981" if "Pruned Rules" in n else ("#8b5cf6" if "EASE" in n else "#3b82f6"))
        for n in names
    ]

    fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.0))
    y = np.arange(len(names))

    axes[0, 0].barh(y, ndcg, xerr=ndcg_err, color=colors, capsize=3)
    axes[0, 0].set_yticks(y); axes[0, 0].set_yticklabels(short_names, fontsize=8.5)
    axes[0, 0].invert_yaxis()
    axes[0, 0].set_title("Standard NDCG@10 (with 95% Bootstrap CI)")

    axes[0, 1].barh(y - 0.18, ips, height=0.35, color=colors, alpha=0.9, label="IPS-NDCG@10")
    axes[0, 1].barh(y + 0.18, tail, height=0.35, color="#f59e0b", alpha=0.85, label="Tail-NDCG@10 (Non-Top50)")
    axes[0, 1].set_yticks(y); axes[0, 1].set_yticklabels(short_names, fontsize=8.5)
    axes[0, 1].invert_yaxis()
    axes[0, 1].set_title("Popularity-Debiased Accuracy (IPS & Tail NDCG@10)")
    axes[0, 1].legend(fontsize=8)

    axes[1, 0].barh(y, cov, color=colors)
    axes[1, 0].set_yticks(y); axes[1, 0].set_yticklabels(short_names, fontsize=8.5)
    axes[1, 0].invert_yaxis()
    axes[1, 0].set_title("Catalog Coverage@10 (%)")

    axes[1, 1].barh(y, nov, color=colors)
    axes[1, 1].set_yticks(y); axes[1, 1].set_yticklabels(short_names, fontsize=8.5)
    axes[1, 1].invert_yaxis()
    axes[1, 1].set_title("Novelty@10 (-log2 P(item))")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "05_paradigm_benchmark_comparison.png")
    plt.close(fig)


def plot_06_pareto_and_bias(bench_res):
    pareto = pd.DataFrame(bench_res["validation_pareto"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))

    sc = axes[0].scatter(pareto["Novelty@10"], pareto["Tail_NDCG@10"], c=pareto["discovery_weight"], cmap="viridis", s=85, edgecolors="black")
    axes[0].plot(pareto["Novelty@10"], pareto["Tail_NDCG@10"], color="#64748b", alpha=0.6, linestyle="--")
    for _, r in pareto.iterrows():
        axes[0].annotate(f"d={r['discovery_weight']:.2f}", (r["Novelty@10"], r["Tail_NDCG@10"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
    fig.colorbar(sc, ax=axes[0], label="discovery_weight (delta)")
    axes[0].set_title("Safe <-> Discovery Frontier: Novelty vs. Tail-NDCG@10")
    axes[0].set_xlabel("Novelty@10 (Higher = More Niche/Long-Tail)")
    axes[0].set_ylabel("Tail-NDCG@10 (Non-Top50 Targets)")

    test_b = bench_res["test_benchmark"]
    audit_names = [
        "Global Popularity",
        "Naive Unpruned Rules (v1/v2)",
        "Item-KNN (Cosine)",
        "EASE^R (Linear Ceiling)",
        "Pruned Rules v4 (Safe d=0.0)",
        "Pruned Rules v4 (Balanced d=0.35)",
        "Pruned Rules v4 (Discovery d=0.75)",
    ]
    ginis = [test_b[n]["Gini@10"] for n in audit_names]
    top1 = [test_b[n]["Top1pctShare@10"] for n in audit_names]
    short = [n.replace(" (v1/v2)", "").replace(" (Linear Ceiling)", "") for n in audit_names]
    x = np.arange(len(audit_names))
    axes[1].bar(x - 0.18, ginis, width=0.36, color="#6366f1", label="Gini Coefficient (Lower = Fairer)")
    axes[1].bar(x + 0.18, top1, width=0.36, color="#f59e0b", label="Top-1% Popular Share (0-1)")
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(short, rotation=28, ha="right", fontsize=8)
    axes[1].set_ylim(0, 1.24)
    axes[1].set_title("Popularity Bias Audit (Test Split)")
    axes[1].legend(loc="upper right", fontsize=8.5, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(FIG_DIR / "06_safe_vs_discovery_pareto.png")
    plt.close(fig)


def plot_07_ablation(bench_res):
    ab = pd.DataFrame(bench_res["validation_ablation"])
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6))
    y = np.arange(len(ab))

    axes[0].barh(y, ab["Tail_NDCG@10"], color=["#10b981" if i == 0 else "#64748b" for i in range(len(ab))])
    axes[0].set_yticks(y); axes[0].set_yticklabels(ab["variant"], fontsize=8.5)
    axes[0].invert_yaxis()
    axes[0].set_title("Ablation Impact on Tail-NDCG@10 (Validation)")

    axes[1].barh(y, 100.0 * ab["Coverage@10"], color=["#2563eb" if i == 0 else "#94a3b8" for i in range(len(ab))])
    axes[1].set_yticks(y); axes[1].set_yticklabels([""] * len(ab))
    axes[1].invert_yaxis()
    axes[1].set_title("Ablation Impact on Coverage@10 (%)")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "07_ablation_study.png")
    plt.close(fig)


def plot_modern_prep(prep):
    bins = ["<1h", "1-5h", "5-20h", ">=20h"]
    hb = prep["interactions"]["hours_bins_raw_valid_games"]
    counts = [hb.get(b, 0) / 1e6 for b in bins]
    colors = ["#ef4444" if b == "<1h" else "#2563eb" for b in bins]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    axes[0].bar(bins, counts, color=colors, edgecolor="black", linewidth=0.5)
    axes[0].axvline(0.5, color="#111827", linestyle="--", linewidth=1.4, label=">=1h threshold (Kept ->)")
    axes[0].set_title("Kozyriev Playtime at Review (Before vs. >=1h Filter)")
    axes[0].set_xlabel("Hours Played")
    axes[0].set_ylabel("Raw Reviews (Millions)")
    axes[0].legend()

    g = prep["games"]
    stages = ["Merged\nUnique IDs", "Removed:\nPlaytest/DLC/OST", "Removed:\nSoftware", "Cleaned\nCatalog"]
    vals = [g["raw_merged_unique_ids"], g["removed_non_game_title"], g["removed_software_genre"], g["cleaned_games"]]
    cols = ["#64748b", "#f97316", "#eab308", "#10b981"]
    bars = axes[1].bar(stages, vals, color=cols, edgecolor="black", linewidth=0.5)
    for b, v in zip(bars, vals):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 1200, f"{v:,}", ha="center", va="bottom", fontsize=8.5)
    axes[1].set_ylim(0, max(vals) * 1.12)
    axes[1].set_title("FronkonGames + Kozyriev Catalog Cleaning")
    axes[1].set_ylabel("Games")

    fig.tight_layout()
    fig.savefig(FIG_DIR / "01_modern_prep_overview.png")
    plt.close(fig)


def main():
    global DATA_DIR, REPORT_DIR, FIG_DIR
    parser = argparse.ArgumentParser(description="Generate CRISP-DM figures.")
    parser.add_argument("--data-dir", type=Path, default=Path("data_modern"))
    parser.add_argument("--report-dir", type=Path, default=Path("reports_modern"))
    args, _ = parser.parse_known_args()
    DATA_DIR = args.data_dir
    REPORT_DIR = args.report_dir
    FIG_DIR = REPORT_DIR / "figures"

    FIG_DIR.mkdir(parents=True, exist_ok=True)
    prep = json.load(open(DATA_DIR / "prep_stats.json", encoding="utf-8"))
    bench = json.load(open(REPORT_DIR / "mining_benchmark.json", encoding="utf-8"))
    pruning = json.load(open(REPORT_DIR / "pruning_stats.json", encoding="utf-8"))
    bench_res = json.load(open(REPORT_DIR / "benchmark_results.json", encoding="utf-8"))

    if "players" in prep:
        plot_01_playtime_and_bots(prep)
        plot_02_catalog_and_libraries(prep)
    elif "interactions" in prep:
        plot_modern_prep(prep)
    plot_03_mining_benchmark(bench)
    plot_04_statistical_pruning(pruning)
    plot_05_paradigm_benchmark(bench_res)
    plot_06_pareto_and_bias(bench_res)
    plot_07_ablation(bench_res)
    print(f"Generated CRISP-DM figures in {FIG_DIR}")


if __name__ == "__main__":
    main()
