"""
Clinical Tabular XAI Stability — Result Aggregation, Wilcoxon Tests & Heatmap
==============================================================================
Reads reports/results/{baseline,perf,stability,noise_floor}_results.csv and generates:
  - reports/results/summary_baselines.csv
  - reports/results/summary_stability.csv
  - reports/results/summary_wilcoxon.csv
  - reports/figures/shap_stability_heatmap.png

Usage:
    python src/summarize_results.py
"""

import os
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
import matplotlib.pyplot as plt


def paired_wilcoxon(df, group_col, val_a, val_b, index_cols):
    piv = df.pivot_table(index=index_cols, columns=group_col, values="spearman_rho")
    sub = piv[[val_a, val_b]].dropna()
    diff = sub[val_a] - sub[val_b]
    stat, pval = (0.0, 1.0) if len(diff) and (diff == 0).all() else (wilcoxon(diff, zero_method="wilcox") if len(diff) else (np.nan, np.nan))
    return {
        "comparison": f"{val_a} - {val_b}",
        "n_pairs": len(sub),
        "mean_diff": float(diff.mean()),
        "median_diff": float(diff.median()),
        "wilcoxon_stat": float(stat),
        "p_value_exploratory": float(pval),
    }


def plot_stability_heatmap(stab_df, noise_df, out_path):
    datasets = list(stab_df["dataset"].unique())
    imputations = ["Median", "KNN", "Iterative"]
    imbalances = ["None", "ClassW", "SMOTE"]

    fig, axes = plt.subplots(1, len(datasets), figsize=(4*len(datasets), 3.6), dpi=180, squeeze=False)
    im = None

    for ax, ds in zip(axes.ravel(), datasets):
        sub = stab_df[stab_df["dataset"] == ds]
        noise_val = noise_df[noise_df["dataset"] == ds]["spearman_rho"].mean()

        mat = np.full((3, 3), np.nan)
        for i, imp in enumerate(imputations):
            for j, imb in enumerate(imbalances):
                if imp == "Median" and imb == "None":
                    continue
                vals = sub[(sub["imputation"] == imp) & (sub["imbalance"] == imb)]["spearman_rho"]
                if len(vals):
                    mat[i, j] = vals.mean()

        im = ax.imshow(mat, vmin=0.4, vmax=1.0, cmap="viridis")
        ax.set_title(f"{ds} (noise={noise_val:.2f})", fontsize=10.5)
        ax.set_xticks(range(3))
        ax.set_xticklabels(imbalances, fontsize=9)
        ax.set_yticks(range(3))
        ax.set_yticklabels(imputations if ds == datasets[0] else ["", "", ""], fontsize=9)

        for i in range(3):
            for j in range(3):
                if i == 0 and j == 0:
                    ax.text(j, i, "ref", ha="center", va="center", color="black", fontsize=9.5)
                elif not np.isnan(mat[i, j]):
                    ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", color="white", fontsize=9.5)

    cbar = fig.colorbar(im, ax=axes.ravel().tolist(), fraction=0.018, pad=0.02)
    cbar.set_label("Spearman rho (ref: Median+None)", fontsize=9.5)
    plt.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved heatmap: {out_path}")


def main(res_dir="reports/results", fig_dir="reports/figures"):
    os.makedirs(fig_dir, exist_ok=True)

    base = pd.read_csv(os.path.join(res_dir, "baseline_results.csv"), keep_default_na=False, na_values=[""], dtype={"imbalance":str})
    perf = pd.read_csv(os.path.join(res_dir, "perf_results.csv"), keep_default_na=False, na_values=[""], dtype={"imbalance":str})
    stab = pd.read_csv(os.path.join(res_dir, "stability_results.csv"), keep_default_na=False, na_values=[""], dtype={"imbalance":str})
    noise = pd.read_csv(os.path.join(res_dir, "noise_floor_results.csv"), keep_default_na=False, na_values=[""], dtype={"imbalance":str})

    # 1. Baseline & Performance Summary
    ref_perf = perf[(perf["imputation"] == "Median") & (perf["imbalance"] == "None")].copy()
    lit_perf = perf[(perf["model"] == "RF") & (perf["imputation"] == "Iterative") & (perf["imbalance"] == "SMOTE")].copy()
    lit_perf["model"] = "B3_RF_Iterative_SMOTE"

    comb = pd.concat([
        base[["dataset", "fold", "model", "pr_auc", "roc_auc", "f1"]],
        ref_perf[["dataset", "fold", "model", "pr_auc", "roc_auc", "f1"]],
        lit_perf[["dataset", "fold", "model", "pr_auc", "roc_auc", "f1"]],
    ], ignore_index=True)

    sum_base = (
        comb.groupby(["model", "dataset"])[["pr_auc", "roc_auc", "f1"]]
        .agg(["mean", "std"])
        .reset_index()
    )
    sum_base.columns = ["_".join(c).strip("_") for c in sum_base.columns]
    sum_base.to_csv(os.path.join(res_dir, "summary_baselines.csv"), index=False)

    # 2. Stability Summary
    sum_stab = (
        stab.groupby(["dataset", "imputation", "imbalance"])[
            ["spearman_rho", "kendall_tau", "top5_jaccard"]
        ]
        .agg(["mean", "std"])
        .reset_index()
    )
    sum_stab.columns = ["_".join(c).strip("_") for c in sum_stab.columns]
    sum_stab.to_csv(os.path.join(res_dir, "summary_stability.csv"), index=False)

    # 3. Balanced Paired Wilcoxon Tests (Stage 7.3 & 8.3)
    wilcoxon_rows = []
    stab_imb = stab[stab["imputation"].isin(["KNN", "Iterative"])]
    for a, b in [("SMOTE", "None"), ("SMOTE", "ClassW"), ("ClassW", "None")]:
        wilcoxon_rows.append(
            paired_wilcoxon(stab_imb, "imbalance", a, b, ["dataset", "fold", "model", "imputation"])
        )

    stab_imp = stab[stab["imbalance"].isin(["ClassW", "SMOTE"])]
    for a, b in [("Iterative", "Median"), ("KNN", "Median"), ("Iterative", "KNN")]:
        wilcoxon_rows.append(
            paired_wilcoxon(stab_imp, "imputation", a, b, ["dataset", "fold", "model", "imbalance"])
        )

    pd.DataFrame(wilcoxon_rows).to_csv(os.path.join(res_dir, "summary_wilcoxon.csv"), index=False)

    # 4. Similar-performance descriptive check (|delta PR-AUC| <= 0.01)
    ref_means = ref_perf.groupby(["dataset", "model"])["pr_auc"].mean().rename("ref_pr_auc")
    cfg_means = (
        perf.groupby(["dataset", "model", "imputation", "imbalance"])["pr_auc"]
        .mean()
        .reset_index()
        .merge(ref_means, on=["dataset", "model"])
    )
    cfg_means = cfg_means[~((cfg_means["imputation"] == "Median") & (cfg_means["imbalance"] == "None"))]
    cfg_means["abs_delta_pr_auc"] = (cfg_means["pr_auc"] - cfg_means["ref_pr_auc"]).abs()
    stab_means = stab.groupby(["dataset", "model", "imputation", "imbalance"])["spearman_rho"].mean().reset_index()
    merged = cfg_means.merge(stab_means, on=["dataset", "model", "imputation", "imbalance"])
    close = merged[merged["abs_delta_pr_auc"] <= 0.01]
    merged.to_csv(os.path.join(res_dir, "similar_performance_configs.csv"), index=False)
    pct_below_90 = (close["spearman_rho"] < 0.90).mean() * 100 if len(close) else 0.0
    print(
        f"Similar performance (|dPR-AUC| <= 0.01): {len(close)}/{len(merged)} configs | "
        f"mean rho={close['spearman_rho'].mean():.3f} | "
        f"rho<0.90: {pct_below_90:.1f}% | min rho={close['spearman_rho'].min():.3f}"
    )

    # 5. Heatmap Figure
    plot_stability_heatmap(stab, noise, os.path.join(fig_dir, "shap_stability_heatmap.png"))


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--res-dir", default="reports/results")
    parser.add_argument("--fig-dir", default="reports/figures")
    args = parser.parse_args()
    main(args.res_dir, args.fig_dir)
