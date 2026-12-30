#!/usr/bin/env python3
"""
Critique #5: EBR Hotspot Threshold Sensitivity Analysis (10%, 15%, 20%, 25%, 30%)
+ Phylogenetic Non-Human Loss Threshold Sensitivity + Pairwise Rank Correlations
+ 10,000 Intra-Chromosomal Circular-Shift Permutations + Multivariable HC1 Logit.

Outputs:
  - data/step8d_ebr_threshold_sensitivity.csv
  - data/step8d_ebr_chr_rank_corr_matrix.csv
  - data/step8d_ebr_phylo_threshold_sensitivity.csv
"""
import math
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm

IN_CSV = "data/step8c_all_3040_windows_phylo_ebr.csv"
OUT_MAIN = "data/step8d_ebr_threshold_sensitivity.csv"
OUT_CORR = "data/step8d_ebr_chr_rank_corr_matrix.csv"
OUT_PHYLO = "data/step8d_ebr_phylo_threshold_sensitivity.csv"

N_PERM = 10000
RNG_SEED = 20261229


def circular_shift_mean_diff_p(df_call, mask_bool, value_col, n_perm=N_PERM, seed=RNG_SEED):
    """
    Two-sided & upper-tail intra-chromosomal circular-shift permutation test
    for difference in mean(value_col) between hotspot (mask_bool==True) and non-hotspot windows.
    """
    rng = np.random.default_rng(seed)
    vals = df_call[value_col].to_numpy(dtype=float)
    mask = np.asarray(mask_bool, dtype=bool)
    n_hot = int(mask.sum())
    n_tot = len(mask)
    if n_hot == 0 or n_hot == n_tot:
        return np.nan, np.nan, np.nan
    obs_diff = vals[mask].mean() - vals[~mask].mean()

    chr_slices = []
    for _, grp in df_call.groupby("Human_Chr", sort=False):
        idx = grp.index.to_numpy()
        chr_slices.append((vals[idx], mask[idx]))

    total_sum = vals.sum()
    perm_diffs = np.empty(n_perm, dtype=float)
    for b in range(n_perm):
        hot_sum = 0.0
        for c_vals, c_mask in chr_slices:
            L = len(c_mask)
            if L > 1 and c_mask.any() and not c_mask.all():
                shift = int(rng.integers(0, L))
                shifted = np.roll(c_mask, shift)
                hot_sum += c_vals[shifted].sum()
            elif c_mask.any():
                hot_sum += c_vals[c_mask].sum()
        mean_hot = hot_sum / n_hot
        mean_non = (total_sum - hot_sum) / (n_tot - n_hot)
        perm_diffs[b] = mean_hot - mean_non

    p_two = float((np.sum(np.abs(perm_diffs) >= abs(obs_diff)) + 1) / (n_perm + 1))
    p_gt = float((np.sum(perm_diffs >= obs_diff) + 1) / (n_perm + 1))
    return float(obs_diff), p_two, p_gt


def fit_standardized_logit(df_call, mask_bool):
    """
    Multivariable logistic regression predicting hotspot membership from standardized
    SegDup_Pct, Repeat_Total_Pct, Protein_Coding_Genes, GC_Pct, Mean_Placed_Orthologs.
    Returns dict of standardized OR and Wald p-value (HC1 robust SE).
    """
    y = np.asarray(mask_bool, dtype=int)
    cols = ["SegDup_Pct", "Repeat_Total_Pct", "Protein_Coding_Genes", "GC_Pct", "Mean_Placed_Orthologs"]
    X = df_call[cols].copy()
    for c in cols:
        sd = X[c].std(ddof=0)
        X[c] = (X[c] - X[c].mean()) / (sd if sd > 0 else 1.0)
    X = sm.add_constant(X)
    model = sm.Logit(y, X).fit(disp=False, maxiter=200, cov_type="HC1")
    out = {}
    for c in ["SegDup_Pct", "Repeat_Total_Pct", "Protein_Coding_Genes"]:
        beta = float(model.params[c])
        pval = float(model.pvalues[c])
        out[c] = (math.exp(beta), pval, beta)
    out["pseudo_r2"] = float(model.prsquared)
    return out


def chr_density_series(df_sub, mask_bool):
    tmp = df_sub[["Human_Chr"]].copy()
    tmp["hot"] = np.asarray(mask_bool, dtype=float)
    return tmp.groupby("Human_Chr", sort=True)["hot"].mean()


def analyze_threshold(df_all, mask_all, df_call, mask_call, label, cutoff_desc,
                      primary_mask_all, primary_chr_dens_call, seed_offset=0):
    m_all = np.asarray(mask_all, dtype=bool)
    m_call = np.asarray(mask_call, dtype=bool)
    n_hot_all = int(m_all.sum())
    n_hot_call = int(m_call.sum())
    n_tot_call = len(m_call)
    pct_all = 100.0 * n_hot_all / len(m_all)
    pct_call = 100.0 * n_hot_call / n_tot_call

    # Overlap metrics against primary 20% (>=28/138, N=221) on all 3,040 windows
    inter = int((m_all & primary_mask_all).sum())
    union = int((m_all | primary_mask_all).sum())
    n_prim = int(primary_mask_all.sum())
    jaccard = inter / union if union > 0 else np.nan
    recall = inter / n_prim if n_prim > 0 else np.nan
    precision = inter / n_hot_all if n_hot_all > 0 else np.nan
    overlap_coeff = inter / min(n_hot_all, n_prim) if min(n_hot_all, n_prim) > 0 else np.nan

    # Chromosome-level hotspot density correlation vs primary 20% (n=23 chromosomes)
    chr_dens = chr_density_series(df_call, m_call)
    rho_chr, p_rho_chr = stats.spearmanr(chr_dens.values, primary_chr_dens_call.values)
    r_chr, p_r_chr = stats.pearsonr(chr_dens.values, primary_chr_dens_call.values)

    # ChrX hotspots
    chrx_hot = int((m_all & (df_all["Human_Chr"].to_numpy() == "X")).sum())

    # SegDup enrichment on callable windows (n=2,938)
    sd_hot = df_call.loc[m_call, "SegDup_Pct"]
    sd_non = df_call.loc[~m_call, "SegDup_Pct"]
    sd_mean_fold = float(sd_hot.mean() / sd_non.mean()) if sd_non.mean() > 0 else np.nan
    _, mwu_sd_p = stats.mannwhitneyu(sd_hot, sd_non, alternative="two-sided")

    a = int((df_call.loc[m_call, "Has_SegDup"] == 1).sum())
    b = int((df_call.loc[m_call, "Has_SegDup"] == 0).sum())
    c = int((df_call.loc[~m_call, "Has_SegDup"] == 1).sum())
    d = int((df_call.loc[~m_call, "Has_SegDup"] == 0).sum())
    sd_or, sd_fisher_p = stats.fisher_exact([[a, b], [c, d]])
    has_sd_hot_pct = 100.0 * a / n_hot_call if n_hot_call > 0 else np.nan
    has_sd_non_pct = 100.0 * c / (n_tot_call - n_hot_call) if (n_tot_call - n_hot_call) > 0 else np.nan

    # 10,000 circular-shift permutations
    _, sd_cs_p2, _ = circular_shift_mean_diff_p(df_call, m_call, "SegDup_Pct", seed=RNG_SEED + seed_offset)
    _, rep_cs_p2, _ = circular_shift_mean_diff_p(df_call, m_call, "Repeat_Total_Pct", seed=RNG_SEED + 100 + seed_offset)
    _, gen_cs_p2, _ = circular_shift_mean_diff_p(df_call, m_call, "Protein_Coding_Genes", seed=RNG_SEED + 200 + seed_offset)

    rep_hot_mean = float(df_call.loc[m_call, "Repeat_Total_Pct"].mean())
    rep_non_mean = float(df_call.loc[~m_call, "Repeat_Total_Pct"].mean())
    gen_hot_mean = float(df_call.loc[m_call, "Protein_Coding_Genes"].mean())
    gen_non_mean = float(df_call.loc[~m_call, "Protein_Coding_Genes"].mean())

    logit_res = fit_standardized_logit(df_call, m_call)

    # Phylogenetic robustness within detected hotspots (all 3,040)
    sub_all = df_all.loc[m_all]
    pct_fitch_nh_ge3 = 100.0 * (sub_all["Fitch_NonHuman_Loss_Branches"] >= 3).mean()
    pct_sankoff_nh_ge3 = 100.0 * (sub_all["Sankoff_NonHuman_Loss_Branches"] >= 3).mean()
    pct_pure_human_k5 = 100.0 * (sub_all["k5_Fitch_NonHuman_Loss"] == 0).mean()
    med_fitch_nh = float(sub_all["Fitch_NonHuman_Loss_Branches"].median())
    med_sankoff_nh = float(sub_all["Sankoff_NonHuman_Loss_Branches"].median())

    has_16p11_29 = int(((sub_all["Human_Chr"] == "16") & (sub_all["Bin_Mb"] == 29)).any())
    has_17p11_19 = int(((sub_all["Human_Chr"] == "17") & (sub_all["Bin_Mb"] == 19)).any())

    return {
        "Threshold_Label": label,
        "Cutoff_Definition": cutoff_desc,
        "N_Hotspots_All3040": n_hot_all,
        "Pct_All3040": round(pct_all, 2),
        "N_Hotspots_Callable2938": n_hot_call,
        "Pct_Callable2938": round(pct_call, 2),
        "ChrX_Hotspots": chrx_hot,
        "Overlap_With_20Pct": inter,
        "Jaccard_vs_20Pct": round(jaccard, 4),
        "Recall_of_20Pct": round(recall, 4),
        "Precision_vs_20Pct": round(precision, 4),
        "Overlap_Coeff_vs_20Pct": round(overlap_coeff, 4),
        "Chr_Density_Spearman_rho_vs_20Pct": round(float(rho_chr), 4),
        "Chr_Density_Spearman_p": float(p_rho_chr),
        "Chr_Density_Pearson_r_vs_20Pct": round(float(r_chr), 4),
        "Hotspot_Mean_SegDup_Pct": round(float(sd_hot.mean()), 2),
        "NonHotspot_Mean_SegDup_Pct": round(float(sd_non.mean()), 2),
        "SegDup_Mean_Fold_Enrich": round(sd_mean_fold, 2),
        "Hotspot_HasSegDup_Pct": round(has_sd_hot_pct, 1),
        "NonHotspot_HasSegDup_Pct": round(has_sd_non_pct, 1),
        "HasSegDup_Fisher_OR": round(float(sd_or), 2),
        "HasSegDup_Fisher_p": float(sd_fisher_p),
        "MWU_SegDup_p": float(mwu_sd_p),
        "CircShift_SegDup_p_2sided": round(sd_cs_p2, 5),
        "Logit_SegDup_OR_per_SD": round(logit_res["SegDup_Pct"][0], 3),
        "Logit_SegDup_p": float(logit_res["SegDup_Pct"][1]),
        "Hotspot_Mean_Repeat_Pct": round(rep_hot_mean, 2),
        "NonHotspot_Mean_Repeat_Pct": round(rep_non_mean, 2),
        "CircShift_Repeat_p_2sided": round(rep_cs_p2, 5),
        "Logit_Repeat_OR_per_SD": round(logit_res["Repeat_Total_Pct"][0], 3),
        "Logit_Repeat_p": float(logit_res["Repeat_Total_Pct"][1]),
        "Hotspot_Mean_Genes": round(gen_hot_mean, 2),
        "NonHotspot_Mean_Genes": round(gen_non_mean, 2),
        "CircShift_Genes_p_2sided": round(gen_cs_p2, 5),
        "Logit_Genes_OR_per_SD": round(logit_res["Protein_Coding_Genes"][0], 3),
        "Logit_Genes_p": float(logit_res["Protein_Coding_Genes"][1]),
        "Logit_Pseudo_R2": round(logit_res["pseudo_r2"], 4),
        "Pct_Hotspots_Fitch_NH_Ge3": round(float(pct_fitch_nh_ge3), 1),
        "Pct_Hotspots_Sankoff_NH_Ge3": round(float(pct_sankoff_nh_ge3), 1),
        "Pct_Hotspots_PureHuman_k5": round(float(pct_pure_human_k5), 1),
        "Median_Fitch_NH_Loss": round(med_fitch_nh, 1),
        "Median_Sankoff_NH_Loss": round(med_sankoff_nh, 1),
        "Retains_16p11_Core_29Mb": has_16p11_29,
        "Retains_17p11_Core_19Mb": has_17p11_19,
    }, chr_dens


def main():
    df_all = pd.read_csv(IN_CSV, dtype={"Human_Chr": str})
    df_call = df_all[df_all["Callable_NonN_Pct"] > 0].reset_index(drop=True)
    print(f"Total windows: {len(df_all)}, Callable windows (Callable_NonN_Pct > 0): {len(df_call)}")

    primary_mask_all = (df_all["Breaking_Mammals_N138"] >= 28).to_numpy()
    primary_mask_call = (df_call["Breaking_Mammals_N138"] >= 28).to_numpy()
    assert int(primary_mask_all.sum()) == 221, "Primary 221 mismatch!"
    primary_chr_dens_call = chr_density_series(df_call, primary_mask_call)

    # 1. Raw-species threshold sweep: 10%, 15%, 20%, 25%, 30%
    raw_thresholds = [
        ("10%", 14, "Breaking_Mammals >= 14/138 (10.1%)"),
        ("15%", 21, "Breaking_Mammals >= 21/138 (15.2%)"),
        ("20% (Primary)", 28, "Breaking_Mammals >= 28/138 (20.3%)"),
        ("25%", 35, "Breaking_Mammals >= 35/138 (25.4%)"),
        ("30%", 42, "Breaking_Mammals >= 42/138 (30.4%)"),
    ]

    rows_main = []
    chr_series_dict = {}
    for i, (lbl, cut, desc) in enumerate(raw_thresholds):
        m_all = (df_all["Breaking_Mammals_N138"] >= cut).to_numpy()
        m_call = (df_call["Breaking_Mammals_N138"] >= cut).to_numpy()
        res, cd = analyze_threshold(df_all, m_all, df_call, m_call, lbl, desc,
                                    primary_mask_all, primary_chr_dens_call, seed_offset=i * 10)
        rows_main.append(res)
        chr_series_dict[lbl.replace(" (Primary)", "")] = cd

    df_main = pd.DataFrame(rows_main)
    df_main.to_csv(OUT_MAIN, index=False)

    # 2. Phylogenetic non-human loss threshold sensitivity (Fitch & Sankoff)
    phylo_thresholds = [
        ("Fitch_NH >= 2", "Fitch_NonHuman_Loss_Branches", 2),
        ("Fitch_NH >= 3", "Fitch_NonHuman_Loss_Branches", 3),
        ("Fitch_NH >= 4", "Fitch_NonHuman_Loss_Branches", 4),
        ("Fitch_NH >= 5", "Fitch_NonHuman_Loss_Branches", 5),
        ("Fitch_NH >= 6", "Fitch_NonHuman_Loss_Branches", 6),
        ("Sankoff_NH >= 3", "Sankoff_NonHuman_Loss_Branches", 3),
        ("Sankoff_NH >= 5", "Sankoff_NonHuman_Loss_Branches", 5),
    ]
    rows_phylo = []
    for j, (lbl, col, cut) in enumerate(phylo_thresholds):
        m_all = (df_all[col] >= cut).to_numpy()
        m_call = (df_call[col] >= cut).to_numpy()
        res, cd = analyze_threshold(df_all, m_all, df_call, m_call, lbl, f"{col} >= {cut}",
                                    primary_mask_all, primary_chr_dens_call, seed_offset=500 + j * 10)
        rows_phylo.append(res)
        if lbl in ("Fitch_NH >= 3", "Sankoff_NH >= 3"):
            chr_series_dict[lbl] = cd

    df_phylo = pd.DataFrame(rows_phylo)
    df_phylo.to_csv(OUT_PHYLO, index=False)

    # 3. Pairwise chromosome-level Spearman rank correlation matrix (n=23 chromosomes)
    chr_series_dict["Continuous_Raw_Mean"] = df_call.groupby("Human_Chr", sort=True)["Breaking_Mammals_N138"].mean()
    chr_series_dict["Phylo_Fitch_NH_Mean"] = df_call.groupby("Human_Chr", sort=True)["Fitch_NonHuman_Loss_Branches"].mean()
    chr_series_dict["Phylo_Sankoff_NH_Mean"] = df_call.groupby("Human_Chr", sort=True)["Sankoff_NonHuman_Loss_Branches"].mean()

    chr_df = pd.DataFrame(chr_series_dict)
    corr_mat = chr_df.corr(method="spearman").round(4)
    corr_mat.index.name = "Metric"
    corr_mat.to_csv(OUT_CORR)

    print("\n=== PANEL A: RAW THRESHOLD SENSITIVITY (10% - 30%) ===")
    disp_cols = [
        "Threshold_Label", "N_Hotspots_All3040", "N_Hotspots_Callable2938", "ChrX_Hotspots",
        "Jaccard_vs_20Pct", "Chr_Density_Spearman_rho_vs_20Pct", "Chr_Density_Spearman_p",
        "Hotspot_Mean_SegDup_Pct", "NonHotspot_Mean_SegDup_Pct", "SegDup_Mean_Fold_Enrich",
        "HasSegDup_Fisher_OR", "HasSegDup_Fisher_p", "CircShift_SegDup_p_2sided",
        "Logit_SegDup_OR_per_SD", "Logit_SegDup_p"
    ]
    print(df_main[disp_cols].to_string(index=False))

    print("\n=== PANEL A (CONT.): REPEAT, GENES & PHYLO ROBUSTNESS ===")
    disp_cols2 = [
        "Threshold_Label", "Hotspot_Mean_Repeat_Pct", "NonHotspot_Mean_Repeat_Pct",
        "CircShift_Repeat_p_2sided", "Logit_Repeat_OR_per_SD", "Logit_Repeat_p",
        "Hotspot_Mean_Genes", "NonHotspot_Mean_Genes", "CircShift_Genes_p_2sided",
        "Logit_Genes_OR_per_SD", "Logit_Genes_p", "Pct_Hotspots_Fitch_NH_Ge3",
        "Pct_Hotspots_Sankoff_NH_Ge3", "Pct_Hotspots_PureHuman_k5", "Median_Fitch_NH_Loss",
        "Retains_16p11_Core_29Mb", "Retains_17p11_Core_19Mb"
    ]
    print(df_main[disp_cols2].to_string(index=False))

    print("\n=== PANEL B: CHROMOSOME-LEVEL SPEARMAN RANK CORRELATION (n=23 chrs) ===")
    print(corr_mat.to_string())

    print("\n=== PANEL C: PHYLOGENETIC NON-HUMAN LOSS THRESHOLD SENSITIVITY ===")
    print(df_phylo[[
        "Threshold_Label", "N_Hotspots_All3040", "N_Hotspots_Callable2938", "ChrX_Hotspots",
        "Chr_Density_Spearman_rho_vs_20Pct", "Hotspot_Mean_SegDup_Pct", "SegDup_Mean_Fold_Enrich",
        "HasSegDup_Fisher_OR", "CircShift_SegDup_p_2sided", "Logit_SegDup_OR_per_SD", "Logit_SegDup_p",
        "CircShift_Repeat_p_2sided", "Logit_Repeat_OR_per_SD", "Logit_Repeat_p",
        "CircShift_Genes_p_2sided", "Logit_Genes_p", "Retains_16p11_Core_29Mb", "Retains_17p11_Core_19Mb"
    ]].to_string(index=False))


if __name__ == "__main__":
    main()
