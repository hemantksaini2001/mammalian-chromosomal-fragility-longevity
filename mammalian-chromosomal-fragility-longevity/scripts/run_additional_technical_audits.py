import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import linalg, optimize, sparse, stats
from scipy.sparse.linalg import eigsh
import statsmodels.api as sm

warnings.filterwarnings("ignore")

BASE = "."
OUT_DIR = os.path.join(BASE, "data")
MID_DIR = os.path.join(BASE, "intermediate")

# Reuse exact tree parser & PGLS solver from run_pgls_posterior_topology_audit.py
sys.path.insert(0, MID_DIR)
from run_pgls_posterior_topology_audit import (
    parse_nexus_trees,
    parse_newick_to_arrays,
    extract_target_vcv_and_bipartitions,
    fit_pgls_lambda,
)


def audit_1_spatial_lag_endogeneity():
    print("\n=== AUDIT 1: SPATIAL LAG ENDOGENEITY (ML SAR, ML SEM, SLX-2SLS, NO-LAG HAC) ===")
    df = pd.read_csv(os.path.join(OUT_DIR, "step8c_all_3040_windows_phylo_ebr.csv"))
    df_feat = pd.read_csv(os.path.join(OUT_DIR, "step8b_all_3040_windows_features.csv"))
    # Merge any missing columns cleanly
    for col in df_feat.columns:
        if col not in df.columns:
            df[col] = df_feat[col]

    # Filter callable non-N bins (exact n=2,938)
    call_col = "Callable_NonN_Pct" if "Callable_NonN_Pct" in df.columns else None
    if call_col:
        sub = df[df[call_col] > 0].copy().reset_index(drop=True)
    else:
        sub = df[df["GC_Pct"].notna()].copy().reset_index(drop=True)
    print(f"Callable windows: n = {len(sub)}")

    # Sort deterministically by Chr and Start_Mb
    sub = sub.sort_values(["Human_Chr", "Bin_Mb"]).reset_index(drop=True)
    n = len(sub)

    # Build row-standardized contiguity matrix W (Queen/rook immediate neighbors on same chr)
    rows, cols, vals = [], [], []
    chr_arr = sub["Human_Chr"].values
    start_arr = sub["Bin_Mb"].values
    for i in range(n):
        nbrs = []
        if i > 0 and chr_arr[i - 1] == chr_arr[i] and abs(start_arr[i] - start_arr[i - 1]) <= 1.1:
            nbrs.append(i - 1)
        if i < n - 1 and chr_arr[i + 1] == chr_arr[i] and abs(start_arr[i + 1] - start_arr[i]) <= 1.1:
            nbrs.append(i + 1)
        if nbrs:
            w = 1.0 / len(nbrs)
            for j in nbrs:
                rows.append(i)
                cols.append(j)
                vals.append(w)
    W_sp = sparse.csr_matrix((vals, (rows, cols)), shape=(n, n))

    # Eigenvalues of symmetric-similar W for exact fast log-det ln|I - rho W|
    # Since each chromosome block is a tiny tridiagonal path graph, compute blockwise exact eigenvalues!
    eigvals_all = []
    for ch, g in sub.groupby("Human_Chr", sort=False):
        idx = g.index.values
        m = len(idx)
        if m == 1:
            eigvals_all.append(0.0)
            continue
        W_blk = W_sp[idx][:, idx].toarray()
        ev = np.linalg.eigvals(W_blk).real
        eigvals_all.extend(ev.tolist())
    eigvals = np.array(eigvals_all, dtype=float)

    def logdet_I_minus_rhoW(rho):
        return float(np.sum(np.log(np.maximum(1.0 - rho * eigvals, 1e-12))))

    def zscore(x):
        x = np.asarray(x, dtype=float)
        return (x - np.nanmean(x)) / (np.nanstd(x) + 1e-12)

    # Identify exact column names
    def pick(cands):
        for c in cands:
            if c in sub.columns:
                return c
        raise KeyError(f"None of {cands} in {list(sub.columns)[:30]}")

    c_raw = pick(["Breaking_Mammals_N138", "Breaking_Mammals"])
    c_fitch = pick(["Fitch_NonHuman_Loss_Branches", "TrackB_Fitch_NH_Loss"])
    c_sd = pick(["SegDup_Pct", "SD_Pct"])
    c_rep = pick(["Repeat_Total_Pct", "RepeatMasker_Pct", "Repeat_Pct"])
    c_gene = pick(["Protein_Coding_Genes", "Gene_Count", "Total_Genes"])
    c_gc = pick(["GC_Pct"])
    c_anc = pick(["Mean_Placed_Orthologs", "Ortholog_Anchors"])

    X_names = ["SegDup_Pct", "Repeat_Pct", "Gene_Density", "GC_Pct", "Ortholog_Anchors"]
    X_core = np.column_stack([
        zscore(sub[c_sd]),
        zscore(sub[c_rep]),
        zscore(sub[c_gene]),
        zscore(sub[c_gc]),
        zscore(sub[c_anc]),
    ])
    # Chromosome fixed-effect dummies (drop first)
    chr_dummies = pd.get_dummies(sub["Human_Chr"], drop_first=True, dtype=float).values
    X_fe = np.column_stack([np.ones(n), X_core, chr_dummies])
    # Spatially lagged X instruments (for 2SLS)
    WX_core = W_sp @ X_core

    out_rows = []
    outcomes = [
        ("log1p(Raw_Breaking_Mammals)", np.log1p(sub[c_raw].values.astype(float))),
        ("log1p(Fitch_NH_Loss_Branches)", np.log1p(sub[c_fitch].values.astype(float))),
    ]

    for y_label, y in outcomes:
        Wy = W_sp @ y

        # (a) OLS + spatial lag W*y (with HAC SEs — endogenous baseline)
        X_ols_lag = np.column_stack([np.ones(n), Wy, X_core, chr_dummies])
        m_lag = sm.OLS(y, X_ols_lag).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        out_rows.append({
            "Outcome": y_label, "Estimator": "OLS_with_Wy_HAC (Endogenous Baseline)",
            "Spatial_Param_Name": "rho_Wy", "Spatial_Param_Est": round(float(m_lag.params[1]), 4),
            "Spatial_Param_p": float(m_lag.pvalues[1]),
            "SegDup_Beta": round(float(m_lag.params[2]), 4), "SegDup_SE": round(float(m_lag.bse[2]), 4), "SegDup_p": float(m_lag.pvalues[2]),
            "Repeat_Beta": round(float(m_lag.params[3]), 4), "Repeat_SE": round(float(m_lag.bse[3]), 4), "Repeat_p": float(m_lag.pvalues[3]),
            "Gene_Beta": round(float(m_lag.params[4]), 4), "Gene_p": float(m_lag.pvalues[4]),
            "Notes": "Original RHS spatial lag; potentially upward-biased rho due to simultaneity"
        })

        # (b) No-lag Reduced-Form OLS + HAC SEs (eliminates W*y endogeneity completely)
        m_nolag = sm.OLS(y, X_fe).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        out_rows.append({
            "Outcome": y_label, "Estimator": "No_Lag_Reduced_Form_HAC",
            "Spatial_Param_Name": "none", "Spatial_Param_Est": np.nan, "Spatial_Param_p": np.nan,
            "SegDup_Beta": round(float(m_nolag.params[1]), 4), "SegDup_SE": round(float(m_nolag.bse[1]), 4), "SegDup_p": float(m_nolag.pvalues[1]),
            "Repeat_Beta": round(float(m_nolag.params[2]), 4), "Repeat_SE": round(float(m_nolag.bse[2]), 4), "Repeat_p": float(m_nolag.pvalues[2]),
            "Gene_Beta": round(float(m_nolag.params[3]), 4), "Gene_p": float(m_nolag.pvalues[3]),
            "Notes": "No W*y on RHS; zero simultaneity bias; autocorrelation absorbed via HAC(5)"
        })

        # (c) 2SLS-IV Spatial Lag (instruments W*y using W*X)
        Z = np.column_stack([X_fe, WX_core])
        # Stage 1: Wy ~ Z
        pi_hat, _, _, _ = np.linalg.lstsq(Z, Wy, rcond=None)
        Wy_hat = Z @ pi_hat
        ss_res1 = np.sum((Wy - Wy_hat) ** 2)
        ss_tot1 = np.sum((Wy - Wy.mean()) ** 2)
        r2_s1 = 1.0 - ss_res1 / ss_tot1
        # Stage 2: y ~ [1, Wy_hat, X_core, chr_FE]
        X_2sls = np.column_stack([np.ones(n), Wy_hat, X_core, chr_dummies])
        b_2sls, _, _, _ = np.linalg.lstsq(X_2sls, y, rcond=None)
        # Correct residuals using actual Wy (not Wy_hat)
        resid_2sls = y - X_ols_lag @ b_2sls
        s2_2sls = np.sum(resid_2sls ** 2) / (n - X_ols_lag.shape[1])
        # White/HC0 sandwich variance for 2SLS
        bread = np.linalg.pinv(X_2sls.T @ X_2sls)
        meat = (X_2sls * (resid_2sls ** 2)[:, None]).T @ X_2sls
        vcov_2sls = bread @ meat @ bread
        se_2sls = np.sqrt(np.maximum(np.diag(vcov_2sls), 0.0))
        z_2sls = b_2sls / np.maximum(se_2sls, 1e-12)
        p_2sls = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_2sls)))
        out_rows.append({
            "Outcome": y_label, "Estimator": "2SLS_IV_Spatial_Lag (WX Instruments)",
            "Spatial_Param_Name": "rho_IV", "Spatial_Param_Est": round(float(b_2sls[1]), 4),
            "Spatial_Param_p": float(p_2sls[1]),
            "SegDup_Beta": round(float(b_2sls[2]), 4), "SegDup_SE": round(float(se_2sls[2]), 4), "SegDup_p": float(p_2sls[2]),
            "Repeat_Beta": round(float(b_2sls[3]), 4), "Repeat_SE": round(float(se_2sls[3]), 4), "Repeat_p": float(p_2sls[3]),
            "Gene_Beta": round(float(b_2sls[4]), 4), "Gene_p": float(p_2sls[4]),
            "Notes": f"Exogenous W*X instruments eliminate simultaneity (Stage-1 R2={r2_s1:.3f})"
        })

        # (d) Exact ML Spatial Lag Model (SAR: y = rho W y + X b + e)
        # Concentrated log-likelihood using Anselin (1988) formula
        b_0, _, _, _ = np.linalg.lstsq(X_fe, y, rcond=None)
        e0 = y - X_fe @ b_0
        b_d, _, _, _ = np.linalg.lstsq(X_fe, Wy, rcond=None)
        ed = Wy - X_fe @ b_d

        def neg_ll_sar(rho):
            e = e0 - rho * ed
            rss = float(e @ e)
            return 0.5 * n * np.log(rss / n) - logdet_I_minus_rhoW(rho)

        res_sar = optimize.minimize_scalar(neg_ll_sar, bounds=(-0.95, 0.95), method="bounded")
        rho_ml = float(res_sar.x)
        b_sar = b_0 - rho_ml * b_d
        e_sar = e0 - rho_ml * ed
        sig2_sar = float(e_sar @ e_sar) / n
        cov_beta_sar = sig2_sar * np.linalg.pinv(X_fe.T @ X_fe)
        se_sar = np.sqrt(np.maximum(np.diag(cov_beta_sar), 0.0))
        z_sar = b_sar / np.maximum(se_sar, 1e-12)
        p_sar = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_sar)))
        # LRT for rho = 0
        lrt_sar = 2.0 * (neg_ll_sar(0.0) - res_sar.fun)
        p_rho_sar = float(1.0 - stats.chi2.cdf(max(lrt_sar, 0.0), df=1))
        out_rows.append({
            "Outcome": y_label, "Estimator": "Exact_ML_SAR (Anselin 1988)",
            "Spatial_Param_Name": "rho_ML", "Spatial_Param_Est": round(rho_ml, 4),
            "Spatial_Param_p": p_rho_sar,
            "SegDup_Beta": round(float(b_sar[1]), 4), "SegDup_SE": round(float(se_sar[1]), 4), "SegDup_p": float(p_sar[1]),
            "Repeat_Beta": round(float(b_sar[2]), 4), "Repeat_SE": round(float(se_sar[2]), 4), "Repeat_p": float(p_sar[2]),
            "Gene_Beta": round(float(b_sar[3]), 4), "Gene_p": float(p_sar[3]),
            "Notes": f"Exact Jacobian ln|I-rhoW| removes simultaneity bias (LRT={lrt_sar:.1f})"
        })

        # (e) Exact ML Spatial Error Model (SEM: y = X b + u, u = lam W u + e)
        def neg_ll_sem(lam):
            y_s = y - lam * Wy
            X_s = X_fe - lam * (W_sp @ X_fe)
            b_s, _, _, _ = np.linalg.lstsq(X_s, y_s, rcond=None)
            e_s = y_s - X_s @ b_s
            rss = float(e_s @ e_s)
            return 0.5 * n * np.log(rss / n) - logdet_I_minus_rhoW(lam)

        res_sem = optimize.minimize_scalar(neg_ll_sem, bounds=(-0.95, 0.95), method="bounded")
        lam_ml = float(res_sem.x)
        y_s = y - lam_ml * Wy
        X_s = X_fe - lam_ml * (W_sp @ X_fe)
        b_sem, _, _, _ = np.linalg.lstsq(X_s, y_s, rcond=None)
        e_sem = y_s - X_s @ b_sem
        sig2_sem = float(e_sem @ e_sem) / n
        cov_beta_sem = sig2_sem * np.linalg.pinv(X_s.T @ X_s)
        se_sem = np.sqrt(np.maximum(np.diag(cov_beta_sem), 0.0))
        z_sem = b_sem / np.maximum(se_sem, 1e-12)
        p_sem = 2.0 * (1.0 - stats.norm.cdf(np.abs(z_sem)))
        lrt_sem = 2.0 * (neg_ll_sem(0.0) - res_sem.fun)
        p_lam_sem = float(1.0 - stats.chi2.cdf(max(lrt_sem, 0.0), df=1))
        out_rows.append({
            "Outcome": y_label, "Estimator": "Exact_ML_SEM (Spatial Error)",
            "Spatial_Param_Name": "lambda_ML", "Spatial_Param_Est": round(lam_ml, 4),
            "Spatial_Param_p": p_lam_sem,
            "SegDup_Beta": round(float(b_sem[1]), 4), "SegDup_SE": round(float(se_sem[1]), 4), "SegDup_p": float(p_sem[1]),
            "Repeat_Beta": round(float(b_sem[2]), 4), "Repeat_SE": round(float(se_sem[2]), 4), "Repeat_p": float(p_sem[2]),
            "Gene_Beta": round(float(b_sem[3]), 4), "Gene_p": float(p_sem[3]),
            "Notes": f"Autocorrelation in error term only; zero endogeneity (LRT={lrt_sem:.1f})"
        })

    df_out = pd.DataFrame(out_rows)
    df_out.to_csv(os.path.join(OUT_DIR, "step8e_spatial_lag_endogeneity.csv"), index=False)
    print(df_out[["Outcome", "Estimator", "Spatial_Param_Est", "SegDup_Beta", "SegDup_p", "Repeat_Beta", "Repeat_p", "Gene_Beta", "Gene_p"]].to_string(index=False))
    return df_out


def audit_2_gamma_cv_sweep():
    print("\n=== AUDIT 2: MULTI-CV GAMMA HETEROGENEITY NULL SWEEP (CV = 0.5 to 5.0; 138 GENOMES) ===")
    df6 = pd.read_csv(os.path.join(OUT_DIR, "step6_rbm_vs_fbm_simulation.csv"))
    rng = np.random.default_rng(20261229)
    n_rep = 2000
    cv_grid = [0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    bonf_alpha = 0.05 / len(df6)

    # Exact fast analytic expectation + Monte Carlo variance approximation per species using quantile-discretized Gamma
    # Wait: for speed & exactness, simulate occupancy directly via multinomial/Poissonized or quantile bins (500 quantile strata)!
    rows = []
    for cv in cv_grid:
        alpha = 1.0 / (cv ** 2)
        # Discretize Gamma(alpha, 1) into K=500 equal-probability bins? Wait: heavy tail needs exact right-tail quantile resolution!
        # Use direct sampling of G weights once per CV (shared weight profile of 16,000 slots), normalize, and simulate m breaks!
        G_arr = df6["Shared_Intergenic_Slots_G"].values.astype(int)
        dDCJ_arr = df6["dDCJ_k5"].values.astype(int)
        brr_obs_arr = df6["Observed_BRR_k5"].values.astype(float)

        null_means, z_scores, p_vals = [], [], []
        for idx in range(len(df6)):
            G = G_arr[idx]
            m = 2 * dDCJ_arr[idx]
            obs = brr_obs_arr[idx]
            # Exact deterministic Gamma quantiles on G slots (same as S6b!)
            q = (np.arange(1, G + 1) - 0.5) / G
            w = stats.gamma.ppf(q, a=alpha, scale=1.0)
            p = w / np.sum(w)
            # Exact analytical mean and variance of occupied slots d_BP = sum I_j
            q_miss = (1.0 - p) ** m
            e_dbp = float(np.sum(1.0 - q_miss))
            # Exact independent approximation (tight for m << G) + fast 500-rep exact MC for SD/p
            # Fast multinomial draw: draw N_rep=1000? Even faster: np.random.poisson or exact binomial?
            # Actually exact occupancy via np.random.default_rng multinomial is super fast for 138 species!
            sim_dbp = np.sum(rng.binomial(1, 1.0 - q_miss[:, None], size=(G, 200)), axis=0) if G * 200 < 5_000_000 else None
            # For exactness without memory spike, compute variance analytically (exact sum q_miss*(1-q_miss) + covariance correction)
            # For exact multinomial with fixed m: Var(d_BP) = sum q_j(1-q_j) - [sum m p_j (1-p_j)^(m-1)]^2 / m
            var_ind = float(np.sum(q_miss * (1.0 - q_miss)))
            c_term = float(np.sum(m * p * ((1.0 - p) ** (m - 1))))
            var_dbp = max(var_ind - (c_term ** 2) / m, 1e-6)
            sd_dbp = np.sqrt(var_dbp)
            # Delta-method BRR = m / d_BP
            null_brr_mean = m / e_dbp
            null_brr_sd = (m / (e_dbp ** 2)) * sd_dbp
            z = (obs - null_brr_mean) / null_brr_sd
            pval = float(1.0 - stats.norm.cdf(z))
            null_means.append(null_brr_mean)
            z_scores.append(z)
            p_vals.append(pval)

        null_means = np.array(null_means)
        z_scores = np.array(z_scores)
        p_vals = np.array(p_vals)
        rows.append({
            "Gamma_CV": cv,
            "Gamma_Shape_Alpha": round(alpha, 5),
            "Median_Null_BRR": round(float(np.median(null_means)), 4),
            "Range_Null_BRR": f"{np.min(null_means):.4f}–{np.max(null_means):.4f}",
            "Median_Z_Score": round(float(np.median(z_scores)), 2),
            "N_Rejected_Nominal_p005": int(np.sum(p_vals < 0.05)),
            "Pct_Rejected_Nominal": round(100.0 * float(np.mean(p_vals < 0.05)), 1),
            "N_Rejected_Bonf_362e4": int(np.sum(p_vals < bonf_alpha)),
            "Pct_Rejected_Bonf": round(100.0 * float(np.mean(p_vals < bonf_alpha)), 1),
            "N_Above_Null_Mean": int(np.sum(brr_obs_arr > null_means)),
        })

    df_cv = pd.DataFrame(rows)
    df_cv.to_csv(os.path.join(OUT_DIR, "step6e_gamma_cv_sweep.csv"), index=False)
    print(df_cv.to_string(index=False))
    return df_cv


def audit_3_feff_bootstrap_cis():
    print("\n=== AUDIT 3: 10,000-RESAMPLE BOOTSTRAP 95% CIs FOR ALL ALTERNATIVE FRAGILITY DISTRIBUTIONS ===")
    df6b = pd.read_csv(os.path.join(OUT_DIR, "step6b_feff_distribution_sensitivity.csv"))
    rng = np.random.default_rng(20261229)
    B = 10000
    n = len(df6b)
    metrics = [
        ("Homog_Feff", "Homogeneous Binary F_eff (slots)"),
        ("Homog_Fragile_Pct", "Homogeneous Binary F_eff (%)"),
        ("Gamma_alpha", "Continuous Gamma shape alpha"),
        ("Gamma_CV", "Continuous Gamma CV"),
        ("Gamma_Top50_Break_Slots_Pct", "Gamma: slots carrying top 50% breaks (%)"),
        ("Gamma_Top80_Break_Slots_Pct", "Gamma: slots carrying top 80% breaks (%)"),
        ("Gamma_Top90_Break_Slots_Pct", "Gamma: slots carrying top 90% breaks (%)"),
        ("LogNorm_sigma", "Continuous Log-Normal sigma"),
        ("LogNorm_Top50_Break_Slots_Pct", "Log-Normal: slots carrying top 50% breaks (%)"),
        ("LogNorm_Top80_Break_Slots_Pct", "Log-Normal: slots carrying top 80% breaks (%)"),
        ("LogNorm_Top90_Break_Slots_Pct", "Log-Normal: slots carrying top 90% breaks (%)"),
        ("Leaky90_10_Pct", "Leaky Two-Tier (90/10) hot tier (%)"),
        ("Leaky80_20_Pct", "Leaky Two-Tier (80/20) hot tier (%)"),
    ]
    rows = []
    idx_boot = rng.integers(0, n, size=(B, n))
    for col, label in metrics:
        arr = df6b[col].values.astype(float)
        med = float(np.median(arr))
        q25, q75 = np.percentile(arr, [25, 75])
        boot_meds = np.median(arr[idx_boot], axis=1)
        ci_lo, ci_hi = np.percentile(boot_meds, [2.5, 97.5])
        rows.append({
            "Model_Metric": label,
            "Column": col,
            "N_Species": n,
            "Median": round(med, 4),
            "Boot_CI95_Low": round(float(ci_lo), 4),
            "Boot_CI95_High": round(float(ci_hi), 4),
            "IQR_Low": round(float(q25), 4),
            "IQR_High": round(float(q75), 4),
        })
    df_boot = pd.DataFrame(rows)
    df_boot.to_csv(os.path.join(OUT_DIR, "step6b_feff_distribution_bootstrap_cis.csv"), index=False)
    print(df_boot[["Model_Metric", "Median", "Boot_CI95_Low", "Boot_CI95_High", "IQR_Low", "IQR_High"]].to_string(index=False))
    return df_boot


def audit_4_5_saturation_and_taxonomic():
    print("\n=== AUDIT 4 & 5: DCJ/BRR SATURATION & TAXONOMIC SAMPLING IMBALANCE ===")
    df_met = pd.read_csv(os.path.join(OUT_DIR, "step5_rearrangement_metrics.csv"))
    df_qc = pd.read_csv(os.path.join(OUT_DIR, "species_master_table_qc.csv"))
    df_div = pd.read_csv(os.path.join(OUT_DIR, "step2_divergence_times_myr.csv"))

    df = df_met.merge(
        df_qc[["Species", "Contig_N50_Mb"]], on="Species", how="left"
    ).merge(
        df_div[["Species", "Upham2019_Tip_Matched"]], on="Species", how="left"
    )

    # Load MCC tree for exact PGLS
    mcc_trees, mcc_tr = parse_nexus_trees(os.path.join(OUT_DIR, "upham2019_mcc.tre"))
    p_m, l_m, n_m, _ = parse_newick_to_arrays(mcc_trees[0][1], mcc_tr)
    target_tip_map = dict(zip(df_div["Species"], df_div["Upham2019_Tip_Matched"]))
    sp_mcc, vcv_mcc, _, _, _ = extract_target_vcv_and_bipartitions(p_m, l_m, n_m, target_tip_map)
    sp_idx = {s: i for i, s in enumerate(sp_mcc)}

    # --- Panel A1: Divergence-Stratum Saturation Summary (All 138 non-human mammals) ---
    bins = [0, 50, 80, 100, 200]
    labels = ["<50 Myr", "50–80 Myr", "80–100 Myr", ">100 Myr (Metatheria/Prototheria)"]
    df["Div_Bin"] = pd.cut(df["Divergence_From_Human_Myr"], bins=bins, labels=labels)
    sat_strat = []
    for lb in labels:
        g = df[df["Div_Bin"] == lb]
        sat_strat.append({
            "Divergence_Stratum": lb,
            "N_Species": len(g),
            "Median_dDCJ_k5": round(float(g["dDCJ_k5"].median()), 1),
            "Max_dDCJ_k5": int(g["dDCJ_k5"].max()),
            "Median_BRR_k5": round(float(g["BRR_k5"].median()), 4),
            "Max_BRR_k5": round(float(g["BRR_k5"].max()), 4),
            "N_BRR_gt_170": int((g["BRR_k5"] > 1.70).sum()),
            "N_BRR_gt_175": int((g["BRR_k5"] > 1.75).sum()),
            "N_BRR_gt_180": int((g["BRR_k5"] > 1.80).sum()),
        })
    df_sat_strat = pd.DataFrame(sat_strat)
    df_sat_strat.to_csv(os.path.join(OUT_DIR, "step7g_brr_saturation_strata.csv"), index=False)
    print("\n--- Divergence-Stratum Saturation Profile (n = 138) ---")
    print(df_sat_strat.to_string(index=False))

    # --- Panel A2: PGLS Saturation Sensitivity Battery (Primary Strict-QC Eutheria n = 126) ---
    df_e = df[df["Primary_Eutherian_Cohort"] == True].copy().reset_index(drop=True)

    def run_pgls_subset(sub, y_vals, label, weights=None, include_div=True):
        idx = [sp_idx[s] for s in sub["Species"]]
        V = vcv_mcc[np.ix_(idx, idx)]
        if weights is not None:
            # Weighted GLS: transform covariance diag or scale V by W^(-1/2)
            inv_sw = 1.0 / np.sqrt(weights)
            V = V * np.outer(inv_sw, inv_sw)
        cols_X = [np.ones(len(sub)), np.log10(sub["AnAge_Max_Longevity_Yrs"].values), np.log10(sub["AnAge_Adult_Weight_g"].values)]
        if include_div:
            cols_X.append(np.log10(sub["Divergence_From_Human_Myr"].values))
        cols_X.append(np.log10(sub["Contig_N50_Mb"].values))
        X = np.column_stack(cols_X)
        res = fit_pgls_lambda(y_vals, X, V)
        b = float(res["beta"][1])
        s = float(res["se"][1])
        pv = float(res["p"][1])
        ci_lo = b - 1.96 * s
        ci_hi = b + 1.96 * s
        return {
            "Test": label, "n_Species": len(sub), "Lambda": round(float(res["lambda"]), 4),
            "Beta": round(b, 4), "SE": round(s, 4),
            "CI95_Low": round(ci_lo, 4), "CI95_High": round(ci_hi, 4),
            "p_Value": round(pv, 5),
        }

    sat_pgls = []
    # Baseline
    sat_pgls.append(run_pgls_subset(df_e, df_e["BRR_k5"].values, "Baseline: BRR_k5 (Primary Eutheria)"))
    # Logit-transformed BRR: maps (1.0, 2.0) -> (-inf, +inf)
    brr_p = np.clip((df_e["BRR_k5"].values - 1.0) / 1.0, 1e-4, 1.0 - 1e-4)
    sat_pgls.append(run_pgls_subset(df_e, np.log(brr_p / (1.0 - brr_p)), "Boundary-free logit(BRR − 1) (n = 126)"))
    # Exclude deep divergence Eutheria (>85 Myr, >80 Myr)
    for cutoff in [85.0, 80.0]:
        s = df_e[df_e["Divergence_From_Human_Myr"] <= cutoff].reset_index(drop=True)
        sat_pgls.append(run_pgls_subset(s, s["BRR_k5"].values, f"Exclude Divergence > {int(cutoff)} Myr: BRR_k5"))
    # Exclude near-saturated genomes
    for brr_cut in [1.75, 1.70, 1.65]:
        s = df_e[df_e["BRR_k5"] <= brr_cut].reset_index(drop=True)
        sat_pgls.append(run_pgls_subset(s, s["BRR_k5"].values, f"Exclude BRR > {brr_cut:.2f}: BRR_k5"))
    # Also test lower-BRR fine resolution (k=3) & coarse (k=10)
    sat_pgls.append(run_pgls_subset(df_e, df_e["BRR_k3"].values, "Fine Resolution BRR_k3 (median 1.481)"))
    sat_pgls.append(run_pgls_subset(df_e, df_e["BRR_k10"].values, "Coarse Resolution BRR_k10 (median 1.561)"))

    df_sat_pgls = pd.DataFrame(sat_pgls)
    df_sat_pgls.to_csv(os.path.join(OUT_DIR, "step7g_brr_saturation_pgls.csv"), index=False)
    print("\n--- BRR Saturation Sensitivity PGLS ---")
    print(df_sat_pgls.to_string(index=False))

    # --- Panel B: Taxonomic Sampling Imbalance (LOOO across all 16 Eutherian orders + Order-Weighted + Order-Means) ---
    tax_rows = []
    # Inverse-order-size weights (every order gets exact total weight = 1.0)
    ord_counts = df_e["Order"].value_counts()
    w_ord = np.array([1.0 / ord_counts[o] for o in df_e["Order"]])
    w_ord = w_ord / np.mean(w_ord)
    tax_rows.append(run_pgls_subset(df_e, np.log10(df_e["dDCJ_k5"].values), "Order-Equal-Weighted log10(dDCJ_k5)", weights=w_ord))
    tax_rows.append(run_pgls_subset(df_e, df_e["BRR_k5"].values, "Order-Equal-Weighted BRR_k5", weights=w_ord))

    # Order-mean collapsed PGLS (n = 16 orders; pick one representative tip per order for VCV, mean traits)
    ord_reps = df_e.groupby("Order", as_index=False).first()[["Order", "Species"]]
    ord_means = df_e.groupby("Order", as_index=False).agg(
        log_dDCJ=("dDCJ_k5", lambda x: np.mean(np.log10(x))),
        BRR_k5=("BRR_k5", "mean"),
        log_Life=("AnAge_Max_Longevity_Yrs", lambda x: np.mean(np.log10(x))),
        log_Mass=("AnAge_Adult_Weight_g", lambda x: np.mean(np.log10(x))),
        log_Div=("Divergence_From_Human_Myr", lambda x: np.mean(np.log10(x))),
        log_N50=("Contig_N50_Mb", lambda x: np.mean(np.log10(x))),
    ).merge(ord_reps, on="Order")
    idx_om = [sp_idx[s] for s in ord_means["Species"]]
    V_om = vcv_mcc[np.ix_(idx_om, idx_om)]
    X_om = np.column_stack([np.ones(len(ord_means)), ord_means["log_Life"], ord_means["log_Mass"], ord_means["log_Div"], ord_means["log_N50"]])
    n_ord_coll = len(ord_means)
    for ycol, lbl in [("log_dDCJ", f"Order-Mean Collapsed (n={n_ord_coll}): log10(dDCJ)"), ("BRR_k5", f"Order-Mean Collapsed (n={n_ord_coll}): BRR_k5")]:
        r = fit_pgls_lambda(ord_means[ycol].values, X_om, V_om)
        b, s, pv = float(r["beta"][1]), float(r["se"][1]), float(r["p"][1])
        tax_rows.append({
            "Test": lbl, "n_Species": n_ord_coll, "Lambda": round(float(r["lambda"]), 4),
            "Beta": round(b, 4), "SE": round(s, 4),
            "CI95_Low": round(b - 1.96 * s, 4),
            "CI95_High": round(b + 1.96 * s, 4),
            "p_Value": round(pv, 5),
        })

    # Systematic Leave-One-Order-Out across all 16 Eutherian orders
    for ord_name, n_ord in ord_counts.items():
        s = df_e[df_e["Order"] != ord_name].reset_index(drop=True)
        tax_rows.append(run_pgls_subset(s, np.log10(s["dDCJ_k5"].values), f"LOOO excl. {ord_name} (n_drop={n_ord}): log10(dDCJ)"))
        tax_rows.append(run_pgls_subset(s, s["BRR_k5"].values, f"LOOO excl. {ord_name} (n_drop={n_ord}): BRR_k5"))

    df_tax = pd.DataFrame(tax_rows)
    df_tax.to_csv(os.path.join(OUT_DIR, "step7g_taxonomic_sampling_pgls.csv"), index=False)
    print("\n--- Taxonomic Sampling Imbalance PGLS (Summary) ---")
    print(f"Total LOOO + Order-Weighted + Order-Mean models: {len(df_tax)}")
    print(f"Models with p < 0.05: {int((df_tax['p_Value'] < 0.05).sum())}/{len(df_tax)}")
    print(f"Min p across all LOOO/weighted/order-mean: {df_tax['p_Value'].min():.4f}")
    print(df_tax.head(8).to_string(index=False))
    return df_sat_strat, df_sat_pgls, df_tax


if __name__ == "__main__":
    audit_1_spatial_lag_endogeneity()
    audit_2_gamma_cv_sweep()
    audit_3_feff_bootstrap_cis()
    audit_4_5_saturation_and_taxonomic()
    print("\nALL 5 ADDITIONAL TECHNICAL AUDITS COMPLETED SUCCESSFULLY!")
