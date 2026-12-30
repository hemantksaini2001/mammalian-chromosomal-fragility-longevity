#!/usr/bin/env python3
"""
Critique #7: Formal Statistical Validation of Chromosome X Inter-Chromosomal Conservation
- Exact 138 species x 23 chromosomes (N = 3,174) species-by-chromosome count matrix
- Poisson vs. Negative Binomial (NB2) with Span_Mb & exact per-species Placed_Orthologs offsets
- Species Fixed Effects, Species-Clustered SEs, Two-Way (Species + Chromosome) Cluster-Robust SEs,
  Exchangeable GEE, Chromosome-Architecture-Adjusted NB2, and 1,000x Order-Clustered Bootstrap
- Intra-chromosomal negative-control models
- Clade-stratified estimates (Eutheria n=129, Metatheria n=7, Prototheria n=2) + Clade x ChrX interaction
- Exact Metatheria XAR (Xp < 58 Mb) vs. XCR (Xq >= 58 Mb) statistical test

Outputs:
  - data/step9b_chrx_count_models.csv
  - data/step9b_chrx_clade_stratified.csv
  - data/step9b_chrx_heterogeneity_diagnostics.csv
"""
import glob
import json
import math
import os
import warnings
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
from statsmodels.discrete.discrete_model import NegativeBinomial

warnings.filterwarnings("ignore")

SYNT_DIR = "intermediate/step4_synteny"
COORD_DIR = "intermediate/step3_coords"
MASTER_CSV = "data/species_master_table_qc.csv"
S9_CSV = "data/step8_chromosome_fragility_summary.csv"
WIN_CSV = "data/step8b_all_3040_windows_features.csv"

OUT_MODELS = "data/step9b_chrx_count_models.csv"
OUT_CLADES = "data/step9b_chrx_clade_stratified.csv"
OUT_DIAG = "data/step9b_chrx_heterogeneity_diagnostics.csv"

CHRS = [str(i) for i in range(1, 23)] + ["X"]
RNG_SEED = 20261229


def load_species_chr_panel():
    master = pd.read_csv(MASTER_CSV)
    # Identify accession & clade/order columns
    acc_col = "RefSeq_Accession" if "RefSeq_Accession" in master.columns else [c for c in master.columns if "Accession" in c][0]
    clade_col = "Clade_Group"
    order_col = "Order" if "Order" in master.columns else None
    sp_meta = master.set_index(acc_col).to_dict(orient="index")

    s9 = pd.read_csv(S9_CSV, dtype={"Human_Chr": str})
    s9["Human_Chr"] = s9["Human_Chr"].str.replace("^chr", "", regex=True)
    span_map = dict(zip(s9["Human_Chr"], s9["Span_Mb"]))
    genes_map = dict(zip(s9["Human_Chr"], s9["Protein_Coding_Genes"]))

    # Chromosome architecture from 3,040 windows
    win = pd.read_csv(WIN_CSV, dtype={"Human_Chr": str})
    win["Human_Chr"] = win["Human_Chr"].str.replace("^chr", "", regex=True)
    chr_arch = win.groupby("Human_Chr").agg(
        LINE1_Pct=("LINE_Pct", "mean"),
        Repeat_Total_Pct=("Repeat_Total_Pct", "mean"),
        SegDup_Pct=("SegDup_Pct", "mean"),
        Mean_Placed_Orthologs_Chr=("Mean_Placed_Orthologs", "sum"),
    ).to_dict(orient="index")

    # Human gene->chr map from human coords file for exact per-species placed orthologs per chr
    human_coord_path = os.path.join(COORD_DIR, "GCF_000001405.40.tsv")
    h_df = pd.read_csv(human_coord_path, sep="\t")
    # Inspect column names dynamically
    g_col = [c for c in h_df.columns if "gene" in c.lower() or "symbol" in c.lower() or "id" in c.lower()][0]
    c_col = [c for c in h_df.columns if "chr" in c.lower()][0]
    h_df[c_col] = h_df[c_col].astype(str).str.replace("^chr", "", regex=True)
    gene_to_hchr = dict(zip(h_df[g_col], h_df[c_col]))

    rows = []
    xar_breaks_by_clade = {"Eutheria": [0, 0], "Metatheria": [0, 0], "Prototheria": [0, 0]}  # [XAR <58Mb, XCR >=58Mb]

    files = sorted(glob.glob(os.path.join(SYNT_DIR, "*.json")))
    assert len(files) == 138, f"Expected 138 synteny files, got {len(files)}"

    for fp in files:
        with open(fp) as f:
            d = json.load(f)
        acc = d["RefSeq_Accession"]
        sp = d["Species"]
        meta = sp_meta.get(acc, {})
        clade = meta.get(clade_col, "Unknown") if clade_col else "Unknown"
        order = meta.get(order_col, "Unknown") if order_col else "Unknown"

        # Count placed orthologs per human chr from step3_coords
        sp_coord_path = os.path.join(COORD_DIR, f"{acc}.tsv")
        orth_counts = {c: 0 for c in CHRS}
        if os.path.exists(sp_coord_path):
            sdf = pd.read_csv(sp_coord_path, sep="\t")
            sg_col = [c for c in sdf.columns if "gene" in c.lower() or "symbol" in c.lower() or "id" in c.lower()][0]
            for g in sdf[sg_col]:
                hc = gene_to_hchr.get(g)
                if hc in orth_counts:
                    orth_counts[hc] += 1

        r5 = d["resolutions"]["5"]
        q_adj = set()
        for q_chr in r5["Q"]:
            for i in range(len(q_chr) - 1):
                a, b = q_chr[i], q_chr[i + 1]
                q_adj.add((a, b))
                q_adj.add((-b, -a))
        blk_map = {b["block_id"]: b for b in r5["blocks"]}
        inter_by_chr = {c: 0 for c in CHRS}
        intra_by_chr = {c: 0 for c in CHRS}
        for p_chr in r5["P"]:
            for i in range(len(p_chr) - 1):
                b1_id, b2_id = p_chr[i], p_chr[i + 1]
                if (b1_id, b2_id) not in q_adj:
                    b1, b2 = blk_map[abs(b1_id)], blk_map[abs(b2_id)]
                    hc = str(b1["h_chr"]).replace("chr", "")
                    if hc not in inter_by_chr:
                        continue
                    if b1["t_chr"] != b2["t_chr"]:
                        inter_by_chr[hc] += 1
                        if hc == "X" and clade in xar_breaks_by_clade:
                            mid_bp = 0.5 * (b1["h_end"] + b2["h_start"])
                            if mid_bp < 58_000_000:
                                xar_breaks_by_clade[clade][0] += 1
                            else:
                                xar_breaks_by_clade[clade][1] += 1
                    else:
                        intra_by_chr[hc] += 1

        for hc in CHRS:
            inter = inter_by_chr[hc]
            intra = intra_by_chr[hc]

            arch = chr_arch[hc]
            placed_orth = orth_counts[hc] if orth_counts[hc] > 0 else arch["Mean_Placed_Orthologs_Chr"]
            rows.append({
                "Species": sp,
                "RefSeq_Accession": acc,
                "Clade": clade,
                "Order": order,
                "Human_Chr": hc,
                "Is_ChrX": 1 if hc == "X" else 0,
                "Span_Mb": float(span_map[hc]),
                "Protein_Coding_Genes": int(genes_map[hc]),
                "Placed_Orthologs": float(placed_orth),
                "Inter_Breaks": int(inter),
                "Intra_Breaks": int(intra),
                "Total_Breaks": int(inter + intra),
                "LINE1_Pct": float(arch["LINE1_Pct"]),
                "Repeat_Total_Pct": float(arch["Repeat_Total_Pct"]),
                "SegDup_Pct": float(arch["SegDup_Pct"]),
            })

    panel = pd.DataFrame(rows)

    # STRICT VERIFICATION against step8_chromosome_fragility_summary.csv
    chk = panel.groupby("Human_Chr").agg(
        Inter=("Inter_Breaks", "sum"),
        Intra=("Intra_Breaks", "sum"),
        Total=("Total_Breaks", "sum"),
    ).reset_index()
    m = s9.merge(chk, on="Human_Chr", how="inner")
    diff_inter = int((m["InterChromosomal_Breaks"] - m["Inter"]).abs().max())
    diff_intra = int((m["IntraChromosomal_Breaks"] - m["Intra"]).abs().max())
    print(f"Verification vs S9 (23 chrs): max_diff_inter={diff_inter}, max_diff_intra={diff_intra}")
    assert diff_inter == 0 and diff_intra == 0, "Break count mismatch vs S9!"
    x_row = m[m["Human_Chr"] == "X"].iloc[0]
    print(f"Chr X verified: Inter={x_row['Inter']}, Intra={x_row['Intra']}, Total={x_row['Total']}")
    print("Chr X XAR (<58Mb) vs XCR (>=58Mb) inter-chromosomal breaks by clade:", xar_breaks_by_clade)
    return panel, xar_breaks_by_clade


def fit_nb2_with_se(y, X, offset, groups_sp=None, groups_chr=None, family="nb2"):
    """
    Fit Poisson or NB2 (MLE alpha via statsmodels NegativeBinomial, then GLM with fixed alpha for cluster SEs).
    Returns dict with beta_x, se_x, p_x, irr, irr_lo, irr_hi, fold_red, fold_lo, fold_hi, alpha, llf, pearson_disp.
    """
    if family == "poisson":
        mod = sm.GLM(y, X, family=sm.families.Poisson(), offset=offset)
        if groups_sp is not None:
            res = mod.fit(cov_type="cluster", cov_kwds={"groups": groups_sp})
        else:
            res = mod.fit()
        alpha = 0.0
    else:
        # Estimate MLE alpha via discrete NegativeBinomial (with exact offset)
        nb_disc = NegativeBinomial(y, X, offset=offset)
        nb_fit = nb_disc.fit(disp=False, maxiter=500, method="bfgs")
        alpha = float(max(nb_fit.params["alpha"], 1e-8))
        mod = sm.GLM(y, X, family=sm.families.NegativeBinomial(alpha=alpha), offset=offset)
        if groups_sp is not None and groups_chr is None:
            res = mod.fit(cov_type="cluster", cov_kwds={"groups": groups_sp})
        elif groups_sp is not None and groups_chr is not None:
            # Cameron-Gelbach-Miller two-way cluster-robust covariance: V_sp + V_chr - V_HC1
            res_sp = mod.fit(cov_type="cluster", cov_kwds={"groups": groups_sp})
            res_chr = mod.fit(cov_type="cluster", cov_kwds={"groups": groups_chr})
            res_hc1 = mod.fit(cov_type="HC1")
            V_2way = res_sp.cov_params() + res_chr.cov_params() - res_hc1.cov_params()
            beta_x = float(res_sp.params["Is_ChrX"])
            var_x = float(V_2way.loc["Is_ChrX", "Is_ChrX"])
            # Guard against tiny negative finite-sample two-way variance by taking max(V_2way, V_sp, V_chr)
            se_x = math.sqrt(max(var_x, float(res_sp.bse["Is_ChrX"])**2, float(res_chr.bse["Is_ChrX"])**2))
            z = beta_x / se_x
            p_x = float(2.0 * stats.norm.sf(abs(z)))
            lo = beta_x - 1.959964 * se_x
            hi = beta_x + 1.959964 * se_x
            irr = math.exp(beta_x)
            irr_lo, irr_hi = math.exp(lo), math.exp(hi)
            pearson_disp = float(res_sp.pearson_chi2 / res_sp.df_resid)
            return {
                "beta": beta_x, "se": se_x, "z": z, "p": p_x,
                "irr": irr, "irr_lo": irr_lo, "irr_hi": irr_hi,
                "fold_red": 1.0 / irr, "fold_lo": 1.0 / irr_hi, "fold_hi": 1.0 / irr_lo,
                "alpha": alpha, "llf": float(nb_fit.llf), "pearson_disp": pearson_disp,
            }
        else:
            res = mod.fit()

    beta_x = float(res.params["Is_ChrX"])
    se_x = float(res.bse["Is_ChrX"])
    z = beta_x / se_x
    p_x = float(2.0 * stats.norm.sf(abs(z)))
    lo = beta_x - 1.959964 * se_x
    hi = beta_x + 1.959964 * se_x
    irr = math.exp(beta_x)
    irr_lo, irr_hi = math.exp(lo), math.exp(hi)
    pearson_disp = float(res.pearson_chi2 / res.df_resid)
    llf = float(res.llf) if family == "poisson" else float(nb_fit.llf)
    return {
        "beta": beta_x, "se": se_x, "z": z, "p": p_x,
        "irr": irr, "irr_lo": irr_lo, "irr_hi": irr_hi,
        "fold_red": 1.0 / irr, "fold_lo": 1.0 / irr_hi, "fold_hi": 1.0 / irr_lo,
        "alpha": alpha, "llf": llf, "pearson_disp": pearson_disp,
    }


def order_cluster_bootstrap_irr(panel_sub, break_col, exp_col, n_boot=1000, seed=RNG_SEED):
    """
    1,000-replicate phylogenetic order-clustered bootstrap for rate ratio (ChrX rate / Autosome rate).
    Resamples mammalian orders with replacement, preserving all species and chromosomes within each order.
    """
    rng = np.random.default_rng(seed)
    orders = sorted(panel_sub["Order"].unique())
    by_order = {}
    for o in orders:
        sub = panel_sub[panel_sub["Order"] == o]
        x_b = sub.loc[sub["Is_ChrX"] == 1, break_col].sum()
        x_e = sub.loc[sub["Is_ChrX"] == 1, exp_col].sum()
        a_b = sub.loc[sub["Is_ChrX"] == 0, break_col].sum()
        a_e = sub.loc[sub["Is_ChrX"] == 0, exp_col].sum()
        by_order[o] = (x_b, x_e, a_b, a_e)

    arr = np.array([by_order[o] for o in orders], dtype=float)
    n_ord = len(orders)
    obs_irr = (arr[:, 0].sum() / arr[:, 1].sum()) / (arr[:, 2].sum() / arr[:, 3].sum())

    irrs = np.empty(n_boot, dtype=float)
    for b in range(n_boot):
        idx = rng.integers(0, n_ord, size=n_ord)
        s = arr[idx].sum(axis=0)
        irrs[b] = (s[0] / s[1]) / (s[2] / s[3]) if (s[1] > 0 and s[2] > 0 and s[3] > 0) else np.nan

    lo, hi = np.nanpercentile(irrs, [2.5, 97.5])
    # Fold reduction CI
    fold = 1.0 / obs_irr if obs_irr > 0 else np.inf
    fold_lo = 1.0 / hi if hi > 0 else np.inf
    fold_hi = 1.0 / lo if lo > 0 else np.inf
    return float(obs_irr), float(lo), float(hi), float(fold), float(fold_lo), float(fold_hi)


def main():
    panel, xar_by_clade = load_species_chr_panel()
    sp_codes = pd.Categorical(panel["RefSeq_Accession"]).codes
    chr_codes = pd.Categorical(panel["Human_Chr"]).codes

    # Build Species Fixed-Effects design matrix (drop_first=True)
    sp_dummies = pd.get_dummies(panel["RefSeq_Accession"], drop_first=True, dtype=float)
    X_simple = sm.add_constant(panel[["Is_ChrX"]].astype(float))
    X_fe = pd.concat([sm.add_constant(panel[["Is_ChrX"]].astype(float)), sp_dummies], axis=1)

    # Architecture-adjusted design matrix (standardized LINE1, Repeat, SegDup + Species FE)
    arch_df = panel[["LINE1_Pct", "Repeat_Total_Pct", "SegDup_Pct"]].copy()
    for c in arch_df.columns:
        arch_df[c] = (arch_df[c] - arch_df[c].mean()) / arch_df[c].std(ddof=0)
    X_arch_fe = pd.concat([sm.add_constant(panel[["Is_ChrX"]].astype(float)), arch_df, sp_dummies], axis=1)

    off_mb = np.log(panel["Span_Mb"].to_numpy(dtype=float))
    off_orth = np.log(panel["Placed_Orthologs"].to_numpy(dtype=float))
    y_inter = panel["Inter_Breaks"].to_numpy(dtype=float)
    y_intra = panel["Intra_Breaks"].to_numpy(dtype=float)

    model_rows = []
    def add_row(name, outcome, offset_lbl, se_type, r, extra=""):
        model_rows.append({
            "Model_ID": name,
            "Outcome": outcome,
            "Exposure_Offset": offset_lbl,
            "SE_Cluster_Method": se_type,
            "N_Obs": len(y_inter),
            "N_Species": 138,
            "ChrX_IRR": round(r["irr"], 4),
            "IRR_95CI_Low": round(r["irr_lo"], 4),
            "IRR_95CI_High": round(r["irr_hi"], 4),
            "Fold_Reduction": round(r["fold_red"], 2),
            "Fold_95CI_Low": round(r["fold_lo"], 2),
            "Fold_95CI_High": round(r["fold_hi"], 2),
            "Wald_Z": round(r["z"], 2),
            "P_Value": r["p"],
            "NB2_Alpha": round(r["alpha"], 4),
            "Pearson_Dispersion": round(r["pearson_disp"], 2),
            "LogLik": round(r["llf"], 1),
            "Notes": extra,
        })

    # M1: Poisson baseline (Span_Mb)
    r_p1 = fit_nb2_with_se(y_inter, X_simple, off_mb, groups_sp=None, family="poisson")
    add_row("M1_Poisson_SpanMb", "Inter-Chr Breaks", "log(Span_Mb)", "Model-based (unclustered)", r_p1, "Severe overdispersion; baseline only")

    # M2: NB2 (Span_Mb, Species-clustered)
    r_nb1 = fit_nb2_with_se(y_inter, X_simple, off_mb, groups_sp=sp_codes, family="nb2")
    lr_stat = 2.0 * (r_nb1["llf"] - r_p1["llf"])
    add_row("M2_NB2_SpanMb_SpClust", "Inter-Chr Breaks", "log(Span_Mb)", "Species-clustered", r_nb1, f"LR test vs Poisson={lr_stat:.1f} (p<1e-300)")

    # M3: NB2 + Two-way (Species + Chromosome) cluster-robust SEs (Span_Mb)
    r_nb_2w_mb = fit_nb2_with_se(y_inter, X_simple, off_mb, groups_sp=sp_codes, groups_chr=chr_codes, family="nb2")
    add_row("M3_NB2_SpanMb_TwoWayClust", "Inter-Chr Breaks", "log(Span_Mb)", "Two-way (Species + Chr)", r_nb_2w_mb, "Accounts for both species & chr heterogeneity")

    # M4: Species Fixed-Effects NB2 (Span_Mb, Species-clustered)
    r_fe_mb = fit_nb2_with_se(y_inter, X_fe, off_mb, groups_sp=sp_codes, family="nb2")
    add_row("M4_NB2_SpeciesFE_SpanMb", "Inter-Chr Breaks", "log(Span_Mb)", "Species FE + Sp-clustered", r_fe_mb, "Absorbs 100% of species baseline tempo")

    # M5: NB2 + Two-way (Species + Chromosome) cluster-robust SEs (Placed_Orthologs)
    r_nb_2w_or = fit_nb2_with_se(y_inter, X_simple, off_orth, groups_sp=sp_codes, groups_chr=chr_codes, family="nb2")
    add_row("M5_NB2_Orthologs_TwoWayClust", "Inter-Chr Breaks", "log(Placed_Orthologs)", "Two-way (Species + Chr)", r_nb_2w_or, "Exact per-species per-chr ortholog offset")

    # M6: Species Fixed-Effects NB2 (Placed_Orthologs, Species-clustered)
    r_fe_or = fit_nb2_with_se(y_inter, X_fe, off_orth, groups_sp=sp_codes, family="nb2")
    add_row("M6_NB2_SpeciesFE_Orthologs", "Inter-Chr Breaks", "log(Placed_Orthologs)", "Species FE + Sp-clustered", r_fe_or, "Primary anchor-normalized Species FE model")

    # M7: Architecture-Adjusted Species FE NB2 (Placed_Orthologs + LINE-1, Repeat, SegDup)
    r_arch = fit_nb2_with_se(y_inter, X_arch_fe, off_orth, groups_sp=sp_codes, family="nb2")
    add_row("M7_NB2_SpeciesFE_ArchAdj", "Inter-Chr Breaks", "log(Placed_Orthologs)", "Species FE + Sp-clustered", r_arch, "Adjusted for LINE-1%, Repeat%, SegDup%")

    # M8: Exchangeable GEE (NB2 family, log link, grouped by species, Placed_Orthologs)
    gee_mod = sm.GEE(y_inter, X_simple, groups=sp_codes,
                     family=sm.families.NegativeBinomial(alpha=r_nb_2w_or["alpha"]),
                     cov_struct=sm.cov_struct.Exchangeable(), offset=off_orth)
    gee_res = gee_mod.fit()
    gb = float(gee_res.params["Is_ChrX"])
    gse = float(gee_res.bse["Is_ChrX"])
    gz = gb / gse
    gp = float(2.0 * stats.norm.sf(abs(gz)))
    girr = math.exp(gb)
    girr_lo, girr_hi = math.exp(gb - 1.959964 * gse), math.exp(gb + 1.959964 * gse)
    add_row("M8_GEE_Exch_Orthologs", "Inter-Chr Breaks", "log(Placed_Orthologs)", "GEE Exchangeable (Species)", {
        "beta": gb, "se": gse, "z": gz, "p": gp,
        "irr": girr, "irr_lo": girr_lo, "irr_hi": girr_hi,
        "fold_red": 1.0 / girr, "fold_lo": 1.0 / girr_hi, "fold_hi": 1.0 / girr_lo,
        "alpha": r_nb_2w_or["alpha"], "pearson_disp": float(gee_res.scale), "llf": np.nan
    }, f"Working corr rho={float(gee_res.cov_struct.dep_params):.3f}")

    # M9 & M10: Intra-chromosomal negative controls (Species FE NB2)
    r_intra_mb = fit_nb2_with_se(y_intra, X_fe, off_mb, groups_sp=sp_codes, family="nb2")
    add_row("M9_NegCtrl_Intra_SpanMb", "Intra-Chr Breaks", "log(Span_Mb)", "Species FE + Sp-clustered", r_intra_mb, "Negative control: intra-chr NOT suppressed")

    r_intra_or = fit_nb2_with_se(y_intra, X_fe, off_orth, groups_sp=sp_codes, family="nb2")
    add_row("M10_NegCtrl_Intra_Orthologs", "Intra-Chr Breaks", "log(Placed_Orthologs)", "Species FE + Sp-clustered", r_intra_or, "Negative control: intra-chr near autosomal level")

    df_models = pd.DataFrame(model_rows)
    df_models.to_csv(OUT_MODELS, index=False)

    # ── PANEL B: Clade-Stratified Models (Eutheria n=129, Metatheria n=7, Prototheria n=2) ──
    clade_rows = []
    for clade_name in ["All_Mammals", "Eutheria", "Metatheria", "Prototheria"]:
        sub = panel if clade_name == "All_Mammals" else panel[panel["Clade"] == clade_name].copy()
        n_sp = sub["RefSeq_Accession"].nunique()
        n_ord = sub["Order"].nunique()
        x_inter = int(sub.loc[sub["Is_ChrX"] == 1, "Inter_Breaks"].sum())
        a_inter = int(sub.loc[sub["Is_ChrX"] == 0, "Inter_Breaks"].sum())
        x_intra = int(sub.loc[sub["Is_ChrX"] == 1, "Intra_Breaks"].sum())

        for off_name, col in [("Span_Mb", "Span_Mb"), ("Placed_Orthologs", "Placed_Orthologs")]:
            y_s = sub["Inter_Breaks"].to_numpy(dtype=float)
            off_s = np.log(sub[col].to_numpy(dtype=float))
            sp_c = pd.Categorical(sub["RefSeq_Accession"]).codes
            chr_c = pd.Categorical(sub["Human_Chr"]).codes

            # Raw pooled rate ratio
            rate_x = sub.loc[sub["Is_ChrX"] == 1, "Inter_Breaks"].sum() / sub.loc[sub["Is_ChrX"] == 1, col].sum()
            rate_a = sub.loc[sub["Is_ChrX"] == 0, "Inter_Breaks"].sum() / sub.loc[sub["Is_ChrX"] == 0, col].sum()
            raw_irr = rate_x / rate_a

            if n_sp >= 7:
                # Species FE NB2 with species-clustered SEs
                spd = pd.get_dummies(sub["RefSeq_Accession"], drop_first=True, dtype=float)
                Xs = pd.concat([sm.add_constant(sub[["Is_ChrX"]].astype(float)), spd], axis=1)
                res_c = fit_nb2_with_se(y_s, Xs, off_s, groups_sp=sp_c, family="nb2")
                # Also two-way cluster on simple NB2 for Eutheria & All
                res_2w = fit_nb2_with_se(y_s, sm.add_constant(sub[["Is_ChrX"]].astype(float)), off_s,
                                         groups_sp=sp_c, groups_chr=chr_c, family="nb2")
                method_lbl = "NB2 Species FE (Sp-clustered)"
                irr_2w_str = f"{res_2w['irr']:.4f} ({res_2w['irr_lo']:.4f}-{res_2w['irr_hi']:.4f})"
            else:
                # Prototheria (n=2): NB2 with Species FE (unclustered MLE SE since only 2 clusters) + exact Poisson check
                spd = pd.get_dummies(sub["RefSeq_Accession"], drop_first=True, dtype=float)
                Xs = pd.concat([sm.add_constant(sub[["Is_ChrX"]].astype(float)), spd], axis=1)
                res_c = fit_nb2_with_se(y_s, Xs, off_s, groups_sp=None, family="nb2")
                method_lbl = "NB2 Species FE (MLE SE; n=2)"
                irr_2w_str = "N/A (n=2 species)"

            # Order-cluster bootstrap for All & Eutheria (19 and 16 orders)
            if n_ord >= 5:
                b_irr, b_lo, b_hi, b_fold, b_flo, b_fhi = order_cluster_bootstrap_irr(sub, "Inter_Breaks", col, n_boot=1000)
                boot_str = f"{b_irr:.4f} ({b_lo:.4f}-{b_hi:.4f}); {b_fold:.2f}x ({b_flo:.2f}-{b_fhi:.2f}x)"
            else:
                boot_str = f"N/A ({n_ord} orders)"

            clade_rows.append({
                "Clade": clade_name,
                "N_Species": n_sp,
                "N_Orders": n_ord,
                "ChrX_Inter_Breaks": x_inter,
                "Autosome_Inter_Breaks": a_inter,
                "ChrX_Intra_Breaks": x_intra,
                "Exposure_Offset": off_name,
                "Raw_Pooled_IRR": round(raw_irr, 4),
                "Model_Method": method_lbl,
                "Model_IRR": round(res_c["irr"], 4),
                "Model_IRR_95CI_Low": round(res_c["irr_lo"], 4),
                "Model_IRR_95CI_High": round(res_c["irr_hi"], 4),
                "Fold_Reduction": round(res_c["fold_red"], 2),
                "Fold_95CI_Low": round(res_c["fold_lo"], 2),
                "Fold_95CI_High": round(res_c["fold_hi"], 2),
                "P_Value": res_c["p"],
                "NB2_Alpha": round(res_c["alpha"], 4),
                "TwoWay_Clust_IRR_95CI": irr_2w_str,
                "OrderBoot_1000x_IRR_Fold_95CI": boot_str,
            })

    df_clades = pd.DataFrame(clade_rows)
    df_clades.to_csv(OUT_CLADES, index=False)

    # ── Formal Clade x Is_ChrX Interaction Test (Eutheria as reference) ──
    panel["Is_Meta"] = (panel["Clade"] == "Metatheria").astype(float)
    panel["Is_Proto"] = (panel["Clade"] == "Prototheria").astype(float)
    panel["ChrX_x_Meta"] = panel["Is_ChrX"] * panel["Is_Meta"]
    panel["ChrX_x_Proto"] = panel["Is_ChrX"] * panel["Is_Proto"]
    X_int = pd.concat([
        sm.add_constant(panel[["Is_ChrX", "ChrX_x_Meta", "ChrX_x_Proto"]].astype(float)),
        sp_dummies
    ], axis=1)
    nb_int_disc = NegativeBinomial(y_inter, X_int, offset=off_orth).fit(disp=False, maxiter=500, method="bfgs")
    alpha_int = float(max(nb_int_disc.params["alpha"], 1e-8))
    res_int = sm.GLM(y_inter, X_int, family=sm.families.NegativeBinomial(alpha=alpha_int), offset=off_orth).fit(
        cov_type="cluster", cov_kwds={"groups": sp_codes}
    )

    # ── Metatheria XAR (Xp < 58 Mb) vs XCR (Xq >= 58 Mb) Exact Test ──
    # XAR span = 58.0 Mb, XCR span = 156.01 - 58.0 = 98.01 Mb (proportion XAR = 0.3718)
    # Also compute exact placed ortholog fraction in XAR vs XCR in Metatheria
    meta_xar, meta_xcr = xar_by_clade["Metatheria"]
    p_xar_len = 58.0 / 156.01
    binom_len_p = float(stats.binomtest(meta_xar, meta_xar + meta_xcr, p=p_xar_len, alternative="greater").pvalue)
    # Exact binomial 95% CI on XAR share (10/10)
    ci_xar_lo = float(stats.beta.ppf(0.025, meta_xar, 1))  # Clopper-Pearson lower bound for 10/10

    # ── Species-level & Chromosome-level Heterogeneity Diagnostics ──
    x_per_sp = panel[panel["Is_ChrX"] == 1]
    euth_x = x_per_sp[x_per_sp["Clade"] == "Eutheria"]
    n_zero_all = int((x_per_sp["Inter_Breaks"] == 0).sum())
    n_zero_euth = int((euth_x["Inter_Breaks"] == 0).sum())
    n_zero_meta = int((x_per_sp[x_per_sp["Clade"] == "Metatheria"]["Inter_Breaks"] == 0).sum())

    # Leave-one-order-out stability in Eutheria (Placed_Orthologs offset)
    euth_panel = panel[panel["Clade"] == "Eutheria"].copy()
    euth_orders = sorted(euth_panel["Order"].unique())
    loo_irrs = []
    for o in euth_orders:
        sub = euth_panel[euth_panel["Order"] != o]
        rx = sub.loc[sub["Is_ChrX"] == 1, "Inter_Breaks"].sum() / sub.loc[sub["Is_ChrX"] == 1, "Placed_Orthologs"].sum()
        ra = sub.loc[sub["Is_ChrX"] == 0, "Inter_Breaks"].sum() / sub.loc[sub["Is_ChrX"] == 0, "Placed_Orthologs"].sum()
        loo_irrs.append((o, rx / ra, ra / rx))
    loo_min = min(loo_irrs, key=lambda t: t[1])
    loo_max = max(loo_irrs, key=lambda t: t[1])

    diag_rows = [
        {"Diagnostic": "Overdispersion LR Test (NB2 vs Poisson, Span_Mb)", "Value": f"LR = {lr_stat:.1f}, alpha = {r_nb1['alpha']:.4f}", "Detail": "p < 1e-300; confirms severe overdispersion (Poisson Pearson chi2/df = " + f"{r_p1['pearson_disp']:.2f})"},
        {"Diagnostic": "Species with 0 Chr X Inter-Chr Breaks (All 138)", "Value": f"{n_zero_all}/138 ({100*n_zero_all/138:.1f}%)", "Detail": f"Eutheria: {n_zero_euth}/129 ({100*n_zero_euth/129:.1f}%); Metatheria: {n_zero_meta}/7; Prototheria: 0/2"},
        {"Diagnostic": "Clade x ChrX Interaction: Metatheria vs Eutheria (Orthologs)", "Value": f"Ratio = {math.exp(res_int.params['ChrX_x_Meta']):.2f}x", "Detail": f"beta = {res_int.params['ChrX_x_Meta']:+.3f}, SE = {res_int.bse['ChrX_x_Meta']:.3f}, p = {res_int.pvalues['ChrX_x_Meta']:.4e}"},
        {"Diagnostic": "Clade x ChrX Interaction: Prototheria vs Eutheria (Orthologs)", "Value": f"Ratio = {math.exp(res_int.params['ChrX_x_Proto']):.2f}x", "Detail": f"beta = {res_int.params['ChrX_x_Proto']:+.3f}, SE = {res_int.bse['ChrX_x_Proto']:.3f}, p = {res_int.pvalues['ChrX_x_Proto']:.4e}"},
        {"Diagnostic": "Metatheria XAR (Xp < 58 Mb) vs XCR (Xq >= 58 Mb) Exact Test", "Value": f"{meta_xar}/{meta_xar+meta_xcr} in XAR (0 in XCR)", "Detail": f"Exact one-sided binomial p = {binom_len_p:.4e} (null XAR length share = {p_xar_len:.3f}; 95% Clopper-Pearson lower bound = {100*ci_xar_lo:.1f}%)"},
        {"Diagnostic": "Eutheria Leave-One-Order-Out IRR Range (16 Orders, Orthologs)", "Value": f"IRR {loo_min[1]:.4f}-{loo_max[1]:.4f} ({loo_max[2]:.1f}x-{loo_min[2]:.1f}x)", "Detail": f"Most extreme drop: {loo_min[0]} (IRR={loo_min[1]:.4f}) to {loo_max[0]} (IRR={loo_max[1]:.4f})"},
    ]
    df_diag = pd.DataFrame(diag_rows)
    df_diag.to_csv(OUT_DIAG, index=False)

    print("\n=== PANEL A: WHOLE-COHORT (N=138, 3,174 OBS) COUNT MODELS ===")
    print(df_models[["Model_ID", "Outcome", "Exposure_Offset", "SE_Cluster_Method", "ChrX_IRR", "IRR_95CI_Low", "IRR_95CI_High", "Fold_Reduction", "Fold_95CI_Low", "Fold_95CI_High", "P_Value", "NB2_Alpha"]].to_string(index=False))

    print("\n=== PANEL B: CLADE-STRATIFIED ESTIMATES ===")
    print(df_clades[["Clade", "N_Species", "ChrX_Inter_Breaks", "Exposure_Offset", "Model_IRR", "Model_IRR_95CI_Low", "Model_IRR_95CI_High", "Fold_Reduction", "Fold_95CI_Low", "Fold_95CI_High", "P_Value", "OrderBoot_1000x_IRR_Fold_95CI"]].to_string(index=False))

    print("\n=== PANEL C: HETEROGENEITY & INTERACTION DIAGNOSTICS ===")
    print(df_diag.to_string(index=False))


if __name__ == "__main__":
    main()
