#!/usr/bin/env python3
"""
Critique #8: PGLS Tree Topology & Phylogenetic Posterior Uncertainty Audit
Evaluates Pagel's lambda PGLS across 300 genuine posterior trees from Upham et al. (2019):
  1. Node-Dated Completed Posterior (NDexp, 100 trees, 5,911 mammals)
  2. Tip-Dated Fossilized Birth-Death Completed Posterior (FBDasZhouEtAl, 100 trees, 5,911 mammals + 76 fossils)
  3. DNA-only Unconstrained-Topology Posterior (DNAonly_topoFree_NDexp, 100 trees, 4,098 mammals)
Includes:
  - Exact MCC verification against step7_pgls_results.csv
  - Pruned Robinson-Foulds (RF) topological distance & unique topology counts
  - Early-Eutherian backbone topology classification (Atlantogenata vs. Exafroplacentalia vs. Epitheria)
  - Backbone-stratified PGLS summaries
  - Rubin's Rules posterior-integrated slopes, SEs, 95% CIs, p-values, and Fraction of Variance from Phylogeny (FMI)
"""

import os
import re
import math
import numpy as np
import pandas as pd
from scipy import optimize, stats, linalg

OUT_DIR = "data"
MID_DIR = "intermediate"
POST_DIR = os.path.join(MID_DIR, "upham_posteriors")


# ---------------------------------------------------------------------------
# Fast exact iterative Newick parser + VCV + topology extractor
# ---------------------------------------------------------------------------
def parse_nexus_trees(filepath):
    """Parse NEXUS file with TRANSLATE block and return list of (tree_name, newick_str, translate_map)."""
    with open(filepath, "r", encoding="utf-8", errors="replace") as f:
        text = f.read()

    # Extract TRANSLATE block
    translate = {}
    m_tr = re.search(r'\bTRANSLATE\b(.*?);', text, re.S | re.I)
    if m_tr:
        block = m_tr.group(1)
        for line in block.split(","):
            parts = line.strip().split()
            if len(parts) >= 2:
                k = parts[0].strip().strip("'\"")
                v = parts[1].strip().strip("'\"")
                translate[k] = v

    # Extract TREE lines
    trees = []
    for m in re.finditer(r'^\s*TREE\s+(?:\*\s+)?(\S+)\s*=\s*(?:\[[^\]]*\]\s*)?(\([^;]+;)', text, re.M | re.I):
        trees.append((m.group(1), m.group(2).strip()))
    return trees, translate


def parse_newick_to_arrays(nwk_str, translate=None):
    """
    Fast iterative Newick parser.
    Returns:
      parents: list[int] (-1 for root)
      lengths: list[float]
      names: list[str]
      children: list[list[int]]
    """
    # Strip any bracket comments [...]
    if '[' in nwk_str:
        nwk_str = re.sub(r'\[[^\]]*\]', '', nwk_str)

    parents = [-1]
    lengths = [0.0]
    names = [""]
    children = [[]]
    cur = 0

    i = 0
    n = len(nwk_str)
    while i < n:
        ch = nwk_str[i]
        if ch == '(':
            # create child
            nid = len(parents)
            parents.append(cur)
            lengths.append(0.0)
            names.append("")
            children.append([])
            children[cur].append(nid)
            cur = nid
            i += 1
        elif ch == ',':
            # sibling of cur
            p = parents[cur]
            nid = len(parents)
            parents.append(p)
            lengths.append(0.0)
            names.append("")
            children.append([])
            children[p].append(nid)
            cur = nid
            i += 1
        elif ch == ')':
            cur = parents[cur]
            i += 1
        elif ch == ':':
            i += 1
            j = i
            while j < n and nwk_str[j] not in ',); \t\r\n':
                j += 1
            val = nwk_str[i:j]
            if val:
                lengths[cur] = float(val)
            i = j
        elif ch == ';':
            break
        elif ch in ' \t\r\n':
            i += 1
        else:
            j = i
            while j < n and nwk_str[j] not in ',():; \t\r\n':
                j += 1
            tok = nwk_str[i:j].strip("'\"")
            if translate and tok in translate:
                tok = translate[tok]
            names[cur] = tok
            i = j
    return parents, lengths, names, children


def extract_target_vcv_and_bipartitions(parents, lengths, names, target_tip_map):
    """
    Given parsed tree arrays and dict {species_key: tip_label_prefix_or_exact},
    returns:
      matched_species: list[str]
      vcv: np.ndarray (k x k) root-to-MRCA shared branch length matrix
      root_heights: np.ndarray (k,)
      bipartitions: set[frozenset[str]] of non-trivial rooted clades among matched_species
      div_from_human: dict[str, float] (if Homo sapiens in matched_species)
    """
    # Map tip label -> node_id
    # Upham tip labels look like Genus_species_FAMILY_ORDER
    tip_to_node = {}
    prefix_to_node = {}
    for nid, nm in enumerate(names):
        if nm:
            tip_to_node[nm] = nid
            parts = nm.split("_")
            if len(parts) >= 2:
                pref = f"{parts[0]}_{parts[1]}"
                prefix_to_node[pref] = nid

    matched_sp = []
    matched_nodes = []
    for sp, ulabel in target_tip_map.items():
        nid = tip_to_node.get(ulabel)
        if nid is None:
            # Try Genus_species prefix
            parts = ulabel.replace(" ", "_").split("_")
            if len(parts) >= 2:
                nid = prefix_to_node.get(f"{parts[0]}_{parts[1]}")
        if nid is not None:
            matched_sp.append(sp)
            matched_nodes.append(nid)

    k = len(matched_sp)
    # Compute root-to-node depth for ancestors of matched_nodes
    depth = {}
    ancestors = []
    for nid in matched_nodes:
        chain = []
        u = nid
        while u != -1:
            chain.append(u)
            u = parents[u]
        chain.reverse()  # root -> ... -> tip
        d = 0.0
        for idx, node in enumerate(chain):
            if idx > 0:
                d += lengths[node]
            if node not in depth:
                depth[node] = d
        ancestors.append(chain)

    root_heights = np.array([depth[nid] for nid in matched_nodes], dtype=float)

    # Compute VCV matrix via deepest common ancestor along root->tip chains
    vcv = np.zeros((k, k), dtype=float)
    for i in range(k):
        vcv[i, i] = root_heights[i]
        ci = ancestors[i]
        li = len(ci)
        for j in range(i + 1, k):
            cj = ancestors[j]
            lj = len(cj)
            m = min(li, lj)
            lca = ci[0]
            for idx in range(1, m):
                if ci[idx] == cj[idx]:
                    lca = ci[idx]
                else:
                    break
            val = depth[lca]
            vcv[i, j] = val
            vcv[j, i] = val

    # Compute rooted clades (induced bipartitions on matched_sp)
    node_leaves = {}
    for sp, chain in zip(matched_sp, ancestors):
        for node in chain:
            node_leaves.setdefault(node, []).append(sp)

    clades = set()
    for node, lvs in node_leaves.items():
        if 1 < len(lvs) < k:
            clades.add(frozenset(lvs))

    # Divergence from Homo sapiens
    div_from_human = {}
    if "Homo sapiens" in matched_sp:
        h_idx = matched_sp.index("Homo sapiens")
        h_ht = root_heights[h_idx]
        for i, sp in enumerate(matched_sp):
            div_from_human[sp] = max(0.0, 0.5 * (h_ht + root_heights[i]) - vcv[h_idx, i])

    return matched_sp, vcv, root_heights, clades, div_from_human


def classify_eutherian_backbone(clades, sp_to_clade_group, sp_to_order):
    """
    Classify early-Eutherian backbone topology on the pruned tree:
      - Afrotheria: orders Proboscidea, Sirenia, Hyracoidea, Tubulidentata, Macroscelidea, Afrosoricida
      - Xenarthra: orders Cingulata, Pilosa
      - Boreoeutheria: all other Eutheria
    Also classify Scandentia (Tupaia chinensis) placement within Euarchontoglires.
    """
    afro_orders = {"Proboscidea", "Sirenia", "Hyracoidea", "Tubulidentata", "Macroscelidea", "Afrosoricida"}
    xen_orders = {"Cingulata", "Pilosa"}

    euth_sp = {sp for sp, cg in sp_to_clade_group.items() if cg == "Eutheria"}
    afro = {sp for sp in euth_sp if sp_to_order.get(sp) in afro_orders}
    xen = {sp for sp in euth_sp if sp_to_order.get(sp) in xen_orders}
    boreo = euth_sp - afro - xen

    # Check exact clades among Eutheria (intersect each clade with euth_sp)
    euth_clades = {c & euth_sp for c in clades if len(c & euth_sp) > 1}
    has_atlanto = (afro | xen) in euth_clades
    has_exafro = (xen | boreo) in euth_clades
    has_epitheria = (afro | boreo) in euth_clades

    if has_atlanto:
        rooting = "Atlantogenata"
    elif has_exafro:
        rooting = "Exafroplacentalia"
    elif has_epitheria:
        rooting = "Epitheria"
    else:
        rooting = "Other"

    # Scandentia placement: check if Scandentia + Primates (+ Dermoptera) vs Scandentia + Glires
    scand = {sp for sp in euth_sp if sp_to_order.get(sp) == "Scandentia"}
    prim = {sp for sp in euth_sp if sp_to_order.get(sp) == "Primates"}
    glires = {sp for sp in euth_sp if sp_to_order.get(sp) in {"Rodentia", "Lagomorpha"}}
    if scand and prim and glires:
        if (scand | prim) in euth_clades:
            scand_pos = "Euarchonta (Scandentia+Primates)"
        elif (scand | glires) in euth_clades:
            scand_pos = "Scandentia+Glires"
        elif (prim | glires) in euth_clades:
            scand_pos = "Scandentia_basal_Euarchontoglires"
        else:
            scand_pos = "Other"
    else:
        scand_pos = "NA"

    return rooting, scand_pos


# ---------------------------------------------------------------------------
# Exact ML Pagel's lambda PGLS (identical to step7_pgls_results.csv)
# ---------------------------------------------------------------------------
def fit_pgls_lambda(y, X, V_raw):
    """
    Exact ML Pagel's lambda PGLS using Cholesky decomposition.
    Returns dict with lambda, beta, se, t, p, r2, loglik.
    """
    n, p_dim = X.shape
    # Normalize V to unit max diagonal for numerical stability (invariant to scale)
    scale = np.max(np.diag(V_raw))
    V = V_raw / scale
    diag_V = np.diag(V).copy()

    def neg_loglik(lam):
        C = lam * V
        np.fill_diagonal(C, diag_V)
        try:
            L = linalg.cholesky(C, lower=True)
        except linalg.LinAlgError:
            return 1e12
        # Solve L^{-1} X and L^{-1} y
        WX = linalg.solve_triangular(L, X, lower=True)
        Wy = linalg.solve_triangular(L, y, lower=True)
        beta, _, _, _ = linalg.lstsq(WX, Wy)
        resid = Wy - WX @ beta
        s2 = float(np.dot(resid, resid)) / n
        if s2 <= 0:
            return 1e12
        logdet = 2.0 * float(np.sum(np.log(np.diag(L))))
        return 0.5 * (n * math.log(2.0 * math.pi * s2) + logdet + n)

    res = optimize.minimize_scalar(neg_loglik, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-6})
    best_lam = float(res.x)
    best_nll = float(res.fun)
    # Check boundaries explicitly
    for b_lam in (0.0, 1.0):
        val = neg_loglik(b_lam)
        if val < best_nll:
            best_nll = val
            best_lam = b_lam

    # Final GLS at best_lam
    C = best_lam * V
    np.fill_diagonal(C, diag_V)
    L = linalg.cholesky(C, lower=True)
    WX = linalg.solve_triangular(L, X, lower=True)
    Wy = linalg.solve_triangular(L, y, lower=True)
    XtVinvX = WX.T @ WX
    beta = linalg.solve(XtVinvX, WX.T @ Wy)
    resid = Wy - WX @ beta
    df = n - p_dim
    s2_unbiased = float(np.dot(resid, resid)) / df
    cov_beta = s2_unbiased * linalg.inv(XtVinvX)
    se = np.sqrt(np.diag(cov_beta))
    t_vals = beta / se
    p_vals = 2.0 * stats.t.sf(np.abs(t_vals), df=df)

    # GLS R^2 (intercept-only null at same C)
    W1 = linalg.solve_triangular(L, np.ones((n, 1)), lower=True)
    b0 = float((W1.T @ Wy) / (W1.T @ W1))
    r0 = Wy - W1[:, 0] * b0
    r2 = 1.0 - float(np.dot(resid, resid)) / float(np.dot(r0, r0))

    return {
        "lambda": best_lam,
        "beta": beta,
        "se": se,
        "t": t_vals,
        "p": p_vals,
        "df": df,
        "r2": r2,
        "loglik": -best_nll,
    }


def rubins_rules(betas, ses, df_complete):
    """
    Combine M posterior tree estimates via Rubin's Rules (Barnard-Rubin small-sample df).
    """
    betas = np.asarray(betas, dtype=float)
    ses = np.asarray(ses, dtype=float)
    M = len(betas)
    q_bar = float(np.mean(betas))
    W = float(np.mean(ses ** 2))
    B = float(np.var(betas, ddof=1)) if M > 1 else 0.0
    T = W + (1.0 + 1.0 / M) * B
    se_tot = math.sqrt(T)
    fmi = ((1.0 + 1.0 / M) * B) / T if T > 0 else 0.0

    # Barnard-Rubin adjusted df
    if B > 1e-18 and M > 1:
        r_ratio = ((1.0 + 1.0 / M) * B) / max(W, 1e-18)
        df_old = (M - 1.0) * ((1.0 + 1.0 / r_ratio) ** 2)
        lam_br = fmi
        df_obs = ((df_complete + 1.0) / (df_complete + 3.0)) * df_complete * (1.0 - lam_br)
        df_adj = (df_old * df_obs) / (df_old + df_obs)
    else:
        df_adj = float(df_complete)

    t_stat = q_bar / se_tot if se_tot > 0 else 0.0
    p_rubin = float(2.0 * stats.t.sf(abs(t_stat), df=df_adj))
    t_crit = float(stats.t.ppf(0.975, df=df_adj))
    ci_lo = q_bar - t_crit * se_tot
    ci_hi = q_bar + t_crit * se_tot
    return {
        "beta_rubin": q_bar,
        "se_within": math.sqrt(W),
        "sd_between": math.sqrt(B),
        "se_rubin": se_tot,
        "ci_low": ci_lo,
        "ci_high": ci_hi,
        "df_rubin": df_adj,
        "t_rubin": t_stat,
        "p_rubin": p_rubin,
        "fmi_pct": 100.0 * fmi,
    }


def main():
    # 1. Load master data
    df_qc = pd.read_csv(os.path.join(OUT_DIR, "species_master_table_qc.csv"))
    df_div = pd.read_csv(os.path.join(OUT_DIR, "step2_divergence_times_myr.csv"))
    df_met = pd.read_csv(os.path.join(OUT_DIR, "step5_rearrangement_metrics.csv"))
    df_anc = pd.read_csv(os.path.join(OUT_DIR, "step7c2_signed_ancestral_species_metrics.csv"))
    df_pgls_ref = pd.read_csv(os.path.join(OUT_DIR, "step7_pgls_results.csv"))

    # Merge master dataset
    df = df_met.merge(
        df_qc[["Species", "Contig_N50_Mb", "Pass_Assembly_QC"]],
        on="Species",
        how="left",
    ).merge(
        df_div[["Species", "Upham2019_Tip_Matched", "Terminal_Branch_Length_Myr"]],
        on="Species",
        how="left",
    ).merge(
        df_anc[["Species", "LinearCAR_AncEuth_Macro", "LinearCAR_Term_Macro"]],
        on="Species",
        how="left",
    )

    # Full 140-species tip map (including Homo sapiens for divergence-time calculation)
    target_tip_map = dict(zip(df_div["Species"], df_div["Upham2019_Tip_Matched"]))
    sp_to_clade = dict(zip(df_qc["Species"], df_qc["Clade_Group"]))
    sp_to_order = dict(zip(df_qc["Species"], df_qc["Order"]))

    # 2. Verify exact match on MCC tree first!
    print("=== STEP 1: Verifying exact Pagel's lambda PGLS on Upham MCC tree ===")
    mcc_path = os.path.join(OUT_DIR, "upham2019_mcc.tre")
    mcc_trees, mcc_tr = parse_nexus_trees(mcc_path)
    assert len(mcc_trees) >= 1, "No MCC tree found"
    p_mcc, l_mcc, n_mcc, _ = parse_newick_to_arrays(mcc_trees[0][1], mcc_tr)
    sp_mcc, vcv_mcc, ht_mcc, clades_mcc, div_mcc = extract_target_vcv_and_bipartitions(
        p_mcc, l_mcc, n_mcc, target_tip_map
    )
    print(f"MCC matched tips: {len(sp_mcc)}/140 | root height mean: {np.mean(ht_mcc):.3f} Myr")
    mcc_rooting, mcc_scand = classify_eutherian_backbone(clades_mcc, sp_to_clade, sp_to_order)
    print(f"MCC backbone: {mcc_rooting} | Scandentia: {mcc_scand}")

    # Verify primary Eutheria (n=126) dDCJ and BRR against step7_pgls_results.csv
    df_euth = df[df["Primary_Eutherian_Cohort"] == True].copy().reset_index(drop=True)
    sp_idx_mcc = {s: i for i, s in enumerate(sp_mcc)}
    idx_e = [sp_idx_mcc[s] for s in df_euth["Species"]]
    V_e = vcv_mcc[np.ix_(idx_e, idx_e)]

    X_life = np.column_stack([
        np.ones(len(df_euth)),
        np.log10(df_euth["AnAge_Max_Longevity_Yrs"].values),
        np.log10(df_euth["AnAge_Adult_Weight_g"].values),
        np.log10(df_euth["Divergence_From_Human_Myr"].values),
        np.log10(df_euth["Contig_N50_Mb"].values),
    ])
    res_dcj = fit_pgls_lambda(np.log10(df_euth["dDCJ_k5"].values), X_life, V_e)
    res_brr = fit_pgls_lambda(df_euth["BRR_k5"].values, X_life, V_e)

    ref_dcj = df_pgls_ref.iloc[0]
    ref_brr = df_pgls_ref.iloc[1]
    print(f"MCC Check dDCJ: beta={res_dcj['beta'][1]:.6f} (ref {ref_dcj['PGLS_beta']:.4f}), p={res_dcj['p'][1]:.6f} (ref {ref_dcj['PGLS_p']:.4f}), lam={res_dcj['lambda']:.4f}")
    print(f"MCC Check BRR : beta={res_brr['beta'][1]:.6f} (ref {ref_brr['PGLS_beta']:.4f}), p={res_brr['p'][1]:.6f} (ref {ref_brr['PGLS_p']:.4f}), lam={res_brr['lambda']:.4f}")
    assert abs(res_dcj["beta"][1] - ref_dcj["PGLS_beta"]) < 0.0005, "dDCJ MCC mismatch!"
    assert abs(res_brr["beta"][1] - ref_brr["PGLS_beta"]) < 0.0005, "BRR MCC mismatch!"
    print("EXACT MCC VERIFICATION PASSED!")

    # Define 11 PGLS models to run on every posterior tree
    # Each model spec: (model_id, cohort, outcome_label, predictor_label, use_tree_div)
    MODEL_SPECS = [
        ("M1_Euth_dDCJ_Life", "Primary_Eutheria", "log10(dDCJ_k5)", "log10(Life)", True),
        ("M2_Euth_BRR_Life", "Primary_Eutheria", "BRR_k5", "log10(Life)", True),
        ("M3_Euth_dDCJ_LQ", "Primary_Eutheria", "log10(dDCJ_k5)", "log10(LQ)", True),
        ("M4_Euth_BRR_LQ", "Primary_Eutheria", "BRR_k5", "log10(LQ)", True),
        ("M5_Euth_Tempo_Life", "Primary_Eutheria", "log10(dDCJ_k5/Div)", "log10(Life)", True),
        ("M6_Euth_dDCJ_NoDiv", "Primary_Eutheria", "log10(dDCJ_k5)", "log10(Life)", False),
        ("M7_Euth_AncPlac_Life", "Primary_Eutheria", "log10(SignedCAR_Euth)", "log10(Life)", False),
        ("M8_Euth_TermBr_Life", "Primary_Eutheria", "log1p(SignedCAR_Term)", "log10(Life)", False),
        ("M9_AllMam_dDCJ_Life", "All_Mammalia", "log10(dDCJ_k5)", "log10(Life)", True),
        ("M10_Rodentia_dDCJ_Life", "Rodentia", "log10(dDCJ_k5)", "log10(Life)", False),
        ("M11_Rodentia_BRR_Life", "Rodentia", "BRR_k5", "log10(Life)", False),
    ]

    def run_all_models_on_tree(sp_list, vcv_mat, div_map):
        sp_to_i = {s: i for i, s in enumerate(sp_list)}
        out = {}
        for mid, coh, outcome, pred, use_div in MODEL_SPECS:
            if coh == "Primary_Eutheria":
                sub = df[(df["Primary_Eutherian_Cohort"] == True) & (df["Species"].isin(sp_to_i))].copy()
            elif coh == "All_Mammalia":
                sub = df[df["Species"].isin(sp_to_i)].copy()
            elif coh == "Rodentia":
                sub = df[(df["Primary_Eutherian_Cohort"] == True) & (df["Order"] == "Rodentia") & (df["Species"].isin(sp_to_i))].copy()
            sub = sub.reset_index(drop=True)
            idx = [sp_to_i[s] for s in sub["Species"]]
            V = vcv_mat[np.ix_(idx, idx)]

            # Tree-specific divergence from human
            divs = np.array([max(0.1, div_map.get(s, sub.loc[k, "Divergence_From_Human_Myr"])) for k, s in enumerate(sub["Species"])])

            if outcome == "log10(dDCJ_k5)":
                y = np.log10(sub["dDCJ_k5"].values)
            elif outcome == "BRR_k5":
                y = sub["BRR_k5"].values
            elif outcome == "log10(dDCJ_k5/Div)":
                y = np.log10(sub["dDCJ_k5"].values / divs)
            elif outcome == "log10(SignedCAR_Euth)":
                y = np.log10(sub["LinearCAR_AncEuth_Macro"].values)
            elif outcome == "log1p(SignedCAR_Term)":
                y = np.log1p(sub["LinearCAR_Term_Macro"].values)

            if coh == "Rodentia":
                X = np.column_stack([
                    np.ones(len(sub)),
                    np.log10(sub["AnAge_Max_Longevity_Yrs"].values),
                ])
            elif pred == "log10(Life)" and use_div and outcome != "log10(dDCJ_k5/Div)":
                X = np.column_stack([
                    np.ones(len(sub)),
                    np.log10(sub["AnAge_Max_Longevity_Yrs"].values),
                    np.log10(sub["AnAge_Adult_Weight_g"].values),
                    np.log10(divs),
                    np.log10(sub["Contig_N50_Mb"].values),
                ])
            elif pred == "log10(LQ)":
                X = np.column_stack([
                    np.ones(len(sub)),
                    np.log10(sub["Longevity_Quotient_LQ"].values),
                    np.log10(divs),
                    np.log10(sub["Contig_N50_Mb"].values),
                ])
            else:
                # No-Div, Tempo, Ancestral, Terminal
                X = np.column_stack([
                    np.ones(len(sub)),
                    np.log10(sub["AnAge_Max_Longevity_Yrs"].values),
                    np.log10(sub["AnAge_Adult_Weight_g"].values),
                    np.log10(sub["Contig_N50_Mb"].values),
                ])

            res = fit_pgls_lambda(y, X, V)
            out[mid] = {
                "n": len(sub),
                "df": res["df"],
                "lambda": res["lambda"],
                "beta": float(res["beta"][1]),
                "se": float(res["se"][1]),
                "p": float(res["p"][1]),
                "r2": float(res["r2"]),
            }
        return out

    # 3. Process all three Upham et al. (2019) posterior tree distributions (300 trees total)
    POSTERIOR_SETS = [
        ("NDexp_Completed_100", "Node-Dated Completed (5,911sp)", "MamPhy_fullPosterior_BDvr_Completed_5911sp_topoCons_NDexp_v2_sample100_nexus.trees"),
        ("FBD_Completed_100", "Tip-Dated FBD Zhou Backbone (5,911sp)", "MamPhy_fullPosterior_BDvr_Completed_5911sp_topoCons_FBDasZhouEtAl_v2_sample100_nexus.trees"),
        ("DNAonly_topoFree_100", "DNA-Only Unconstrained Topology (4,098sp)", "MamPhy_fullPosterior_BDvr_DNAonly_4098sp_topoFree_NDexp_v2_sample100_nexus.trees"),
    ]

    all_tree_rows = []
    topo_summary_rows = []
    model_summary_rows = []
    backbone_strat_rows = []

    for set_id, set_label, fname in POSTERIOR_SETS:
        fpath = os.path.join(POST_DIR, fname)
        trees, tr = parse_nexus_trees(fpath)
        print(f"\n=== Processing {set_id}: {len(trees)} trees ===")

        clade_sets = []
        rootings = []
        scand_positions = []
        rf_vs_mcc = []
        matched_counts = []
        per_model_results = {m[0]: [] for m in MODEL_SPECS}
        per_tree_rooting = []

        for t_idx, (tname, nwk) in enumerate(trees, 1):
            pa, le, nm, _ = parse_newick_to_arrays(nwk, tr)
            sp_l, vcv_l, ht_l, cl_l, div_l = extract_target_vcv_and_bipartitions(pa, le, nm, target_tip_map)
            rooting, scand_pos = classify_eutherian_backbone(cl_l, sp_to_clade, sp_to_order)
            rootings.append(rooting)
            scand_positions.append(scand_pos)
            per_tree_rooting.append(rooting)
            matched_counts.append(len(sp_l))

            # Restrict MCC clades to common species for exact RF distance
            common_sp = set(sp_l)
            cl_common = {c & common_sp for c in cl_l if 1 < len(c & common_sp) < len(common_sp)}
            mcc_common = {c & common_sp for c in clades_mcc if 1 < len(c & common_sp) < len(common_sp)}
            clade_sets.append(frozenset(cl_common))
            max_rf = 2 * (len(common_sp) - 2)
            rf_dist = len(cl_common ^ mcc_common) / max_rf if max_rf > 0 else 0.0
            rf_vs_mcc.append(rf_dist)

            m_res = run_all_models_on_tree(sp_l, vcv_l, div_l)
            for mid, d in m_res.items():
                d_full = dict(d)
                d_full["tree_idx"] = t_idx
                d_full["rooting"] = rooting
                per_model_results[mid].append(d_full)

            all_tree_rows.append({
                "Posterior_Set": set_id,
                "Tree_Index": t_idx,
                "Matched_Species": len(sp_l),
                "Root_Height_Myr": round(float(np.mean(ht_l)), 3),
                "Eutheria_Backbone": rooting,
                "Scandentia_Position": scand_pos,
                "Norm_RF_vs_MCC": round(rf_dist, 4),
                "M1_dDCJ_Beta": round(m_res["M1_Euth_dDCJ_Life"]["beta"], 5),
                "M1_dDCJ_p": round(m_res["M1_Euth_dDCJ_Life"]["p"], 5),
                "M1_dDCJ_Lam": round(m_res["M1_Euth_dDCJ_Life"]["lambda"], 4),
                "M2_BRR_Beta": round(m_res["M2_Euth_BRR_Life"]["beta"], 5),
                "M2_BRR_p": round(m_res["M2_Euth_BRR_Life"]["p"], 5),
                "M2_BRR_Lam": round(m_res["M2_Euth_BRR_Life"]["lambda"], 4),
                "M10_Rod_dDCJ_Beta": round(m_res["M10_Rodentia_dDCJ_Life"]["beta"], 5),
                "M10_Rod_dDCJ_p": round(m_res["M10_Rodentia_dDCJ_Life"]["p"], 5),
            })

        # Pairwise normalized RF among the 100 trees
        n_t = len(clade_sets)
        unique_topos = len(set(clade_sets))
        pw_rfs = []
        max_rf_set = 2 * (matched_counts[0] - 2)
        for i in range(n_t):
            for j in range(i + 1, n_t):
                pw_rfs.append(len(clade_sets[i] ^ clade_sets[j]) / max_rf_set)

        r_counts = pd.Series(rootings).value_counts().to_dict()
        s_counts = pd.Series(scand_positions).value_counts().to_dict()
        print(f"  Matched species: {min(matched_counts)}-{max(matched_counts)} | Unique pruned topologies: {unique_topos}/{n_t}")
        print(f"  Norm RF vs MCC: median={np.median(rf_vs_mcc):.4f} (range {np.min(rf_vs_mcc):.4f}-{np.max(rf_vs_mcc):.4f}) | Pairwise RF median={np.median(pw_rfs):.4f}")
        print(f"  Early-Eutherian backbone: {r_counts}")
        print(f"  Scandentia placement: {s_counts}")

        topo_summary_rows.append({
            "Posterior_Set": set_id,
            "Description": set_label,
            "N_Trees": n_t,
            "Matched_Species_Total": int(np.median(matched_counts)),
            "Matched_Primary_Eutheria": per_model_results["M1_Euth_dDCJ_Life"][0]["n"],
            "Unique_Pruned_Topologies": unique_topos,
            "Median_Norm_RF_vs_MCC": round(float(np.median(rf_vs_mcc)), 4),
            "Range_Norm_RF_vs_MCC": f"{np.min(rf_vs_mcc):.4f}–{np.max(rf_vs_mcc):.4f}",
            "Median_Pairwise_Norm_RF": round(float(np.median(pw_rfs)), 4),
            "N_Atlantogenata": int(r_counts.get("Atlantogenata", 0)),
            "N_Exafroplacentalia": int(r_counts.get("Exafroplacentalia", 0)),
            "N_Epitheria": int(r_counts.get("Epitheria", 0)),
            "N_Other_Backbone": int(r_counts.get("Other", 0)),
            "N_Euarchonta_ScandPrim": int(s_counts.get("Euarchonta (Scandentia+Primates)", 0)),
            "N_Scand_Basal_EG": int(s_counts.get("Scandentia_basal_Euarchontoglires", 0)),
        })

        # Summarize each model via Rubin's Rules + across-tree distributions
        for mid, coh, outcome, pred, _ in MODEL_SPECS:
            recs = per_model_results[mid]
            betas = np.array([r["beta"] for r in recs])
            ses = np.array([r["se"] for r in recs])
            ps = np.array([r["p"] for r in recs])
            lams = np.array([r["lambda"] for r in recs])
            df_c = recs[0]["df"]
            n_sp = recs[0]["n"]
            rub = rubins_rules(betas, ses, df_c)
            n_sig = int(np.sum(ps < 0.05))
            row = {
                "Posterior_Set": set_id,
                "Model_ID": mid,
                "Cohort": coh,
                "Outcome": outcome,
                "Predictor": pred,
                "n_Species": n_sp,
                "N_Trees": len(recs),
                "Median_Lambda": round(float(np.median(lams)), 4),
                "Min_Lambda": round(float(np.min(lams)), 4),
                "Rubin_Beta": round(rub["beta_rubin"], 5),
                "Rubin_SE": round(rub["se_rubin"], 5),
                "Rubin_CI_Low": round(rub["ci_low"], 5),
                "Rubin_CI_High": round(rub["ci_high"], 5),
                "Rubin_p": round(rub["p_rubin"], 5),
                "Between_Tree_SD": round(rub["sd_between"], 5),
                "Phylo_Variance_FMI_Pct": round(rub["fmi_pct"], 2),
                "Beta_95_Post_Low": round(float(np.percentile(betas, 2.5)), 5),
                "Beta_95_Post_High": round(float(np.percentile(betas, 97.5)), 5),
                "Median_p": round(float(np.median(ps)), 5),
                "Min_p": round(float(np.min(ps)), 5),
                "Max_p": round(float(np.max(ps)), 5),
                "N_Trees_p_lt_005": n_sig,
                "Pct_Trees_p_lt_005": round(100.0 * n_sig / len(recs), 1),
            }
            model_summary_rows.append(row)
            if mid in ("M1_Euth_dDCJ_Life", "M2_Euth_BRR_Life", "M3_Euth_dDCJ_LQ", "M4_Euth_BRR_LQ", "M10_Rodentia_dDCJ_Life"):
                print(f"  {mid:24s} | n={n_sp:3d} | Rubin β={rub['beta_rubin']:+.4f} (95% CI {rub['ci_low']:+.4f} to {rub['ci_high']:+.4f}), p={rub['p_rubin']:.4f} | FMI={rub['fmi_pct']:.1f}% | sig={n_sig}/100 (p={np.min(ps):.4f}–{np.max(ps):.4f}) | med λ={np.median(lams):.3f}")

        # Stratified by Early-Eutherian Backbone Topology for primary dDCJ & BRR
        for mid in ("M1_Euth_dDCJ_Life", "M2_Euth_BRR_Life", "M3_Euth_dDCJ_LQ", "M4_Euth_BRR_LQ"):
            recs = per_model_results[mid]
            for bk in sorted(set(r["rooting"] for r in recs)):
                sub_r = [r for r in recs if r["rooting"] == bk]
                if len(sub_r) < 2:
                    continue
                betas = np.array([r["beta"] for r in sub_r])
                ses = np.array([r["se"] for r in sub_r])
                ps = np.array([r["p"] for r in sub_r])
                lams = np.array([r["lambda"] for r in sub_r])
                rub = rubins_rules(betas, ses, sub_r[0]["df"])
                backbone_strat_rows.append({
                    "Posterior_Set": set_id,
                    "Model_ID": mid,
                    "Early_Eutherian_Backbone": bk,
                    "N_Trees": len(sub_r),
                    "Median_Lambda": round(float(np.median(lams)), 4),
                    "Rubin_Beta": round(rub["beta_rubin"], 5),
                    "Rubin_SE": round(rub["se_rubin"], 5),
                    "Rubin_CI_Low": round(rub["ci_low"], 5),
                    "Rubin_CI_High": round(rub["ci_high"], 5),
                    "Rubin_p": round(rub["p_rubin"], 5),
                    "Min_p": round(float(np.min(ps)), 5),
                    "Max_p": round(float(np.max(ps)), 5),
                    "N_Trees_p_lt_005": int(np.sum(ps < 0.05)),
                })

    # Save CSVs
    df_topo = pd.DataFrame(topo_summary_rows)
    df_mod = pd.DataFrame(model_summary_rows)
    df_bk = pd.DataFrame(backbone_strat_rows)
    df_all = pd.DataFrame(all_tree_rows)

    df_topo.to_csv(os.path.join(OUT_DIR, "step7f_posterior_topology_diversity.csv"), index=False)
    df_mod.to_csv(os.path.join(OUT_DIR, "step7f_posterior_pgls_rubin_summary.csv"), index=False)
    df_bk.to_csv(os.path.join(OUT_DIR, "step7f_posterior_backbone_stratified.csv"), index=False)
    df_all.to_csv(os.path.join(MID_DIR, "step7f_all_300_posterior_trees_detail.csv"), index=False)

    print("\n=== FULL SUMMARY SAVED ===")
    print("\n--- Panel A: Topological Diversity ---")
    print(df_topo.to_string(index=False))
    print("\n--- Panel B: All 33 Model-by-Posterior-Set Summaries (Sig Trees) ---")
    print(df_mod[["Posterior_Set", "Model_ID", "n_Species", "Median_Lambda", "Rubin_Beta", "Rubin_CI_Low", "Rubin_CI_High", "Rubin_p", "Phylo_Variance_FMI_Pct", "N_Trees_p_lt_005", "Min_p"]].to_string(index=False))
    print("\n--- Panel C: Early-Eutherian Backbone Stratification ---")
    print(df_bk.to_string(index=False))


if __name__ == "__main__":
    main()
