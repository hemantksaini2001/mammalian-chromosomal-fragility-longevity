import json
import time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats, optimize

OUT = Path("data")
INT = Path("intermediate")

t0 = time.time()
s5 = pd.read_csv(OUT / "step5_rearrangement_metrics.csv")
qc = pd.read_csv(OUT / "species_master_table_qc.csv")
s6 = pd.read_csv(OUT / "step6_rbm_vs_fbm_simulation.csv")
s9 = pd.read_csv(OUT / "step8_chromosome_fragility_summary.csv")

# ==============================================================================
# PART B FIRST: RHINOPITHECUS ROXELLANA & LOW CONTIG-N50 OUTLIER AUDIT
# ==============================================================================
print("=" * 80)
print("PART B: RHINOPITHECUS ROXELLANA & LOW CONTIG-N50 OUTLIER AUDIT")
print("=" * 80)

mg = s5.merge(
    qc[["Species", "Contig_N50_Mb", "Scaffold_N50_Mb", "Release_Date", "Assembly_Name", "Chromosome_Count"]],
    on="Species", how="left"
)

# Print primate assemblies and rates
prim = mg[mg["Order"] == "Primates"].sort_values("Rate_dDCJ_per_Myr_k5", ascending=False)
print("\nAll 14 Primates (k_min = 5):")
print(prim[["Species", "RefSeq_Accession", "Assembly_Name", "Release_Date", "Contig_N50_Mb", "Scaffold_N50_Mb",
            "Divergence_From_Human_Myr", "Blocks_k5", "dDCJ_k5", "BRR_k5", "Rate_dDCJ_per_Myr_k5"]].to_string(index=False))

# Check all low contig N50 species in strict QC eutherian cohort
euth = mg[mg["Primary_Eutherian_Cohort"] == True].copy()
print(f"\nPrimary Eutherian QC cohort: n = {len(euth)}")
print(f"  Contig_N50_Mb < 1.0 Mb: {(euth['Contig_N50_Mb'] < 1.0).sum()}")
print(f"  Contig_N50_Mb < 5.0 Mb: {(euth['Contig_N50_Mb'] < 5.0).sum()}")
print(f"  Contig_N50_Mb < 10.0 Mb: {(euth['Contig_N50_Mb'] < 10.0).sum()}")
print(f"  Contig_N50_Mb >= 10.0 Mb: {(euth['Contig_N50_Mb'] >= 10.0).sum()}")
print(f"  Rate_dDCJ_per_Myr_k5 > 10.0: {(euth['Rate_dDCJ_per_Myr_k5'] > 10.0).sum()}")
if (euth["Rate_dDCJ_per_Myr_k5"] > 10.0).sum() > 0:
    print(euth[euth["Rate_dDCJ_per_Myr_k5"] > 10.0][["Species", "Order", "RefSeq_Accession", "Contig_N50_Mb", "dDCJ_k5", "Rate_dDCJ_per_Myr_k5", "BRR_k5"]].to_string(index=False))

# Load pruned Newick tree & build VCV matrix for exact Pagel's lambda PGLS
def parse_newick_vcv(nwk_str):
    # Minimal robust recursive parser for binary/polytomous Newick with branch lengths
    s = nwk_str.strip().rstrip(";")
    idx = [0]
    def parse_node():
        node = {"name": "", "len": 0.0, "children": []}
        if s[idx[0]] == "(":
            idx[0] += 1
            while True:
                node["children"].append(parse_node())
                if s[idx[0]] == ",":
                    idx[0] += 1
                elif s[idx[0]] == ")":
                    idx[0] += 1
                    break
        start = idx[0]
        while idx[0] < len(s) and s[idx[0]] not in ",():":
            idx[0] += 1
        node["name"] = s[start:idx[0]].strip()
        if idx[0] < len(s) and s[idx[0]] == ":":
            idx[0] += 1
            lstart = idx[0]
            while idx[0] < len(s) and s[idx[0]] not in ",():":
                idx[0] += 1
            node["len"] = float(s[lstart:idx[0]])
        return node
    root = parse_node()
    tips = []
    paths = {}
    def dfs(node, path_segs, dist):
        cur_path = path_segs + ([(id(node), node["len"])] if node["len"] > 0 else [])
        if not node["children"]:
            tips.append(node["name"])
            paths[node["name"]] = (cur_path, dist + node["len"])
        else:
            for ch in node["children"]:
                dfs(ch, cur_path, dist + node["len"])
    dfs(root, [], 0.0)
    n = len(tips)
    # Build VCV efficiently via node depth
    V = np.zeros((n, n))
    # Map each node id to list of tip indices
    tip_idx = {t: i for i, t in enumerate(tips)}
    def dfs_v(node, depth):
        if not node["children"]:
            i = tip_idx[node["name"]]
            V[i, i] = depth + node["len"]
            return [i]
        child_lists = []
        nd = depth + node["len"]
        for ch in node["children"]:
            child_lists.append(dfs_v(ch, nd))
        for a in range(len(child_lists)):
            for b in range(a + 1, len(child_lists)):
                for i in child_lists[a]:
                    for j in child_lists[b]:
                        V[i, j] = nd
                        V[j, i] = nd
        return [i for cl in child_lists for i in cl]
    dfs_v(root, 0.0)
    return tips, V

nwk = (OUT / "mammals_pruned_upham2019.nwk").read_text()
tips, V_all = parse_newick_vcv(nwk)
tip_map = {t.replace("_", " "): i for i, t in enumerate(tips)}

def fit_pgls_lambda(y, X, V_mat):
    n, k = X.shape
    diag = np.diag(V_mat)
    off = V_mat - np.diag(diag)
    def neg_loglik(lam):
        Vl = np.diag(diag) + lam * off
        Vl = Vl + np.eye(n) * 1e-8
        try:
            L = np.linalg.cholesky(Vl)
        except np.linalg.LinAlgError:
            return 1e12
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        Ly = np.linalg.solve(L, y)
        LX = np.linalg.solve(L, X)
        XtX = LX.T @ LX
        try:
            beta = np.linalg.solve(XtX, LX.T @ Ly)
        except np.linalg.LinAlgError:
            return 1e12
        resid = Ly - LX @ beta
        s2 = np.sum(resid ** 2) / n
        if s2 <= 0:
            return 1e12
        return 0.5 * (n * np.log(2 * np.pi * s2) + logdet + n)
    res = optimize.minimize_scalar(neg_loglik, bounds=(0.0, 1.0), method="bounded")
    lam = float(res.x)
    Vl = np.diag(diag) + lam * off + np.eye(n) * 1e-8
    L = np.linalg.cholesky(Vl)
    Ly = np.linalg.solve(L, y)
    LX = np.linalg.solve(L, X)
    XtX_inv = np.linalg.inv(LX.T @ LX)
    beta = XtX_inv @ (LX.T @ Ly)
    resid = Ly - LX @ beta
    s2 = float(np.sum(resid ** 2) / (n - k))
    se = np.sqrt(np.diag(s2 * XtX_inv))
    t_stat = beta / se
    p_val = 2.0 * stats.t.sf(np.abs(t_stat), df=n - k)
    return lam, beta, se, p_val

def run_pgls_subset(df, label, include_div=True):
    sub = df[df["Species"].isin(tip_map)].copy().reset_index(drop=True)
    idxs = [tip_map[s] for s in sub["Species"]]
    V_sub = V_all[np.ix_(idxs, idxs)]
    X_cols = [np.ones(len(sub)), np.log10(sub["AnAge_Max_Longevity_Yrs"].values), np.log10(sub["AnAge_Adult_Weight_g"].values)]
    if include_div:
        X_cols.append(np.log10(sub["Divergence_From_Human_Myr"].values))
    X_cols.append(np.log10(sub["Contig_N50_Mb"].values))
    X = np.column_stack(X_cols)
    rows = []
    for y_name, y_vals in [("log10_dDCJ_k5", np.log10(sub["dDCJ_k5"].values)), ("BRR_k5", sub["BRR_k5"].values)]:
        lam, beta, se, p = fit_pgls_lambda(y_vals, X, V_sub)
        rows.append({
            "Subset": label, "Outcome": y_name, "n": len(sub), "lambda": lam,
            "beta_life": beta[1], "se_life": se[1], "p_life": p[1],
            "ci_lo": beta[1] - 1.96 * se[1], "ci_hi": beta[1] + 1.96 * se[1],
            "beta_n50": beta[-1], "p_n50": p[-1],
        })
    return rows

pgls_rows = []
pgls_rows += run_pgls_subset(euth, "Primary Eutheria (original)")
pgls_rows += run_pgls_subset(euth[euth["Species"] != "Rhinopithecus roxellana"], "Excl. Rhinopithecus roxellana")
pgls_rows += run_pgls_subset(euth[euth["Contig_N50_Mb"] >= 5.0], "Contig N50 >= 5 Mb")
pgls_rows += run_pgls_subset(euth[euth["Contig_N50_Mb"] >= 10.0], "Contig N50 >= 10 Mb")
pgls_rows += run_pgls_subset(euth[euth["Contig_N50_Mb"] >= 20.0], "Contig N50 >= 20 Mb")
# Primates within-order
prim_qc = euth[euth["Order"] == "Primates"]
pgls_rows += run_pgls_subset(prim_qc, "Primates (all)", include_div=True)
pgls_rows += run_pgls_subset(prim_qc[prim_qc["Species"] != "Rhinopithecus roxellana"], "Primates (excl. R. roxellana)", include_div=True)
# Primates OLS (Spearman + OLS) for transparency
for lbl, sdf in [("Primates (all)", prim_qc), ("Primates (excl. R. roxellana)", prim_qc[prim_qc["Species"] != "Rhinopithecus roxellana"])]:
    rho_d, p_d = stats.spearmanr(sdf["AnAge_Max_Longevity_Yrs"], sdf["dDCJ_k5"])
    rho_b, p_b = stats.spearmanr(sdf["AnAge_Max_Longevity_Yrs"], sdf["BRR_k5"])
    print(f"  Spearman {lbl} (n={len(sdf)}): dDCJ rho={rho_d:+.3f} (p={p_d:.4f}), BRR rho={rho_b:+.3f} (p={p_b:.4f})")

pgls_df = pd.DataFrame(pgls_rows)
pgls_df.to_csv(OUT / "step7h_rhinopithecus_n50_sensitivity.csv", index=False)
print("\n=== Rhinopithecus roxellana & Contig N50 PGLS Sensitivity ===")
print(pgls_df.to_string(index=False))

# Check PGLS with 10x lifespan % effect bounds for excl. R. roxellana
row_d = pgls_df[(pgls_df["Subset"] == "Excl. Rhinopithecus roxellana") & (pgls_df["Outcome"] == "log10_dDCJ_k5")].iloc[0]
print(f"\nExcl. R. roxellana 10x lifespan effect on d_DCJ: {(10**row_d['beta_life']-1)*100:+.1f}% (95% CI: {(10**row_d['ci_lo']-1)*100:+.1f}% to {(10**row_d['ci_hi']-1)*100:+.1f}%)")

# ==============================================================================
# PART A: MATCHED k_min = 5 FILTERING ON NULL GENOMES + MOFFETT & DI PIERRO (2026)
#         CORRELATED BREAKAGE MODEL (CBM / 2-CUT LOCAL INVERSION MODEL)
# ==============================================================================
print("\n" + "=" * 80)
print("PART A: MATCHED k_min = 5 FILTERING & MOFFETT-DI PIERRO (2026) 2-CUT CBM")
print("=" * 80)

chr_genes_raw = s9["Protein_Coding_Genes"].values.astype(float)
chr_fracs = chr_genes_raw / chr_genes_raw.sum()

def make_chr_sizes(G, fracs):
    raw = np.maximum(20, np.round(G * fracs).astype(int))
    raw[0] += G - int(raw.sum())
    return raw.tolist()

def split_chrom_at(ch, pos):
    acc = 0
    for idx, (a, b, s) in enumerate(ch):
        seg_len = b - a + 1
        if acc + seg_len == pos:
            return ch[:idx + 1], ch[idx + 1:]
        if acc + seg_len > pos:
            offset = pos - acc
            if s == 1:
                return ch[:idx] + [(a, a + offset - 1, 1)], [(a + offset, b, 1)] + ch[idx + 1:]
            else:
                return ch[:idx] + [(b - offset + 1, b, -1)], [(a, b - offset, -1)] + ch[idx + 1:]
        acc += seg_len
    raise ValueError("Invalid split pos")

def reverse_segs(segs):
    return [(a, b, -s) for (a, b, s) in reversed(segs)]

def filter_and_merge_kmin(chroms, k_min=5):
    """
    Apply identical k_min filtering as empirical pipeline:
    1) Drop segments shorter than k_min genes.
    2) Merge adjacent remaining segments that are consecutive in ancestral coordinates
       with matching orientation (same strand and contiguous indices).
    Returns filtered chroms list (dropping empty chromosomes).
    """
    if k_min <= 1:
        return chroms
    out_chroms = []
    for ch in chroms:
        kept = [(a, b, s) for (a, b, s) in ch if (b - a + 1) >= k_min]
        if not kept:
            continue
        merged = [kept[0]]
        for (a, b, s) in kept[1:]:
            pa, pb, ps = merged[-1]
            # Merge if strictly contiguous in ancestral coords & same orientation
            if ps == s == 1 and pb + 1 == a:
                merged[-1] = (pa, b, 1)
            elif ps == s == -1 and pa - 1 == b:
                merged[-1] = (a, pb, -1)
            else:
                merged.append((a, b, s))
        out_chroms.append(merged)
    return out_chroms

def exact_dcj_and_brr_fast(chroms, anc_ends_set):
    all_segs = [seg for ch in chroms for seg in ch]
    M = len(all_segs)
    if M == 0:
        return 0.0, 0.0, 1.0, []
    adj_Q = {}
    exts = []
    for ch in chroms:
        prev_re = None
        for a, b, s in ch:
            if s == 1:
                le, re_ = 2 * a - 1, 2 * b
            else:
                le, re_ = 2 * b, 2 * a - 1
            exts.append(le)
            exts.append(re_)
            if prev_re is not None:
                adj_Q[prev_re] = le
                adj_Q[le] = prev_re
            prev_re = re_
    all_segs_sorted = sorted(all_segs, key=lambda x: x[0])
    adj_P = {}
    for i in range(M - 1):
        b1 = all_segs_sorted[i][1]
        a2 = all_segs_sorted[i + 1][0]
        if b1 + 1 == a2 and b1 not in anc_ends_set:
            u, v = 2 * b1, 2 * a2 - 1
            adj_P[u] = v
            adj_P[v] = u
    visited = set()
    C = 0
    I = 0
    for u in exts:
        if u in visited:
            continue
        visited.add(u)
        def walk(start, first_is_P):
            edges = 0
            cur = start
            use_P = first_is_P
            while True:
                nxt = adj_P.get(cur) if use_P else adj_Q.get(cur)
                if nxt is None:
                    return edges, False
                edges += 1
                if nxt == start:
                    return edges, True
                if nxt in visited:
                    return edges, True
                visited.add(nxt)
                cur = nxt
                use_P = not use_P
        e1, cyc1 = walk(u, True)
        if cyc1:
            C += 1
        else:
            e2, _ = walk(u, False)
            if (e1 + e2) % 2 == 0:
                I += 1
    d_dcj = M - (C + I / 2.0)
    a_shared = sum(1 for u, v in adj_P.items() if u < v and adj_Q.get(u) == v)
    t_shared = sum(1 for u in exts if (u not in adj_P) and (u not in adj_Q))
    d_bp = M - a_shared - 0.5 * t_shared
    brr = (2.0 * d_dcj / d_bp) if d_bp > 0 else 1.0
    block_lens = [b - a + 1 for (a, b, _) in all_segs]
    return d_dcj, d_bp, brr, block_lens

def simulate_genome(G, n_events, chr_sizes, mode="RBM", geom_mean=50.0, gamma_cv=2.0,
                    p_fiss=0.05, p_fus=0.05, rng=None):
    """
    Simulate multichromosomal linear genome evolution under:
      - 'RBM': Uniform 1-cut / paired independent 2-break events
      - 'CBM': Moffett & Di Pierro (PNAS 2026) 2-cut Correlated Breakage Model
               (initial cut uniform, final cut geometrically distributed distance `geom_mean` genes away,
                mimicking local inversions!)
      - 'FBM': Fragile Breakage Model (Gamma-heterogeneous slot rates, CV = gamma_cv)
    """
    if rng is None:
        rng = np.random.default_rng(2026)
    chroms = []
    cur = 1
    anc_ends = set()
    for sz in chr_sizes:
        chroms.append([(cur, cur + sz - 1, 1)])
        cur += sz
        anc_ends.add(cur - 1)

    if mode == "FBM":
        # Static site-level fragility rates on ancestral genes 1..G
        alpha = 1.0 / (gamma_cv ** 2)
        rates = rng.gamma(shape=alpha, scale=1.0 / alpha, size=G)
        rates /= rates.sum()

    def sample_weighted_break(chroms_cur, lengths):
        # Sample chromosome & internal cut proportional to site fragility sum
        # Fast approximation for FBM: pick site from ancestral rates, find its current chrom/pos
        # Exact site->current lookup would be slow; use fast block-free slot sampling via chrom weights
        # For speed, sample an ancestral gene index g in 1..G with prob `rates[g-1]`
        # and find which chrom contains g!
        g = int(rng.choice(G, p=rates)) + 1
        for ci, ch in enumerate(chroms_cur):
            acc = 0
            for (a, b, s) in ch:
                if a <= g <= b:
                    offset = (g - a) if s == 1 else (b - g)
                    pos = acc + offset
                    if 1 <= pos < lengths[ci]:
                        return ci, pos
                    return None
                acc += (b - a + 1)
        return None

    for _ in range(n_events):
        lengths = [sum(b - a + 1 for (a, b, _) in ch) for ch in chroms]
        u = rng.random()
        if u < p_fiss and any(L >= 2 for L in lengths):
            elig = [i for i, L in enumerate(lengths) if L >= 2]
            ci = elig[rng.integers(len(elig))]
            pos = int(rng.integers(1, lengths[ci]))
            left, right = split_chrom_at(chroms[ci], pos)
            chroms[ci] = left
            chroms.append(right)
        elif u < p_fiss + p_fus and len(chroms) >= 2:
            i, j = rng.choice(len(chroms), size=2, replace=False)
            if i > j:
                i, j = j, i
            chroms[i] = chroms[i] + chroms[j]
            del chroms[j]
        else:
            if mode == "CBM":
                # 2-cut Correlated Breakage Model (Moffett & Di Pierro 2026):
                # Uniform initial cut, second cut at Geometric(1/geom_mean) distance on same chrom!
                elig = [i for i, L in enumerate(lengths) if L >= 3]
                if not elig:
                    continue
                weights = np.array([lengths[i] - 1 for i in elig], dtype=float)
                weights /= weights.sum()
                ci = elig[int(rng.choice(len(elig), p=weights))]
                L = lengths[ci]
                p1 = int(rng.integers(1, L))
                dist = int(rng.geometric(1.0 / geom_mean))
                direction = 1 if rng.random() < 0.5 else -1
                p2 = p1 + direction * dist
                if p2 < 1 or p2 >= L or p2 == p1:
                    # Reflect or clamp inside chrom boundary
                    p2 = p1 - direction * dist
                    if p2 < 1 or p2 >= L or p2 == p1:
                        p2 = min(L - 1, max(1, p1 + (1 if p1 < L - 1 else -1)))
                if p1 > p2:
                    p1, p2 = p2, p1
                left, rest = split_chrom_at(chroms[ci], p1)
                mid, right = split_chrom_at(rest, p2 - p1)
                chroms[ci] = left + reverse_segs(mid) + right
            elif mode == "FBM":
                # Draw two distinct fragile breaks
                b1 = sample_weighted_break(chroms, lengths)
                b2 = sample_weighted_break(chroms, lengths)
                if b1 is None or b2 is None or b1 == b2:
                    continue
                (c1, p1), (c2, p2) = b1, b2
                if c1 == c2:
                    if p1 > p2:
                        p1, p2 = p2, p1
                    left, rest = split_chrom_at(chroms[c1], p1)
                    mid, right = split_chrom_at(rest, p2 - p1)
                    chroms[c1] = left + reverse_segs(mid) + right
                else:
                    l1, r1 = split_chrom_at(chroms[c1], p1)
                    l2, r2 = split_chrom_at(chroms[c2], p2)
                    chroms[c1] = l1 + r2
                    chroms[c2] = l2 + r1
            else:  # RBM
                total_cuts = sum(max(0, L - 1) for L in lengths)
                if total_cuts < 2:
                    continue
                c_pos = rng.choice(total_cuts, size=2, replace=False)
                pts = []
                for flat in c_pos:
                    rem = int(flat)
                    for ci, L in enumerate(lengths):
                        nc = max(0, L - 1)
                        if rem < nc:
                            pts.append((ci, rem + 1))
                            break
                        rem -= nc
                (c1, p1), (c2, p2) = pts[0], pts[1]
                if c1 == c2:
                    if p1 > p2:
                        p1, p2 = p2, p1
                    left, rest = split_chrom_at(chroms[c1], p1)
                    mid, right = split_chrom_at(rest, p2 - p1)
                    chroms[c1] = left + reverse_segs(mid) + right
                else:
                    l1, r1 = split_chrom_at(chroms[c1], p1)
                    l2, r2 = split_chrom_at(chroms[c2], p2)
                    chroms[c1] = l1 + r2
                    chroms[c2] = l2 + r1
    return chroms, anc_ends

# Run detailed benchmark on 4 representative species spanning evolutionary depths:
# Pan troglodytes (5.4 Myr), Bos taurus (80 Myr), Mus musculus (74 Myr), Monodelphis domestica (169 Myr)
bench_species = ["Pan troglodytes", "Bos taurus", "Mus musculus", "Monodelphis domestica"]
# Find exact accession & block lengths from step4_synteny JSON
bench_rows = []
fit_rows = []
rng = np.random.default_rng(20261229)
N_REPS = 100

for sp in bench_species:
    mrow = s5[s5["Species"] == sp].iloc[0]
    acc = mrow["RefSeq_Accession"]
    obs_dcj = int(round(mrow["dDCJ_k5"]))
    obs_brr = float(mrow["BRR_k5"])
    obs_blocks_n = int(mrow["Blocks_k5"])
    with open(INT / "step4_synteny" / f"{acc}_synteny.json") as f:
        jd = json.load(f)
    r5 = jd["resolutions"]["5"]
    G = int(r5["n_shared"])
    obs_lens = np.array([b["n_genes"] for b in r5["blocks"]], dtype=float)
    chr_sizes = make_chr_sizes(G, chr_fracs)

    print(f"\n--- {sp} (G={G}, obs d_DCJ={obs_dcj}, obs BRR={obs_brr:.4f}, obs blocks={obs_blocks_n}, med_len={np.median(obs_lens):.1f}) ---")

    # Test RBM unfiltered vs RBM k_min=5 filtered
    brr_unfilt, brr_k5, dcj_k5 = [], [], []
    rbm_lens_all = []
    for _ in range(N_REPS):
        ch, ends = simulate_genome(G, obs_dcj, chr_sizes, mode="RBM", rng=rng)
        _, _, b_u, _ = exact_dcj_and_brr_fast(ch, ends)
        ch_f = filter_and_merge_kmin(ch, k_min=5)
        d_f, _, b_f, lens_f = exact_dcj_and_brr_fast(ch_f, ends)
        brr_unfilt.append(b_u)
        brr_k5.append(b_f)
        dcj_k5.append(d_f)
        rbm_lens_all.extend(lens_f)
    rbm_lens_arr = np.array(rbm_lens_all, dtype=float)
    ks_rbm = stats.ks_2samp(obs_lens, rbm_lens_arr).statistic
    print(f"  RBM Unfiltered:  BRR = {np.mean(brr_unfilt):.4f} ± {np.std(brr_unfilt):.4f}")
    print(f"  RBM k_min=5:     BRR = {np.mean(brr_k5):.4f} ± {np.std(brr_k5):.4f} | mean d_DCJ_k5={np.mean(dcj_k5):.1f} | KS={ks_rbm:.4f}")
    bench_rows.append({"Species": sp, "Model": "RBM_unfiltered", "Param": "-", "Obs_BRR": obs_brr,
                       "Sim_BRR_Mean": np.mean(brr_unfilt), "Sim_BRR_SD": np.std(brr_unfilt), "Sim_dDCJ_k5": obs_dcj,
                       "Obs_Med_Len": np.median(obs_lens), "Sim_Med_Len": np.nan, "KS_Stat": np.nan})
    bench_rows.append({"Species": sp, "Model": "RBM_kmin5", "Param": "uniform", "Obs_BRR": obs_brr,
                       "Sim_BRR_Mean": np.mean(brr_k5), "Sim_BRR_SD": np.std(brr_k5), "Sim_dDCJ_k5": np.mean(dcj_k5),
                       "Obs_Med_Len": np.median(obs_lens), "Sim_Med_Len": np.median(rbm_lens_arr), "KS_Stat": ks_rbm})

    # Test CBM (2-cut Moffett & Di Pierro 2026) with geometric mean distances 5, 10, 20, 50, 100
    for gm in [5, 10, 20, 50, 100]:
        brr_c, dcj_c, lens_c = [], [], []
        for _ in range(N_REPS):
            ch, ends = simulate_genome(G, obs_dcj, chr_sizes, mode="CBM", geom_mean=float(gm), rng=rng)
            ch_f = filter_and_merge_kmin(ch, k_min=5)
            d_f, _, b_f, lf = exact_dcj_and_brr_fast(ch_f, ends)
            brr_c.append(b_f)
            dcj_c.append(d_f)
            lens_c.extend(lf)
        lens_arr = np.array(lens_c, dtype=float)
        ks_c = stats.ks_2samp(obs_lens, lens_arr).statistic
        print(f"  CBM (2-cut, L={gm:3d} genes, k_min=5): BRR = {np.mean(brr_c):.4f} ± {np.std(brr_c):.4f} | mean d_DCJ_k5={np.mean(dcj_c):.1f} | med_len={np.median(lens_arr):.1f} | KS={ks_c:.4f}")
        bench_rows.append({"Species": sp, "Model": "CBM_2cut_kmin5", "Param": f"geom_mean={gm}", "Obs_BRR": obs_brr,
                           "Sim_BRR_Mean": np.mean(brr_c), "Sim_BRR_SD": np.std(brr_c), "Sim_dDCJ_k5": np.mean(dcj_c),
                           "Obs_Med_Len": np.median(obs_lens), "Sim_Med_Len": np.median(lens_arr), "KS_Stat": ks_c})

    # Test FBM (Gamma CV = 4.0 and 7.9, k_min = 5)
    for cv in [4.0, 7.9]:
        brr_fb, dcj_fb, lens_fb = [], [], []
        for _ in range(40):  # slightly smaller for speed because np.choice(G, p=rates)
            ch, ends = simulate_genome(G, obs_dcj, chr_sizes, mode="FBM", gamma_cv=cv, rng=rng)
            ch_f = filter_and_merge_kmin(ch, k_min=5)
            d_f, _, b_f, lf = exact_dcj_and_brr_fast(ch_f, ends)
            brr_fb.append(b_f)
            dcj_fb.append(d_f)
            lens_fb.extend(lf)
        lens_arr = np.array(lens_fb, dtype=float)
        ks_f = stats.ks_2samp(obs_lens, lens_arr).statistic
        print(f"  FBM (Gamma CV={cv:.1f}, k_min=5):       BRR = {np.mean(brr_fb):.4f} ± {np.std(brr_fb):.4f} | mean d_DCJ_k5={np.mean(dcj_fb):.1f} | med_len={np.median(lens_arr):.1f} | KS={ks_f:.4f}")
        bench_rows.append({"Species": sp, "Model": "FBM_Gamma_kmin5", "Param": f"CV={cv}", "Obs_BRR": obs_brr,
                           "Sim_BRR_Mean": np.mean(brr_fb), "Sim_BRR_SD": np.std(brr_fb), "Sim_dDCJ_k5": np.mean(dcj_fb),
                           "Obs_Med_Len": np.median(obs_lens), "Sim_Med_Len": np.median(lens_arr), "KS_Stat": ks_f})

bench_df = pd.DataFrame(bench_rows)
bench_df.to_csv(OUT / "step6f_kmin5_cbm_moffett2026_audit.csv", index=False)
print(f"\nSaved step6f_kmin5_cbm_moffett2026_audit.csv and step7h_rhinopithecus_n50_sensitivity.csv in {time.time() - t0:.1f}s")
