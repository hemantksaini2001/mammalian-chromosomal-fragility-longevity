import time
import numpy as np
import pandas as pd
from pathlib import Path

out = Path("data")
mid = Path("intermediate")
coords_dir = mid / "step3_coords"

s6 = pd.read_csv(out / "step6_rbm_vs_fbm_simulation.csv")

t0 = time.time()
rows = []
n_reps = 10000

for idx, r in s6.iterrows():
    sp = r["Species"]
    acc = r["RefSeq_Accession"]
    ddcj = int(r["dDCJ_k5"])
    m = 2 * ddcj
    obs_brr = float(r["Observed_BRR_k5"])

    tsv_path = coords_dir / f"{acc}.tsv"
    df_c = pd.read_csv(tsv_path, sep="\t")
    # Ensure Start <= End, sort by Chromosome, Start, End
    df_c["Start"] = pd.to_numeric(df_c["Start"], errors="coerce")
    df_c["End"] = pd.to_numeric(df_c["End"], errors="coerce")
    df_c = df_c.dropna(subset=["Chromosome", "Start", "End"]).copy()
    df_c = df_c.sort_values(["Chromosome", "Start", "End"]).reset_index(drop=True)

    # Compute native within-chromosome physical intergenic distances between consecutive placed 1-to-1 orthologs
    same_chr = (df_c["Chromosome"].values[1:] == df_c["Chromosome"].values[:-1])
    raw_gaps = df_c["Start"].values[1:] - df_c["End"].values[:-1]
    gaps = np.maximum(1.0, raw_gaps[same_chr].astype(np.float64))

    n_int = int(len(gaps))
    med_kb = float(np.median(gaps) / 1000.0)
    mean_kb = float(np.mean(gaps) / 1000.0)
    cv = float(np.std(gaps, ddof=1) / np.mean(gaps))

    # Build native length-weighted CDF
    p_nat = gaps / gaps.sum()
    cdf = np.cumsum(p_nat)
    cdf[-1] = 1.0

    # Vectorized 10,000-replicate Monte Carlo sampling
    rng = np.random.default_rng(20261229 + idx)
    brrs = np.empty(n_reps, dtype=np.float64)
    batch = 500
    for b0 in range(0, n_reps, batch):
        b1 = min(n_reps, b0 + batch)
        u = rng.random((b1 - b0, m))
        sampled = np.searchsorted(cdf, u)
        # Count unique slots per replicate via sorting along axis=1
        sampled.sort(axis=1)
        uniq = 1 + np.sum(sampled[:, 1:] != sampled[:, :-1], axis=1)
        brrs[b0:b1] = m / uniq.astype(np.float64)

    mu = float(np.mean(brrs))
    sd = float(np.std(brrs, ddof=1))
    mx = float(np.max(brrs))
    z = (obs_brr - mu) / sd if sd > 0 else np.inf
    p_emp = (int(np.sum(brrs >= obs_brr)) + 1) / (n_reps + 1)

    rows.append({
        "Species": sp,
        "Order": r["Order"],
        "RefSeq_Accession": acc,
        "dDCJ_k5": ddcj,
        "Observed_BRR_k5": obs_brr,
        "Native_Intergenic_Intervals": n_int,
        "Native_Median_Gap_kb": med_kb,
        "Native_Mean_Gap_kb": mean_kb,
        "Native_Gap_CV": cv,
        "HumanRef_LenNull_Mean_BRR": float(r["LenWeighted_Mean_BRR"]),
        "HumanRef_LenNull_Z": float(r["LenWeighted_Z_Score"]),
        "HumanRef_LenNull_P": float(r["LenWeighted_P_Value"]),
        "Native_LenNull_Mean_BRR": mu,
        "Native_LenNull_SD_BRR": sd,
        "Native_LenNull_Max_BRR": mx,
        "Native_LenNull_Z": z,
        "Native_LenNull_P": p_emp,
        "Delta_Native_minus_HumanRef_BRR": mu - float(r["LenWeighted_Mean_BRR"]),
    })

res = pd.DataFrame(rows)
res.to_csv(out / "step6d_native_length_weighted_null.csv", index=False)
elapsed = time.time() - t0
alpha_bonf = 0.05 / 138.0
print(f"Completed 1,380,000 species-specific native length-weighted simulations in {elapsed:.1f}s!")
print(f"Native Gap Median (kb): med={res['Native_Median_Gap_kb'].median():.2f} (range {res['Native_Median_Gap_kb'].min():.2f}-{res['Native_Median_Gap_kb'].max():.2f})")
print(f"Native Gap Mean (kb):   med={res['Native_Mean_Gap_kb'].median():.2f} (range {res['Native_Mean_Gap_kb'].min():.2f}-{res['Native_Mean_Gap_kb'].max():.2f})")
print(f"Native Gap CV:          med={res['Native_Gap_CV'].median():.2f} (range {res['Native_Gap_CV'].min():.2f}-{res['Native_Gap_CV'].max():.2f})")
print(f"Human-Ref LenNull Mean BRR: med={res['HumanRef_LenNull_Mean_BRR'].median():.4f} (range {res['HumanRef_LenNull_Mean_BRR'].min():.4f}-{res['HumanRef_LenNull_Mean_BRR'].max():.4f})")
print(f"Native    LenNull Mean BRR: med={res['Native_LenNull_Mean_BRR'].median():.4f} (range {res['Native_LenNull_Mean_BRR'].min():.4f}-{res['Native_LenNull_Mean_BRR'].max():.4f})")
print(f"Delta (Native - HumanRef) BRR: med={res['Delta_Native_minus_HumanRef_BRR'].median():.4f} (IQR {res['Delta_Native_minus_HumanRef_BRR'].quantile(0.25):.4f} to {res['Delta_Native_minus_HumanRef_BRR'].quantile(0.75):.4f}, range {res['Delta_Native_minus_HumanRef_BRR'].min():.4f} to {res['Delta_Native_minus_HumanRef_BRR'].max():.4f})")
print(f"Spearman rho (Native vs HumanRef Null Mean BRR): {res['Native_LenNull_Mean_BRR'].corr(res['HumanRef_LenNull_Mean_BRR'], method='spearman'):.4f}")
print(f"Native LenNull Nominal significant (p < 0.05): {(res['Native_LenNull_P'] < 0.05).sum()}/138 (max p = {res['Native_LenNull_P'].max():.4f})")
print(f"Native LenNull Bonferroni significant (p <= {alpha_bonf:.6f}): {(res['Native_LenNull_P'] <= alpha_bonf).sum()}/138")
print(f"Native LenNull Z-score: med={res['Native_LenNull_Z'].median():.2f} (range {res['Native_LenNull_Z'].min():.2f}-{res['Native_LenNull_Z'].max():.2f})")
print("\nNon-Bonferroni species under Native Length-Weighted Null:")
print(res[res["Native_LenNull_P"] > alpha_bonf][["Species", "Order", "dDCJ_k5", "Observed_BRR_k5", "Native_Gap_CV", "HumanRef_LenNull_Mean_BRR", "Native_LenNull_Mean_BRR", "Native_LenNull_Z", "Native_LenNull_P"]].to_string(index=False))

print("\nOrder-Level Native Intergenic Architecture & Null Comparison (Major Orders):")
for ord_name in ["Primates", "Rodentia", "Chiroptera", "Carnivora", "Cetacea", "Artiodactyla", "Dasyuromorphia", "Monotremata"]:
    sub = res[res["Order"] == ord_name]
    if len(sub) == 0: continue
    print(f"  {ord_name:16s} (n={len(sub):2d}) | MedGap={sub['Native_Median_Gap_kb'].median():5.1f}kb | MeanGap={sub['Native_Mean_Gap_kb'].median():6.1f}kb | CV={sub['Native_Gap_CV'].median():4.2f} | HumNull={sub['HumanRef_LenNull_Mean_BRR'].median():.4f} | NatNull={sub['Native_LenNull_Mean_BRR'].median():.4f} | NatZ={sub['Native_LenNull_Z'].median():5.2f}")
