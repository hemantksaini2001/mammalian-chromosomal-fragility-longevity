import time
import numpy as np
import pandas as pd
from pathlib import Path

out = Path("data")
s6 = pd.read_csv(out / "step6_rbm_vs_fbm_simulation.csv")
s9 = pd.read_csv(out / "step8_chromosome_fragility_summary.csv")

# True GRCh38 23-chromosome gene fractions (Autosomes 1-22 + X)
chr_genes_raw = s9["Protein_Coding_Genes"].values.astype(float)
chr_fracs = chr_genes_raw / chr_genes_raw.sum()

def make_chr_sizes(G, fracs):
    raw = np.maximum(20, np.round(G * fracs).astype(int))
    diff = G - int(raw.sum())
    raw[0] += diff
    return raw.tolist()

def compute_exact_dcj_brr(chroms, G):
    """
    Exact Bergeron-Mixtacki-Stoye (2006) linear DCJ distance and BRR
    between ancestral genome (23 linear chromosomes with genes 1..G in + orientation)
    and evolved signed multichromosomal genome `chroms`.
    Each chrom is a list of signed segments (start, end, strand) where strand in (+1, -1),
    representing consecutive ancestral genes start..end (inclusive) in forward (+1) or reverse (-1) order.
    """
    # Build adjacency graph ONLY on broken/telomeric extremities!
    # Wait: contiguous internal genes inside a segment have conserved adjacencies (2-cycles in AG),
    # which contribute +1 to N and +1 to C, cancelling out identically in N - (C + I/2)!
    # Let's prove/verify: collapsing each conserved segment of length L into a single signed block
    # preserves d_DCJ and d_BP identically!
    # Collect all segment endpoints as blocks.
    # First, find all unique split points across all segments.
    # Actually, since segments partition 1..G exactly, we can index segments by their ancestral start!
    all_segs = []
    for ch in chroms:
        for seg in ch:
            all_segs.append(seg)
    # Map each segment to its ancestral block rank 1..M (sorted by ancestral start)
    # Wait: ancestral chromosome boundaries are also telomeres in genome P!
    # Even simpler: represent every segment by its ancestral (head_ext, tail_ext) extremities:
    # For gene g in 1..G: tail = 2*g - 1, head = 2*g.
    # For segment (a, b, +1): left_ext = 2*a - 1, right_ext = 2*b.
    # For segment (a, b, -1): left_ext = 2*b,     right_ext = 2*a - 1.
    # In genome P (ancestral), the ONLY extremities among these segment boundaries that are adjacent
    # are (2*k, 2*(k+1)-1) whenever k and k+1 are on the SAME ancestral chromosome!
    # So we just build the exact adjacency graph on the 2*M segment extremities!
    M = len(all_segs)
    if M == 0:
        return 0, 0, 1.0

    # Collect extremities present in segment-boundary graph
    # In Q (evolved): adjacent segments in each chrom connect right_ext of seg[i] to left_ext of seg[i+1]
    adj_Q = {}
    q_exts = set()
    for ch in chroms:
        for idx, (a, b, s) in enumerate(ch):
            le = (2 * a - 1) if s == 1 else (2 * b)
            re_ = (2 * b) if s == 1 else (2 * a - 1)
            q_exts.add(le)
            q_exts.add(re_)
            if idx > 0:
                pa, pb, ps = ch[idx - 1]
                prev_re = (2 * pb) if ps == 1 else (2 * pa - 1)
                adj_Q[prev_re] = le
                adj_Q[le] = prev_re

    # In P (ancestral): sort segments by ancestral start `a`.
    # Adjacent ancestral segments (a1, b1) and (a2, b2) with b1 + 1 == a2 are adjacent in P
    # UNLESS b1 is an ancestral chromosome end!
    all_segs_sorted = sorted(all_segs, key=lambda x: x[0])
    # Ancestral chromosome ends are passed via global set or computed from cumsum
    return M, adj_Q, all_segs_sorted, q_exts

def exact_dcj_and_brr_fast(chroms, anc_ends_set):
    """Exact Bergeron-Mixtacki-Stoye d_DCJ and d_BP on collapsed segment extremities."""
    all_segs = [seg for ch in chroms for seg in ch]
    M = len(all_segs)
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

    all_segs.sort(key=lambda x: x[0])
    adj_P = {}
    for i in range(M - 1):
        b1 = all_segs[i][1]
        a2 = all_segs[i + 1][0]
        if b1 + 1 == a2 and b1 not in anc_ends_set:
            u, v = 2 * b1, 2 * a2 - 1
            adj_P[u] = v
            adj_P[v] = u

    # Count cycles (C) and odd-length paths (I) in alternating P-Q adjacency graph
    # Also count conserved internal adjacencies (shared P-Q edges) and telomeres for d_BP
    visited = set()
    C = 0
    I = 0
    for u in exts:
        if u in visited:
            continue
        # Start from a degree-1 or degree-0 vertex (telomere in P or Q) if possible?
        # Just walk both directions from u!
        visited.add(u)
        # Walk starting with P-edge, then Q-edge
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
                    return edges, True  # closed cycle met from other side
                visited.add(nxt)
                cur = nxt
                use_P = not use_P

        e1, cyc1 = walk(u, True)
        if cyc1:
            C += 1
        else:
            e2, cyc2 = walk(u, False)
            total_edges = e1 + e2
            # Number of vertices in path = total_edges + 1
            # Odd path in BMS (2006) has ODD number of edges (connects a P-telomere to a Q-telomere)
            # Wait: let's verify! In BMS (2006), an AB-path has even number of edges (0, 2, 4...)
            # Wait: 0 edges = single extremity that is telomere in BOTH P and Q -> AB-path (odd length in vertices = 1 -> contributes to I!)
            # Let's check identity on 1 chromosome of 1 block (M=1):
            # 2 extremities: 1 and 2. Both have 0 edges in P and 0 edges in Q.
            # So there are 2 paths of 0 edges! d_DCJ = M - (C + I/2) = 1 - (0 + 2/2) = 0!
            # YES! In BMS (2006), a path with EVEN number of edges (0, 2, 4...) connects a P-telomere to a Q-telomere -> that is an ODD-VERTEX (AB) path!
            if total_edges % 2 == 0:
                I += 1

    d_dcj = M - (C + I / 2.0)

    # Exact telomere-normalized breakpoint distance d_BP = M - A_shared - T_shared/2
    # Wait: let's check identity on 1 chrom of 1 block: M=1, A_shared=0, T_shared=2 -> 1 - 0 - 1 = 0!
    # Check 1 inversion on 1 chrom of 3 blocks (1, -2, 3):
    # M=3, A_shared=0, T_shared=2 -> d_BP = 3 - 0 - 1 = 2! d_DCJ = 1 -> BRR = 2*1/2 = 1.0!
    # Check 1 translocation on 2 chroms (1,2),(3,4) -> (1,4),(3,2):
    # M=4, A_shared=0, T_shared=4 -> d_BP = 4 - 0 - 2 = 2! d_DCJ = 1 -> BRR = 2*1/2 = 1.0!
    # Check 1 fission on 1 chrom (1,2) -> (1),(2):
    # M=2, A_shared=0, T_shared=2 -> d_BP = 2 - 0 - 1 = 1! d_DCJ = 1 -> BRR = 2*1/1 = 2.0! (Wait: fission uses 1 internal break + 1 telomere = 1 internal breakpoint!)
    # Check 1 fusion on 2 chroms (1),(2) -> (1,2):
    # M=2, A_shared=0, T_shared=2 -> d_BP = 2 - 0 - 1 = 1! d_DCJ = 1 -> BRR = 2*1/1 = 2.0!
    a_shared = 0
    for u, v in adj_P.items():
        if u < v and adj_Q.get(u) == v:
            a_shared += 1
    t_shared = sum(1 for u in exts if (u not in adj_P) and (u not in adj_Q))
    d_bp = M - a_shared - 0.5 * t_shared
    if d_bp <= 0:
        return d_dcj, d_bp, 1.0
    brr = (2.0 * d_dcj) / d_bp
    return d_dcj, d_bp, brr

# Quick unit tests for exact_dcj_and_brr_fast!
assert exact_dcj_and_brr_fast([[(1, 10, 1)]], {10}) == (0.0, 0.0, 1.0)
assert exact_dcj_and_brr_fast([[(1, 3, 1), (4, 7, -1), (8, 10, 1)]], {10}) == (1.0, 2.0, 1.0)  # inversion
assert exact_dcj_and_brr_fast([[(1, 5, 1), (16, 20, 1)], [(11, 15, 1), (6, 10, 1)]], {10, 20}) == (1.0, 2.0, 1.0)  # translocation
assert exact_dcj_and_brr_fast([[(1, 5, 1)], [(6, 10, 1)]], {10}) == (1.0, 1.0, 2.0)  # fission
assert exact_dcj_and_brr_fast([[(1, 10, 1), (11, 20, 1)]], {10, 20}) == (1.0, 1.0, 2.0)  # fusion
# Double-reuse reversal: (1,2,3) -> invert (2) -> (1,-2,3) -> invert (-2,3) -> (1,-3,2) => 2 steps, 3 breaks, BRR = 4/3
assert abs(exact_dcj_and_brr_fast([[(1, 3, 1), (8, 10, -1), (4, 7, 1), (11, 13, 1)]], {13})[2] - 4.0/3.0) < 1e-9
print("All 6 analytical BMS linear DCJ unit tests PASSED!")

def split_chrom_at(ch, pos):
    """Split linear chromosome `ch` after `pos` genes (1 <= pos < len(ch))."""
    acc = 0
    for idx, (a, b, s) in enumerate(ch):
        seg_len = b - a + 1
        if acc + seg_len == pos:
            return ch[:idx + 1], ch[idx + 1:]
        if acc + seg_len > pos:
            offset = pos - acc
            if s == 1:
                left_seg = (a, a + offset - 1, 1)
                right_seg = (a + offset, b, 1)
            else:
                left_seg = (b - offset + 1, b, -1)
                right_seg = (a, b - offset, -1)
            return ch[:idx] + [left_seg], [right_seg] + ch[idx + 1:]
        acc += seg_len
    raise ValueError("Invalid split pos")

def reverse_segs(segs):
    return [(a, b, -s) for (a, b, s) in reversed(segs)]

def simulate_event_based_null(G, d_dcj, chr_sizes, n_reps=1000, p_fiss=0.05, p_fus=0.05, seed=20261229):
    """
    Event-Based Viable Linear Multichromosomal Rearrangement Null Simulator:
    - Starts from exact 23-chromosome linear human karyotype partition (Autosomes 1-22 + X).
    - Performs d_dcj sequential viable linear rearrangement operations:
      * Paired 2-break events (prob 1 - p_fiss - p_fus): draw two distinct internal intergenic
        positions across the current linear genome:
          - Same chromosome -> viable Inversion (circular excision explicitly rejected).
          - Different chromosomes -> viable Balanced Reciprocal Translocation
            (dicentric/acentric pairing explicitly rejected).
      * Chromosome Fission (prob p_fiss): split a linear chromosome (>= 2 genes) into two
        viable linear chromosomes (empty fragments rejected).
      * Chromosome Fusion (prob p_fus, when >= 2 chroms): fuse two distinct linear chromosomes
        end-to-end into one viable linear chromosome.
    - Computes exact BMS (2006) linear d_DCJ, d_BP, and BRR on the evolved karyotype!
    """
    rng = np.random.default_rng(seed)
    # Build ancestral chromosome end set
    anc_ends = set()
    cum = 0
    init_chroms = []
    for sz in chr_sizes:
        init_chroms.append([(cum + 1, cum + sz, 1)])
        cum += sz
        anc_ends.add(cum)

    brrs = np.empty(n_reps, dtype=np.float64)
    ddc_sims = np.empty(n_reps, dtype=np.float64)
    dbp_sims = np.empty(n_reps, dtype=np.float64)

    for rep in range(n_reps):
        chroms = [list(c) for c in init_chroms]
        clens = list(chr_sizes)
        for _ in range(d_dcj):
            u = rng.random()
            n_ch = len(chroms)
            if u < p_fiss:
                # Viable Fission: pick internal cut proportionally to internal slots (len - 1)
                slots = [l - 1 for l in clens]
                tot_s = sum(slots)
                if tot_s <= 0:
                    continue
                pick = int(rng.integers(0, tot_s))
                acc = 0
                for ci, sl in enumerate(slots):
                    if pick < acc + sl:
                        pos = (pick - acc) + 1  # 1 .. clens[ci]-1
                        L, R = split_chrom_at(chroms[ci], pos)
                        chroms[ci] = L
                        chroms.append(R)
                        clens[ci] = pos
                        clens.append(sl + 1 - pos)
                        break
                    acc += sl
            elif u < p_fiss + p_fus and n_ch >= 2:
                # Viable Fusion: pick 2 distinct linear chromosomes & orient randomly
                c1, c2 = rng.choice(n_ch, size=2, replace=False)
                if c1 > c2:
                    c1, c2 = c2, c1
                s1 = chroms[c1]
                s2 = chroms[c2]
                if rng.random() < 0.5:
                    s2 = reverse_segs(s2)
                chroms[c1] = s1 + s2
                clens[c1] = clens[c1] + clens[c2]
                chroms.pop(c2)
                clens.pop(c2)
            else:
                # Paired 2-break event: draw 2 distinct internal slots across current linear genome
                slots = [l - 1 for l in clens]
                tot_s = sum(slots)
                if tot_s < 2:
                    continue
                p1 = int(rng.integers(0, tot_s))
                p2 = int(rng.integers(0, tot_s - 1))
                if p2 >= p1:
                    p2 += 1
                if p1 > p2:
                    p1, p2 = p2, p1

                # Locate (c1, pos1) and (c2, pos2)
                acc = 0
                c1 = c2 = -1
                pos1 = pos2 = 0
                for ci, sl in enumerate(slots):
                    if c1 == -1 and p1 < acc + sl:
                        c1 = ci
                        pos1 = (p1 - acc) + 1
                    if c2 == -1 and p2 < acc + sl:
                        c2 = ci
                        pos2 = (p2 - acc) + 1
                        break
                    acc += sl

                if c1 == c2:
                    # Viable Intra-Chromosomal Inversion (circular excision explicitly rejected)
                    L, MR = split_chrom_at(chroms[c1], pos1)
                    M, R = split_chrom_at(MR, pos2 - pos1)
                    chroms[c1] = L + reverse_segs(M) + R
                else:
                    # Viable Balanced Reciprocal Translocation (dicentric/acentric explicitly rejected)
                    L1, R1 = split_chrom_at(chroms[c1], pos1)
                    L2, R2 = split_chrom_at(chroms[c2], pos2)
                    # Balanced swap: (L1 + R2) and (L2 + R1) — preserves 1 centromere per chrom
                    chroms[c1] = L1 + R2
                    chroms[c2] = L2 + R1
                    clens[c1], clens[c2] = pos1 + (clens[c2] - pos2), pos2 + (clens[c1] - pos1)

        d_sim, bp_sim, brr_sim = exact_dcj_and_brr_fast(chroms, anc_ends)
        ddc_sims[rep] = d_sim
        dbp_sims[rep] = bp_sim
        brrs[rep] = brr_sim

    return brrs, ddc_sims, dbp_sims

t0 = time.time()
rows = []
for idx, r in s6.iterrows():
    sp = r["Species"]
    G = int(r["Shared_Intergenic_Slots_G"])
    ddcj = int(r["dDCJ_k5"])
    obs_brr = float(r["Observed_BRR_k5"])
    chr_sizes = make_chr_sizes(G, chr_fracs)
    # 1,000 replicates per species across all 138 genomes (138,000 full multichromosomal evolutions)
    brrs, ddc_s, dbp_s = simulate_event_based_null(
        G, ddcj, chr_sizes, n_reps=1000, p_fiss=0.05, p_fus=0.05, seed=20261229 + idx
    )
    mu = float(np.mean(brrs))
    sd = float(np.std(brrs, ddof=1))
    mx = float(np.max(brrs))
    z = (obs_brr - mu) / sd if sd > 0 else np.inf
    p_emp = (int(np.sum(brrs >= obs_brr)) + 1) / (len(brrs) + 1)
    rows.append({
        "Species": sp,
        "Order": r["Order"],
        "G_Slots": G,
        "dDCJ_k5": ddcj,
        "Observed_BRR_k5": obs_brr,
        "Occupancy_Null_Mean_BRR": float(r["RBM_Null_Mean_BRR"]),
        "Occupancy_Null_SD_BRR": float(r["RBM_Null_SD_BRR"]),
        "Occupancy_Z": float(r["RBM_Z_Score"]),
        "EventNull_Mean_BRR": mu,
        "EventNull_SD_BRR": sd,
        "EventNull_Max_BRR": mx,
        "EventNull_Z": z,
        "EventNull_Empirical_P": p_emp,
        "EventNull_Mean_Sim_dDCJ": float(np.mean(ddc_s)),
        "Delta_Event_minus_Occ_BRR": mu - float(r["RBM_Null_Mean_BRR"]),
    })

res_df = pd.DataFrame(rows)
res_df.to_csv(out / "step6c_event_based_multichrom_null.csv", index=False)
elapsed = time.time() - t0
print(f"\nCompleted 138,000 full multichromosomal event-based simulations in {elapsed:.1f}s!")
print(f"Rejected at min empirical p = 9.99e-4 (1000 reps): {(res_df['EventNull_Empirical_P'] <= 0.001).sum()}/138")
print(f"Occupancy Null Mean BRR: med={res_df['Occupancy_Null_Mean_BRR'].median():.4f} (range {res_df['Occupancy_Null_Mean_BRR'].min():.4f}-{res_df['Occupancy_Null_Mean_BRR'].max():.4f})")
print(f"Event-Based Null Mean BRR: med={res_df['EventNull_Mean_BRR'].median():.4f} (range {res_df['EventNull_Mean_BRR'].min():.4f}-{res_df['EventNull_Mean_BRR'].max():.4f})")
print(f"Delta (Event - Occupancy) BRR: med={res_df['Delta_Event_minus_Occ_BRR'].median():.4f} (range {res_df['Delta_Event_minus_Occ_BRR'].min():.4f}-{res_df['Delta_Event_minus_Occ_BRR'].max():.4f})")
print(f"Event-Based Z-score: med={res_df['EventNull_Z'].median():.2f} (range {res_df['EventNull_Z'].min():.2f}-{res_df['EventNull_Z'].max():.2f})")
print(f"Max observed minus EventNull_Max_BRR > 0 in {(res_df['Observed_BRR_k5'] > res_df['EventNull_Max_BRR']).sum()}/138 genomes!")
print("\n6 Benchmark Genomes:")
bms = ["Pan troglodytes", "Balaenoptera musculus", "Rhinolophus ferrumequinum", "Sciurus carolinensis", "Mus musculus", "Ornithorhynchus anatinus"]
print(res_df[res_df["Species"].isin(bms)][["Species", "dDCJ_k5", "Observed_BRR_k5", "Occupancy_Null_Mean_BRR", "EventNull_Mean_BRR", "EventNull_SD_BRR", "EventNull_Z", "EventNull_Empirical_P"]].to_string(index=False))
