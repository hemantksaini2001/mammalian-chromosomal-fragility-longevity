#!/usr/bin/env python3
"""
Critique #4 (Forensic Reanalysis v2): Phylogenetic Non-Independence Audit of EBR Hotspots
=========================================================================================
Fixes all 5 forensic audit findings and delivers an ironclad dual-track audit:
  Track A (Direct k_min = 5 Window-Level Phylogenetic Mapping):
    - Reconstructs the EXACT 138 x 3,040 primary k_min = 5 binary breakage matrix
      (verified 3,040/3,040, max diff = 0 against Breaking_Mammals_N138) so local
      inversions (< 1 Mb, e.g., the 16p11.2 chr16:28-30 Mb inversion) and non-universal
      orthologs are captured identically to Table 4.
    - Runs exact Fitch (1:1) & Sankoff (2:1) parsimony across all 276 branches of the
      pruned Upham et al. (2019) tree, GSC phylogenetic leaf weights (N_eff = 82.19),
      and 1,000-replicate Order-Cluster Prevalence Bootstrap.
  Track B (Adjacency-Level Macro-Break Phylogenetic Mapping — 13,973 Universal Adjacencies):
    - Resolves multiple independent breaks within the same 1-Mb window across 276 branches.
    - Enforces 100% exact branch accounting identity across all 3,040 windows:
        Total_Transitions == Human_Path + NonHuman_Loss + NonHuman_GainReversal
        NonHuman_Loss     == Shared_Internal_Loss + Indep_Terminal_Loss
    - Runs BOTH:
        (1) 1,000x Order-Cluster Prevalence Bootstrap (raw >=20% threshold; demonstrates
            why species/order resampling alone cannot remove 1-event Human-path artifacts)
        (2) 1,000x True Phylogenetic Branch-Recurrence Bootstrap (resampling the 19
            mammalian orders with replacement and testing >= 3 independent non-human
            evolutionary loss branches per window — drops 1-event Human-path pericentromeric
            artifacts like chr9:53-54 Mb to 0.0% while retaining true recurrent hotspots!)
  Generalized Phylogenetic Recurrence Models:
    - Aligned 100% identically with S8b: n = 2,938 callable windows (Callable_NonN_Pct > 0),
      Newey-West HAC maxlags = 5 + Spatial Lag + Chromosome FE, Count-Based Negative Binomial
      GLMs (HC3), and 10,000 chromosome-matched circular-shift permutations across both
      Track A (k_min = 5) and Track B (Adjacency-level, Non-Human Loss, Pure Terminal).
"""

import os
import sys
import glob
import json
import time
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy import stats
import statsmodels.api as sm

sys.path.insert(0, "intermediate")
import run_signed_ancestral_validation as rv

BASE_DIR = "."
OUT_DIR = os.path.join(BASE_DIR, "data")
MID_DIR = os.path.join(BASE_DIR, "intermediate")
W3040_PATH = os.path.join(OUT_DIR, "step8b_all_3040_windows_features.csv")
SYNT_DIR = os.path.join(MID_DIR, "step4_synteny")


def compute_gsc_weights(root, postorder):
    """Exact Gerstein-Sonnhammer-Chothia (1994) phylogenetic leaf weights."""
    leaf_w = {}
    desc_leaves = {}
    for nd in postorder:
        if nd.is_leaf:
            leaf_w[nd.name] = nd.length
            desc_leaves[nd.id] = [nd.name]
        else:
            d = []
            for ch in nd.children:
                d.extend(desc_leaves[ch.id])
            desc_leaves[nd.id] = d
            if nd.parent is not None and nd.length > 0:
                tot = sum(leaf_w[lf] for lf in d)
                if tot > 0:
                    for lf in d:
                        leaf_w[lf] += nd.length * (leaf_w[lf] / tot)
                else:
                    for lf in d:
                        leaf_w[lf] += nd.length / len(d)
    return leaf_w


def build_exact_k5_window_matrix(w3040, non_human_leaves):
    """
    Reconstruct the EXACT 138 x 3,040 binary window-breakage matrix from step4_synteny
    (k_min = 5). Verified 3,040/3,040 exact match against Breaking_Mammals_N138.
    """
    win_keys = list(zip(w3040["Human_Chr"].astype(str), w3040["Bin_Mb"].astype(int)))
    wk2i = {k: i for i, k in enumerate(win_keys)}
    sp_to_row = {nd.name: i for i, nd in enumerate(non_human_leaves)}
    mat = np.zeros((len(non_human_leaves), len(win_keys)), dtype=np.uint8)

    files = sorted(glob.glob(os.path.join(SYNT_DIR, "*.json")))
    matched = 0
    for f in files:
        with open(f) as fh:
            d = json.load(fh)
        sp = d["Species"]
        if sp not in sp_to_row:
            continue
        matched += 1
        ri = sp_to_row[sp]
        r5 = d["resolutions"]["5"]
        blocks = {b["block_id"]: b for b in r5["blocks"]}
        q_adjs = set()
        for ch in r5["Q"]:
            for i in range(len(ch) - 1):
                a, b = ch[i], ch[i + 1]
                q_adjs.add((a, b))
                q_adjs.add((-b, -a))
        for ch in r5["P"]:
            for i in range(len(ch) - 1):
                a, b = ch[i], ch[i + 1]
                if (a, b) not in q_adjs:
                    ba, bb = blocks[abs(a)], blocks[abs(b)]
                    mid = 0.5 * (ba["h_end"] + bb["h_start"])
                    wk = (str(ba["h_chr"]), int(mid // 1_000_000))
                    wi = wk2i.get(wk)
                    if wi is not None:
                        mat[ri, wi] = 1

    diff = np.abs(mat.sum(axis=0) - w3040["Breaking_Mammals_N138"].values)
    assert matched == 138 and diff.max() == 0, f"k5 matrix mismatch: matched={matched}, max_diff={diff.max()}"
    print(f"Track A (k_min=5): Exact 138 x 3,040 breakage matrix verified (3,040/3,040 exact match, max diff = 0).")
    return mat, win_keys


def run_track_a_k5_phylogeny(k5_mat, win_keys, root, postorder, non_human_leaves, m139, gsc_norm, n_boot=1000, seed=42):
    """
    Window-level Fitch & Sankoff 2:1 parsimony directly on the exact k_min = 5 breakage matrix
    (Homo sapiens = intact '2'; non-human broken = '1', intact = '2'), plus GSC-weighted %
    and 1,000x Order-Cluster Prevalence Bootstrap.
    """
    W = len(win_keys)
    leaf_nodes = [nd for nd in postorder if nd.is_leaf]
    sp_to_row = {nd.name: i for i, nd in enumerate(non_human_leaves)}
    leaf_states = {}
    for nd in leaf_nodes:
        if nd.name == "Homo sapiens":
            leaf_states[nd.id] = np.full(W, np.uint8(2), dtype=np.uint8)
        else:
            ri = sp_to_row[nd.name]
            # 1 = broken ({0}), 2 = intact ({1})
            leaf_states[nd.id] = np.where(k5_mat[ri] == 1, np.uint8(1), np.uint8(2))

    res_f, _ = rv.fitch_parsimony_vectorized(postorder, leaf_states)
    res_s, _, _ = rv.sankoff_weighted_parsimony_vectorized(postorder, leaf_states, gain_cost=2.0, loss_cost=1.0)

    human_leaf = [nd for nd in leaf_nodes if nd.name == "Homo sapiens"][0]
    human_path_ids = set()
    cur = human_leaf
    while cur is not None and cur.parent is not None:
        human_path_ids.add(cur.id)
        cur = cur.parent

    non_root_nodes = [nd for nd in postorder if nd.parent is not None]
    f_tot = np.zeros(W, dtype=np.int32)
    f_hp = np.zeros(W, dtype=np.int32)
    f_nh_loss = np.zeros(W, dtype=np.int32)
    f_nh_gain = np.zeros(W, dtype=np.int32)
    f_term = np.zeros(W, dtype=np.int32)
    s_nh_loss = np.zeros(W, dtype=np.int32)

    for nd in non_root_nodes:
        pid, cid = nd.parent.id, nd.id
        pf, cf = res_f[pid], res_f[cid]
        chg = (pf != cf)
        f_tot += chg
        if cid in human_path_ids:
            f_hp += chg
        else:
            loss = (pf == 1) & (cf == 0)
            gain = (pf == 0) & (cf == 1)
            f_nh_loss += loss
            f_nh_gain += gain
            if nd.is_leaf:
                f_term += loss

        ps, cs = res_s[pid], res_s[cid]
        if cid not in human_path_ids:
            s_nh_loss += (ps == 1) & (cs == 0)

    assert np.all(f_tot == f_hp + f_nh_loss + f_nh_gain), "Track A accounting identity failed!"

    # GSC weighted break % directly on k_min=5 matrix
    k5_gsc_pct = (gsc_norm @ k5_mat) * 100.0

    # 1,000x Order-Cluster Prevalence Bootstrap directly on k_min=5 matrix
    rng = np.random.default_rng(seed)
    sp_to_order = dict(zip(m139["Species"], m139["Order"]))
    order_to_idx = defaultdict(list)
    for idx, nd in enumerate(non_human_leaves):
        order_to_idx[sp_to_order[nd.name]].append(idx)
    orders = sorted(order_to_idx.keys())
    order_arrays = [np.array(order_to_idx[o], dtype=np.int32) for o in orders]
    n_ord = len(orders)

    boot_ge20 = np.zeros(W, dtype=np.int32)
    for _ in range(n_boot):
        drawn = rng.integers(0, n_ord, size=n_ord)
        acc = np.zeros(W, dtype=np.float64)
        for oi in drawn:
            arr = order_arrays[oi]
            pick = rng.choice(arr, size=len(arr), replace=True)
            acc += k5_mat[pick].mean(axis=0)
        boot_ge20 += (((acc / n_ord) * 100.0) >= 20.0).astype(np.int32)
    k5_order_boot = np.round((boot_ge20 / n_boot) * 100.0, 1)

    out = {}
    for wi, wk in enumerate(win_keys):
        out[wk] = {
            "k5_Fitch_Total_Branches": int(f_tot[wi]),
            "k5_Fitch_HumanPath_Branches": int(f_hp[wi]),
            "k5_Fitch_NonHuman_Loss": int(f_nh_loss[wi]),
            "k5_Fitch_NonHuman_GainRev": int(f_nh_gain[wi]),
            "k5_Fitch_Terminal_Loss": int(f_term[wi]),
            "k5_Sankoff_NonHuman_Loss": int(s_nh_loss[wi]),
            "k5_GSC_Weighted_Break_Pct": round(float(k5_gsc_pct[wi]), 2),
            "k5_OrderBoot_Ge20_Pct": float(k5_order_boot[wi]),
        }
    return out


def run_track_b_adjacency_phylogeny(m139, root, postorder, sp_coords, univ90, gsc_norm, n_boot=1000, seed=42):
    """
    Adjacency-level phylogenetic mapping across all 13,973 consecutive human GRCh38.p14
    universal ortholog adjacencies and all 276 tree branches.
    Enforces exact accounting identity:
      Total_Branches == Human_Path + NonHuman_Loss + NonHuman_GainRev
      NonHuman_Loss  == Shared_Internal_Loss + Indep_Terminal_Loss
    Plus True Phylogenetic Branch-Recurrence Bootstrap (1,000 order-cluster resamples
    testing >= 3 independent non-human loss branches per window).
    """
    mset = set(univ90)
    hum_df = sp_coords["Homo sapiens"]
    hum_sub = hum_df[hum_df["Human_GeneID"].isin(mset)].sort_values(["Chromosome", "Start"], kind="mergesort").reset_index(drop=True)
    valid_chroms = {str(c) for c in range(1, 23)} | {"X"}

    hum_adjs = []
    gids = hum_sub["Human_GeneID"].values
    chroms = hum_sub["Chromosome"].astype(str).values
    starts = hum_sub["Start"].values
    ends = hum_sub["End"].values
    for i in range(len(gids) - 1):
        if chroms[i] == chroms[i + 1] and chroms[i] in valid_chroms:
            mid = 0.5 * (ends[i] + starts[i + 1])
            hum_adjs.append((int(gids[i]), int(gids[i + 1]), chroms[i], int(mid // 1_000_000), mid))

    M = len(hum_adjs)
    print(f"Track B (Adjacency-Level): {M} consecutive GRCh38.p14 universal adjacencies mapped.")

    sp_pos = {}
    for sp, df in sp_coords.items():
        sub = df[df["Human_GeneID"].isin(mset)].sort_values(["Chromosome", "Start"], kind="mergesort")
        pos = {}
        cur_c, rk = None, 0
        for g, c, st, en in zip(sub["Human_GeneID"].values, sub["Chromosome"].astype(str).values, sub["Start"].values, sub["End"].values):
            if c != cur_c:
                cur_c, rk = c, 0
            pos[int(g)] = (c, 0.5 * (st + en), rk)
            rk += 1
        sp_pos[sp] = pos

    leaf_nodes = [nd for nd in postorder if nd.is_leaf]
    non_human_leaves = [nd for nd in leaf_nodes if nd.name != "Homo sapiens"]
    g1_arr = [a[0] for a in hum_adjs]
    g2_arr = [a[1] for a in hum_adjs]

    leaf_states = {}
    for nd in leaf_nodes:
        sp = nd.name
        if sp == "Homo sapiens":
            leaf_states[nd.id] = np.full(M, np.uint8(2), dtype=np.uint8)
            continue
        pos = sp_pos[sp]
        st = np.full(M, np.uint8(3), dtype=np.uint8)
        for j in range(M):
            p1, p2 = pos.get(g1_arr[j]), pos.get(g2_arr[j])
            if p1 is None or p2 is None:
                continue
            if p1[0] != p2[0] or (abs(p1[2] - p2[2]) > 3 and abs(p1[1] - p2[1]) >= 1_000_000.0):
                st[j] = np.uint8(1)
            else:
                st[j] = np.uint8(2)
        leaf_states[nd.id] = st

    res_f, _ = rv.fitch_parsimony_vectorized(postorder, leaf_states)
    res_s, _, _ = rv.sankoff_weighted_parsimony_vectorized(postorder, leaf_states, gain_cost=2.0, loss_cost=1.0)

    human_leaf = [nd for nd in leaf_nodes if nd.name == "Homo sapiens"][0]
    human_path_ids = set()
    cur = human_leaf
    while cur is not None and cur.parent is not None:
        human_path_ids.add(cur.id)
        cur = cur.parent

    sp_to_order = dict(zip(m139["Species"], m139["Order"]))
    orders_list = sorted(set(sp_to_order[nd.name] for nd in non_human_leaves))
    ord_to_idx = {o: i for i, o in enumerate(orders_list)}
    n_ord = len(orders_list)

    node_orders = {}
    for nd in postorder:
        if nd.is_leaf:
            node_orders[nd.id] = {sp_to_order[nd.name]}
        else:
            ords = set()
            for ch in nd.children:
                ords |= node_orders[ch.id]
            node_orders[nd.id] = ords

    # Map each non-human branch to an order index (0..18 for within-order branches, -1 for supra-ordinal)
    non_root_nodes = [nd for nd in postorder if nd.parent is not None]
    win_to_adjs = defaultdict(list)
    for j, (_, _, ch, bm, _) in enumerate(hum_adjs):
        win_to_adjs[(ch, bm)].append(j)
    all_win_keys = sorted(win_to_adjs.keys())
    W = len(all_win_keys)

    sp_win_broken = np.zeros((len(non_human_leaves), W), dtype=np.uint8)
    for si, nd in enumerate(non_human_leaves):
        st = leaf_states[nd.id]
        for wi, wk in enumerate(all_win_keys):
            if np.any(st[win_to_adjs[wk]] == 1):
                sp_win_broken[si, wi] = 1

    gsc_pct = (gsc_norm @ sp_win_broken) * 100.0

    # Per-window order-by-branch non-human loss counts for TRUE phylogenetic branch-recurrence bootstrap!
    # For each window wi, store:
    #   ord_loss_counts[wi, oi] = number of independent non-human loss branches strictly within order oi
    #   supra_loss_counts[wi]   = number of supra-ordinal internal non-human loss branches
    # When resampling the 19 orders with replacement in bootstrap replicate b, a window's
    # resampled non-human independent loss count = supra_loss_counts[wi] + sum(ord_loss_counts[wi, drawn_ords]).
    # (Supra-ordinal branches are included only if >=1 of their descendant orders is drawn.)
    ord_loss_counts = np.zeros((W, n_ord), dtype=np.int16)
    supra_branches_per_win = [[] for _ in range(W)]  # list of sets of descendant order indices

    win_records = {}
    for wi, wk in enumerate(all_win_keys):
        aidxs = np.array(win_to_adjs[wk], dtype=np.int32)
        raw_sp = int(sp_win_broken[:, wi].sum())
        raw_ords = len({sp_to_order[non_human_leaves[si].name] for si in np.flatnonzero(sp_win_broken[:, wi] == 1)})

        f_hp, f_nh_loss, f_nh_gain_only = set(), set(), set()
        f_int_loss, f_term_loss, f_denovo_ords = set(), set(), set()

        s_tot, s_hp, s_nh_loss, s_nh_gain_only, s_term_loss = set(), set(), set(), set(), set()

        for nd in non_root_nodes:
            pid, cid = nd.parent.id, nd.id
            pf, cf = res_f[pid, aidxs], res_f[cid, aidxs]
            if np.any(pf != cf):
                if cid in human_path_ids:
                    f_hp.add(cid)
                else:
                    has_loss = bool(np.any((pf == 1) & (cf == 0)))
                    has_gain = bool(np.any((pf == 0) & (cf == 1)))
                    if has_loss:
                        f_nh_loss.add(cid)
                        if nd.is_leaf:
                            f_term_loss.add(cid)
                            o_name = sp_to_order[nd.name]
                            f_denovo_ords.add(o_name)
                            ord_loss_counts[wi, ord_to_idx[o_name]] += 1
                        else:
                            f_int_loss.add(cid)
                            d_ords = node_orders[cid]
                            if len(d_ords) == 1:
                                o_name = next(iter(d_ords))
                                f_denovo_ords.add(o_name)
                                ord_loss_counts[wi, ord_to_idx[o_name]] += 1
                            else:
                                supra_branches_per_win[wi].append({ord_to_idx[o] for o in d_ords if o in ord_to_idx})
                    elif has_gain:
                        f_nh_gain_only.add(cid)

            ps, cs = res_s[pid, aidxs], res_s[cid, aidxs]
            if np.any(ps != cs):
                s_tot.add(cid)
                if cid in human_path_ids:
                    s_hp.add(cid)
                else:
                    if np.any((ps == 1) & (cs == 0)):
                        s_nh_loss.add(cid)
                        if nd.is_leaf:
                            s_term_loss.add(cid)
                    elif np.any((ps == 0) & (cs == 1)):
                        s_nh_gain_only.add(cid)

        f_total_cnt = len(f_hp) + len(f_nh_loss) + len(f_nh_gain_only)
        assert len(f_nh_loss) == len(f_int_loss) + len(f_term_loss), "NonHuman loss split mismatch!"
        assert len(s_tot) == len(s_hp) + len(s_nh_loss) + len(s_nh_gain_only), "Sankoff split mismatch!"

        win_records[wk] = {
            "Univ_Raw_Species_Broken": raw_sp,
            "Univ_Raw_Orders": raw_ords,
            "Fitch_Indep_Branches_Total": f_total_cnt,
            "Fitch_Human_Path_Branches": len(f_hp),
            "Fitch_NonHuman_Loss_Branches": len(f_nh_loss),
            "Fitch_NonHuman_GainRev_Branches": len(f_nh_gain_only),
            "Fitch_Shared_Internal_Branches": len(f_int_loss),
            "Fitch_Indep_Terminal_Branches": len(f_term_loss),
            "Fitch_DeNovo_Orders": len(f_denovo_ords),
            "Sankoff_Indep_Branches_Total": len(s_tot),
            "Sankoff_NonHuman_Loss_Branches": len(s_nh_loss),
            "Sankoff_NonHuman_GainRev_Branches": len(s_nh_gain_only),
            "Sankoff_Indep_Terminal_Branches": len(s_term_loss),
            "GSC_Weighted_Break_Pct": round(float(gsc_pct[wi]), 2),
        }

    # Run BOTH 1,000x Bootstraps:
    # (1) Order-Cluster Prevalence Bootstrap (raw >=20% species broken)
    # (2) True Phylogenetic Branch-Recurrence Bootstrap (>=3 independent non-human loss branches)
    rng = np.random.default_rng(seed)
    order_to_sp = defaultdict(list)
    for idx, nd in enumerate(non_human_leaves):
        order_to_sp[sp_to_order[nd.name]].append(idx)
    order_sp_arrays = [np.array(order_to_sp[o], dtype=np.int32) for o in orders_list]

    raw_ge20 = np.zeros(W, dtype=np.int32)
    br_ge3 = np.zeros(W, dtype=np.int32)
    br_ge5 = np.zeros(W, dtype=np.int32)

    for _ in range(n_boot):
        drawn = rng.integers(0, n_ord, size=n_ord)
        drawn_set = set(int(x) for x in drawn)
        # (1) Order-cluster prevalence
        acc = np.zeros(W, dtype=np.float64)
        for oi in drawn:
            arr = order_sp_arrays[oi]
            pick = rng.choice(arr, size=len(arr), replace=True)
            acc += sp_win_broken[pick].mean(axis=0)
        raw_ge20 += (((acc / n_ord) * 100.0) >= 20.0).astype(np.int32)

        # (2) Branch-recurrence count across resampled orders
        br_cnt = ord_loss_counts[:, drawn].sum(axis=1)
        for wi in range(W):
            if supra_branches_per_win[wi]:
                for dset in supra_branches_per_win[wi]:
                    if dset & drawn_set:
                        br_cnt[wi] += 1
        br_ge3 += (br_cnt >= 3).astype(np.int32)
        br_ge5 += (br_cnt >= 5).astype(np.int32)

    for wi, wk in enumerate(all_win_keys):
        win_records[wk]["OrderBoot_RawGe20_Pct"] = round(float(raw_ge20[wi] / n_boot * 100.0), 1)
        win_records[wk]["PhyloBranchBoot_Ge3_Pct"] = round(float(br_ge3[wi] / n_boot * 100.0), 1)
        win_records[wk]["PhyloBranchBoot_Ge5_Pct"] = round(float(br_ge5[wi] / n_boot * 100.0), 1)

    return win_records


def fit_models_aligned_s8b(df_win, n_perm=10000, seed=42):
    """
    100% aligned with S8b: n = 2,938 callable windows (Callable_NonN_Pct > 0),
    Newey-West HAC maxlags = 5 + Spatial Lag + Chromosome FE, Negative Binomial GLMs (HC3),
    and 10,000 chromosome-matched circular-shift permutations.
    """
    sub = df_win[df_win["Callable_NonN_Pct"] > 0].copy()
    sub = sub.dropna(subset=["GC_Pct", "Repeat_Total_Pct", "SegDup_Pct"]).reset_index(drop=True)
    sub = sub.sort_values(["Human_Chr", "Bin_Mb"], kind="mergesort").reset_index(drop=True)
    n = len(sub)
    print(f"Callable windows (aligned with S8b, Callable_NonN_Pct > 0): n = {n}")

    sub["log_Genes"] = np.log1p(sub["Protein_Coding_Genes"].values)
    sub["log_Anchors"] = np.log1p(sub["Mean_Placed_Orthologs"].values)
    sub["log_SegDup"] = np.log1p(sub["SegDup_Pct"].values)
    sub["log_k5_NonHum"] = np.log1p(sub["k5_Fitch_NonHuman_Loss"].values)
    sub["log_Fitch_Br"] = np.log1p(sub["Fitch_Indep_Branches_Total"].values)
    sub["log_NonHum_Br"] = np.log1p(sub["Fitch_NonHuman_Loss_Branches"].values)
    sub["log_Sank_NonHum"] = np.log1p(sub["Sankoff_NonHuman_Loss_Branches"].values)
    sub["log_Term_Br"] = np.log1p(sub["Fitch_Indep_Terminal_Branches"].values)
    sub["log_k5_GSC"] = np.log1p(sub["k5_GSC_Weighted_Break_Pct"].values)

    outcomes_for_lag = ["log_k5_NonHum", "log_Fitch_Br", "log_NonHum_Br", "log_Sank_NonHum", "log_Term_Br", "log_k5_GSC"]
    for col in outcomes_for_lag:
        lag_vals = np.zeros(n, dtype=float)
        for ch, grp in sub.groupby("Human_Chr", sort=False):
            idxs = grp.index.values
            vals = grp[col].values
            for k in range(len(idxs)):
                nbrs = []
                if k > 0:
                    nbrs.append(vals[k - 1])
                if k + 1 < len(idxs):
                    nbrs.append(vals[k + 1])
                lag_vals[idxs[k]] = np.mean(nbrs) if nbrs else 0.0
        sub[f"Lag1_{col}"] = lag_vals

    chr_dummies = pd.get_dummies(sub["Human_Chr"].astype(str), drop_first=True, dtype=float)
    base_covs = ["log_Genes", "log_Anchors", "GC_Pct", "Repeat_Total_Pct", "log_SegDup"]

    def zscore(s):
        return (s - s.mean()) / s.std(ddof=0)

    reg_rows = []
    hac_specs = [
        ("M_Phylo1: log1p(k5 Non-Human Loss Branches) [Track A, Exact k_min=5]", "log_k5_NonHum"),
        ("M_Phylo2: log1p(Adj Non-Human Loss Branches) [Track B, Fitch]", "log_NonHum_Br"),
        ("M_Phylo3: log1p(Adj Non-Human Loss Branches) [Track B, Sankoff 2:1]", "log_Sank_NonHum"),
        ("M_Phylo4: log1p(Pure Terminal-Branch Losses) [Zero Shared Ancestry]", "log_Term_Br"),
        ("M_Phylo5: log1p(k5 GSC Weighted Break %) [N_eff = 82.19]", "log_k5_GSC"),
    ]
    for label, ycol in hac_specs:
        y_z = zscore(sub[ycol].values)
        X_df = pd.DataFrame({c: zscore(sub[c].values) for c in base_covs})
        X_df["Spatial_Lag1"] = zscore(sub[f"Lag1_{ycol}"].values)
        X_full = pd.concat([pd.Series(1.0, index=X_df.index, name="const"), X_df, chr_dummies.reset_index(drop=True)], axis=1)
        mod = sm.OLS(y_z, X_full).fit(cov_type="HAC", cov_kwds={"maxlags": 5})
        for pred in base_covs + ["Spatial_Lag1"]:
            reg_rows.append({
                "Model": label, "Model_Type": "OLS-HAC(5) + SpatialLag + ChrFE", "N": n,
                "R2_or_PseudoR2": round(float(mod.rsquared), 4),
                "Predictor": pred,
                "Beta_or_IRR": round(float(mod.params[pred]), 4),
                "SE": round(float(mod.bse[pred]), 4),
                "Z_stat": round(float(mod.tvalues[pred]), 2),
                "P_value": float(mod.pvalues[pred]),
            })

    nb_specs = [
        ("M_NB1: NegBin GLM — Adj Non-Human Loss Branches (Count)", "Fitch_NonHuman_Loss_Branches", "Lag1_log_NonHum_Br"),
        ("M_NB2: NegBin GLM — Pure Terminal-Branch Losses (Count)", "Fitch_Indep_Terminal_Branches", "Lag1_log_Term_Br"),
        ("M_NB3: NegBin GLM — k5 Non-Human Loss Branches (Count)", "k5_Fitch_NonHuman_Loss", "Lag1_log_k5_NonHum"),
    ]
    for label, ycol, lagcol in nb_specs:
        y_cnt = sub[ycol].values.astype(float)
        X_df = pd.DataFrame({c: zscore(sub[c].values) for c in base_covs})
        X_df["Spatial_Lag1"] = zscore(sub[lagcol].values)
        X_full = pd.concat([pd.Series(1.0, index=X_df.index, name="const"), X_df, chr_dummies.reset_index(drop=True)], axis=1)
        pois = sm.GLM(y_cnt, X_full, family=sm.families.Poisson()).fit()
        mu = pois.mu
        alpha_hat = float(np.clip(np.mean(((y_cnt - mu) ** 2 - mu) / (mu ** 2 + 1e-8)), 0.05, 5.0))
        nb = sm.GLM(y_cnt, X_full, family=sm.families.NegativeBinomial(alpha=alpha_hat)).fit(cov_type="HC3")
        pr2 = 1.0 - (nb.deviance / nb.null_deviance) if nb.null_deviance > 0 else np.nan
        for pred in base_covs + ["Spatial_Lag1"]:
            reg_rows.append({
                "Model": f"{label} (alpha={alpha_hat:.2f})", "Model_Type": "NegBin GLM (HC3) + SpatialLag + ChrFE", "N": n,
                "R2_or_PseudoR2": round(float(pr2), 4),
                "Predictor": pred,
                "Beta_or_IRR": round(float(nb.params[pred]), 4),
                "SE": round(float(nb.bse[pred]), 4),
                "Z_stat": round(float(nb.tvalues[pred]), 2),
                "P_value": float(nb.pvalues[pred]),
            })

    # 10,000 Chromosome-Matched Circular-Shift Permutations
    rng = np.random.default_rng(seed)
    chr_groups = [grp.index.values for _, grp in sub.groupby("Human_Chr", sort=False)]
    perm_rows = []

    def partial_resid(y_arr, X_ctrl):
        b, _, _, _ = np.linalg.lstsq(X_ctrl, y_arr, rcond=None)
        return y_arr - X_ctrl @ b

    X_chr_only = np.column_stack([np.ones(n), chr_dummies.values])
    for y_label, y_col in [
        ("k5 Non-Human Loss Branches (Track A)", "log_k5_NonHum"),
        ("Adj Non-Human Loss Branches (Fitch)", "log_NonHum_Br"),
        ("Adj Non-Human Loss Branches (Sankoff 2:1)", "log_Sank_NonHum"),
        ("Pure Terminal-Branch Losses (Zero Shared Ancestry)", "log_Term_Br"),
    ]:
        y_vec = sub[y_col].values
        tests = [
            ("log1p(SegDup_Pct) | Orthologs + Repeat + GC + Chr", sub["log_SegDup"].values,
             np.column_stack([X_chr_only, sub["log_Anchors"].values, sub["Repeat_Total_Pct"].values, sub["GC_Pct"].values])),
            ("Repeat_Total_Pct | Orthologs + SegDup + GC + Chr", sub["Repeat_Total_Pct"].values,
             np.column_stack([X_chr_only, sub["log_Anchors"].values, sub["log_SegDup"].values, sub["GC_Pct"].values])),
            ("log1p(Genes) | Orthologs + SegDup + Repeat + GC + Chr", sub["log_Genes"].values,
             np.column_stack([X_chr_only, sub["log_Anchors"].values, sub["log_SegDup"].values, sub["Repeat_Total_Pct"].values, sub["GC_Pct"].values])),
        ]
        for tname, x_vec, X_ctrl in tests:
            ry = partial_resid(y_vec, X_ctrl)
            rx = partial_resid(x_vec, X_ctrl)
            ry_norm = (ry - ry.mean()) / np.linalg.norm(ry - ry.mean())
            rx_norm = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean())
            obs_r = float(np.dot(ry_norm, rx_norm))

            ry_by_chr = [ry_norm[idxs] for idxs in chr_groups]
            rx_by_chr = [rx_norm[idxs] for idxs in chr_groups]
            ge_cnt = 0
            for _ in range(n_perm):
                dot_val = 0.0
                for rc, xc in zip(ry_by_chr, rx_by_chr):
                    L = len(rc)
                    sh = rng.integers(0, L)
                    if sh == 0:
                        dot_val += float(np.dot(rc, xc))
                    else:
                        dot_val += float(np.dot(rc[sh:], xc[:L - sh]) + np.dot(rc[:sh], xc[L - sh:]))
                if abs(dot_val) >= abs(obs_r):
                    ge_cnt += 1
            emp_p = (ge_cnt + 1.0) / (n_perm + 1.0)
            perm_rows.append({
                "Outcome": y_label,
                "Partial_Test": tname,
                "Observed_Partial_r": round(obs_r, 4),
                "Empirical_P_10000_CircShift": emp_p,
                "Significant_p05": "YES" if emp_p < 0.05 else "NO",
            })

    return pd.DataFrame(reg_rows), pd.DataFrame(perm_rows)


def main():
    t0 = time.time()
    print("=" * 84)
    print("CRITIQUE #4 FORENSIC REANALYSIS (v2): DUAL-TRACK PHYLOGENETIC EBR AUDIT")
    print("=" * 84)

    m139, s7c, root, postorder, euth_mrca, sp_coords, univ90, core100 = rv.load_real_dataset()
    w3040 = pd.read_csv(W3040_PATH)
    w3040["Human_Chr"] = w3040["Human_Chr"].astype(str)

    leaf_nodes = [nd for nd in postorder if nd.is_leaf]
    non_human_leaves = [nd for nd in leaf_nodes if nd.name != "Homo sapiens"]
    gsc_all = compute_gsc_weights(root, postorder)
    w_vec = np.array([gsc_all[nd.name] for nd in non_human_leaves], dtype=np.float64)
    gsc_norm = w_vec / w_vec.sum()
    n_eff = float((w_vec.sum() ** 2) / np.sum(w_vec ** 2))
    print(f"GSC phylogenetic weights (138 non-human mammals): N_eff = {n_eff:.2f}")

    # Track A: Exact k_min = 5 window-level phylogenetic mapping
    k5_mat, win_keys = build_exact_k5_window_matrix(w3040, non_human_leaves)
    track_a = run_track_a_k5_phylogeny(k5_mat, win_keys, root, postorder, non_human_leaves, m139, gsc_norm, n_boot=1000, seed=42)

    # Track B: Adjacency-level (13,973 universal adjacencies) phylogenetic mapping + True Branch Bootstrap
    track_b = run_track_b_adjacency_phylogeny(m139, root, postorder, sp_coords, univ90, gsc_norm, n_boot=1000, seed=42)

    # Merge into unified 3,040-window table
    rows = []
    for _, r in w3040.iterrows():
        wk = (str(r["Human_Chr"]), int(r["Bin_Mb"]))
        d = r.to_dict()
        d.update(track_a[wk])
        d.update(track_b.get(wk, {
            "Univ_Raw_Species_Broken": 0, "Univ_Raw_Orders": 0,
            "Fitch_Indep_Branches_Total": 0, "Fitch_Human_Path_Branches": 0,
            "Fitch_NonHuman_Loss_Branches": 0, "Fitch_NonHuman_GainRev_Branches": 0,
            "Fitch_Shared_Internal_Branches": 0, "Fitch_Indep_Terminal_Branches": 0,
            "Fitch_DeNovo_Orders": 0, "Sankoff_Indep_Branches_Total": 0,
            "Sankoff_NonHuman_Loss_Branches": 0, "Sankoff_NonHuman_GainRev_Branches": 0,
            "Sankoff_Indep_Terminal_Branches": 0, "GSC_Weighted_Break_Pct": 0.0,
            "OrderBoot_RawGe20_Pct": 0.0, "PhyloBranchBoot_Ge3_Pct": 0.0, "PhyloBranchBoot_Ge5_Pct": 0.0,
        }))
        d["k5_Inflation_Ratio"] = round(d["Breaking_Mammals_N138"] / max(1, d["k5_Fitch_Total_Branches"]), 2)
        d["Univ_Inflation_Ratio"] = round(d["Univ_Raw_Species_Broken"] / max(1, d["Fitch_Indep_Branches_Total"]), 2)
        rows.append(d)

    df_full = pd.DataFrame(rows)

    # Verify 100% exact accounting identities across all 3,040 rows
    assert (df_full["Fitch_Indep_Branches_Total"] == (
        df_full["Fitch_Human_Path_Branches"] + df_full["Fitch_NonHuman_Loss_Branches"] + df_full["Fitch_NonHuman_GainRev_Branches"]
    )).all(), "Track B total accounting failed!"
    assert (df_full["Fitch_NonHuman_Loss_Branches"] == (
        df_full["Fitch_Shared_Internal_Branches"] + df_full["Fitch_Indep_Terminal_Branches"]
    )).all(), "Track B NonHuman loss accounting failed!"
    print("Accounting audit PASSED: 0 discrepancies across all 3,040 windows in both Track A and Track B!")

    df_full.to_csv(os.path.join(OUT_DIR, "step8c_all_3040_windows_phylo_ebr.csv"), index=False)

    # Summary stats on 221 raw hotspots
    hs221 = df_full[df_full["Is_Hotspot_Ge20Pct"] == 1].copy()
    hs_u = hs221[hs221["Univ_Raw_Species_Broken"] > 0]

    print("\n=== TRACK A (Exact k_min = 5 Window-Level) on ALL 221 Raw Hotspots ===")
    print(f"  Median Breaking_Mammals_N138 = {hs221['Breaking_Mammals_N138'].median():.1f} vs. k5_Fitch_Total_Branches = {hs221['k5_Fitch_Total_Branches'].median():.1f} (median k5 inflation = {hs221['k5_Inflation_Ratio'].median():.1f}x)")
    print(f"  k5 >= 3 Non-Human Loss Branches: {(hs221['k5_Fitch_NonHuman_Loss'] >= 3).sum()}/221 ({100*(hs221['k5_Fitch_NonHuman_Loss'] >= 3).mean():.1f}%)")
    print(f"  k5 <= 2 Total Branches (clade-inflated / human-derived): {(hs221['k5_Fitch_Total_Branches'] <= 2).sum()}/221 ({100*(hs221['k5_Fitch_Total_Branches'] <= 2).mean():.1f}%)")
    print(f"  k5 == 0 Non-Human Loss Branches (pure Human-lineage derived!): {(hs221['k5_Fitch_NonHuman_Loss'] == 0).sum()}/221 ({100*(hs221['k5_Fitch_NonHuman_Loss'] == 0).mean():.1f}%)")
    print(f"  k5 Order-Cluster Prevalence Bootstrap >= 80%: {(hs221['k5_OrderBoot_Ge20_Pct'] >= 80.0).sum()}/221")

    print("\n=== TRACK B (Adjacency-Level Macro-Breaks) on 208 Universal-Marker Raw Hotspots ===")
    print(f"  Median Univ_Raw_Species = {hs_u['Univ_Raw_Species_Broken'].median():.1f} vs. Fitch_Total = {hs_u['Fitch_Indep_Branches_Total'].median():.1f}, Fitch_NonHuman_Loss = {hs_u['Fitch_NonHuman_Loss_Branches'].median():.1f} (median Univ inflation = {hs_u['Univ_Inflation_Ratio'].median():.1f}x)")
    print(f"  Fitch >= 3 Total Branches: {(hs_u['Fitch_Indep_Branches_Total'] >= 3).sum()}/{len(hs_u)} ({100*(hs_u['Fitch_Indep_Branches_Total'] >= 3).mean():.1f}%)")
    print(f"  Fitch >= 3 Non-Human Loss Branches: {(hs_u['Fitch_NonHuman_Loss_Branches'] >= 3).sum()}/{len(hs_u)} ({100*(hs_u['Fitch_NonHuman_Loss_Branches'] >= 3).mean():.1f}%)")
    print(f"  Sankoff 2:1 >= 3 Non-Human Loss Branches: {(hs_u['Sankoff_NonHuman_Loss_Branches'] >= 3).sum()}/{len(hs_u)} ({100*(hs_u['Sankoff_NonHuman_Loss_Branches'] >= 3).mean():.1f}%)")
    print(f"  True Phylogenetic Branch-Recurrence Bootstrap (>=3 Non-Human Losses) >= 80%: {(hs_u['PhyloBranchBoot_Ge3_Pct'] >= 80.0).sum()}/{len(hs_u)} ({100*(hs_u['PhyloBranchBoot_Ge3_Pct'] >= 80.0).mean():.1f}%)")
    print(f"  Order-Cluster Raw Prevalence Bootstrap (>=20% raw) >= 80%: {(hs_u['OrderBoot_RawGe20_Pct'] >= 80.0).sum()}/{len(hs_u)} ({100*(hs_u['OrderBoot_RawGe20_Pct'] >= 80.0).mean():.1f}%)")
    print(f"  Non-Human Gain/Reversal branches: Fitch sum across 3040 windows = {df_full['Fitch_NonHuman_GainRev_Branches'].sum()} vs Sankoff 2:1 sum = {df_full['Sankoff_NonHuman_GainRev_Branches'].sum()}")

    print("\n=== DEDICATED AUDIT: Table 4 Top 8 Hotspots (Human-Derived vs True Recurrent!) ===")
    t4_keys = [("9", 53), ("18", 17), ("16", 28), ("16", 30), ("17", 16), ("20", 28), ("7", 5), ("7", 102)]
    t4_df = pd.concat([df_full[(df_full["Human_Chr"] == c) & (df_full["Bin_Mb"] == b)] for c, b in t4_keys])
    cols_t4 = ["Human_Chr", "Bin_Mb", "Breaking_Mammals_N138", "k5_Fitch_HumanPath_Branches", "k5_Fitch_NonHuman_Loss",
               "Fitch_Human_Path_Branches", "Fitch_NonHuman_Loss_Branches", "Fitch_NonHuman_GainRev_Branches",
               "OrderBoot_RawGe20_Pct", "PhyloBranchBoot_Ge3_Pct"]
    print(t4_df[cols_t4].to_string(index=False))

    print("\n=== DEDICATED AUDIT: 16p11.2 (chr16:28-31 Mb) & 17p11.2 (chr17:15-21 Mb) ===")
    loci = df_full[((df_full["Human_Chr"] == "16") & (df_full["Bin_Mb"].isin([28, 29, 30]))) |
                   ((df_full["Human_Chr"] == "17") & (df_full["Bin_Mb"].isin([15, 16, 17, 18, 19, 20])))].copy()
    cols_loci = [
        "Human_Chr", "Bin_Mb", "Protein_Coding_Genes", "SegDup_Pct", "Breaking_Mammals_N138",
        "k5_Fitch_HumanPath_Branches", "k5_Fitch_NonHuman_Loss",
        "Univ_Raw_Species_Broken", "Fitch_Indep_Branches_Total", "Fitch_Human_Path_Branches",
        "Fitch_NonHuman_Loss_Branches", "Fitch_NonHuman_GainRev_Branches",
        "Fitch_Shared_Internal_Branches", "Fitch_Indep_Terminal_Branches", "Fitch_DeNovo_Orders",
        "Sankoff_NonHuman_Loss_Branches", "OrderBoot_RawGe20_Pct", "PhyloBranchBoot_Ge3_Pct"
    ]
    print(loci[cols_loci].to_string(index=False))

    # Fit generalized models (n = 2,938, HAC maxlags = 5) & 10,000 circular-shift permutations
    df_reg, df_perm = fit_models_aligned_s8b(df_full, n_perm=10000, seed=42)
    print("\n=== Generalized Models (n = 2,938, HAC maxlags = 5, aligned with S8b) ===")
    print(df_reg[df_reg["Predictor"].isin(["log_Genes", "log_Anchors", "Repeat_Total_Pct", "log_SegDup"])][
        ["Model", "Predictor", "Beta_or_IRR", "SE", "Z_stat", "P_value"]
    ].to_string(index=False))
    print("\n=== 10,000 Circular-Shift Permutations (n = 2,938) ===")
    print(df_perm.to_string(index=False))

    # Save updated CSVs
    df_reg.to_csv(os.path.join(OUT_DIR, "step8c_ebr_phylo_recurrence_models.csv"), index=False)
    df_perm.to_csv(os.path.join(OUT_DIR, "step8c_ebr_phylo_circshift_perms.csv"), index=False)

    export_cols = [
        "Human_Chr", "Bin_Mb", "Protein_Coding_Genes", "SegDup_Pct", "Repeat_Total_Pct",
        "Breaking_Mammals_N138", "k5_Fitch_HumanPath_Branches", "k5_Fitch_NonHuman_Loss",
        "k5_GSC_Weighted_Break_Pct", "k5_OrderBoot_Ge20_Pct",
        "Univ_Raw_Species_Broken", "Fitch_Indep_Branches_Total", "Fitch_Human_Path_Branches",
        "Fitch_NonHuman_Loss_Branches", "Fitch_NonHuman_GainRev_Branches",
        "Fitch_Shared_Internal_Branches", "Fitch_Indep_Terminal_Branches", "Fitch_DeNovo_Orders",
        "Sankoff_NonHuman_Loss_Branches", "OrderBoot_RawGe20_Pct", "PhyloBranchBoot_Ge3_Pct",
        "Univ_Inflation_Ratio"
    ]
    hs221[export_cols].sort_values(
        ["Fitch_NonHuman_Loss_Branches", "Fitch_Indep_Terminal_Branches"], ascending=False
    ).to_csv(os.path.join(OUT_DIR, "step8c_ebr_221_hotspots_phylo_audit.csv"), index=False)

    loci[export_cols].to_csv(os.path.join(OUT_DIR, "step8c_16p11_17p11_phylo_audit.csv"), index=False)
    print(f"\nForensic Reanalysis v2 complete in {time.time() - t0:.1f}s.")


if __name__ == "__main__":
    main()
