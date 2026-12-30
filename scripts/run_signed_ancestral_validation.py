#!/usr/bin/env python3
"""
Independent Validation of Reference-Free Ancestral Karyotype Reconstruction (Critique #3)
========================================================================================
Implements:
  Part A: Explicit Signed-Extremity Encoding (g_tail, g_head) using real Strand (+/-) across
          all 139 assembly-clean mammalian genomes (277 nodes of Upham et al. 2019 tree),
          comparing 4 reconstruction approaches:
            1. Unsigned Marker Fitch Parsimony (original baseline, reproduced & verified)
            2. Signed-Extremity Fitch Parsimony (1:1 symmetric)
            3. Signed-Extremity Sankoff / Dollo-Weighted Parsimony (2:1 gain:loss penalty)
            4. Signed-Extremity DESCHRAMBLER / MGRA-Style Conflict-Free Linear CAR Assembly
               (enforcing degree <= 1 per extremity and acyclic linear chromosomes)
          Evaluates both Macro-scale breaks (>= 1 Mb or inter-chromosomal) and All Signed
          breaks (including local/single-gene inversions) under Pagel's lambda PGLS.

  Part B: Missing-Marker Ambiguous-State {0, 1} Rule Validation:
          Compares (i) Strict 100%-Present Universal Core (3,559 genes, 139/139 genomes,
          0.00% missingness), (ii) Default {0, 1} Ambiguous Rule (13,996 genes, 1.67% missing),
          and (iii) Naive Missing-as-Absent (0) Rule (quantifying false-break inflation).

  Part C: Simulated Known-Truth Multichromosomal Rearrangement Benchmark:
          20 independent signed multichromosomal evolutions (G = 2,000 genes, C = 22 linear
          chromosomes; 65% inversions, 25% balanced translocations, 5% fissions, 5% fusions;
          1.67% empirical leaf marker missingness) along the exact 139-leaf Upham et al. (2019)
          phylogeny (5,540 simulated genomes). Benchmarks Adjacency Precision, Recall, F1, and
          reconstructed-vs-true break correlations (r, rho) across all reconstructors.
"""

import os
import sys
import math
import time
import numpy as np
import pandas as pd
from collections import defaultdict
from scipy import stats, optimize, linalg

BASE_DIR = "."
OUT_DIR = os.path.join(BASE_DIR, "data")
MID_DIR = os.path.join(BASE_DIR, "intermediate")
COORD_DIR = os.path.join(MID_DIR, "step3_coords")
NWK_PATH = os.path.join(OUT_DIR, "mammals_pruned_upham2019.nwk")
MASTER_PATH = os.path.join(OUT_DIR, "species_master_table_qc.csv")
S7C_PATH = os.path.join(OUT_DIR, "step7c_ancestral_karyotype_and_branch_metrics.csv")
S7C_PGLS_PATH = os.path.join(OUT_DIR, "step7c_ancestral_pgls_sensitivity.csv")

# ---------------------------------------------------------------------------
# 1. Self-contained Newick Parser & Tree Utilities
# ---------------------------------------------------------------------------
class Node:
    __slots__ = ("id", "name", "length", "parent", "children", "depth", "is_leaf")
    def __init__(self, name="", length=0.0):
        self.id = -1
        self.name = name
        self.length = length
        self.parent = None
        self.children = []
        self.depth = 0.0
        self.is_leaf = True

def parse_newick(s):
    s = s.strip()
    if s.endswith(";"):
        s = s[:-1]
    idx = 0
    n = len(s)

    def parse_subtree():
        nonlocal idx
        node = Node()
        if idx < n and s[idx] == "(":
            node.is_leaf = False
            idx += 1
            while True:
                child = parse_subtree()
                child.parent = node
                node.children.append(child)
                if idx < n and s[idx] == ",":
                    idx += 1
                elif idx < n and s[idx] == ")":
                    idx += 1
                    break
                else:
                    raise ValueError(f"Unexpected char at {idx}: {s[idx:idx+10]}")
        # read name
        start = idx
        while idx < n and s[idx] not in ":,()":
            idx += 1
        node.name = s[start:idx].strip().strip("'\"")
        # read length
        if idx < n and s[idx] == ":":
            idx += 1
            start = idx
            while idx < n and s[idx] not in ",()":
                idx += 1
            node.length = float(s[start:idx].strip())
        return node

    root = parse_subtree()
    return root

def prune_tree(root, keep_leaves):
    """Prune tree in place to keep only leaves in keep_leaves (collapsing degree-1 nodes)."""
    def _prune(node):
        if not node.children:
            return node if node.name in keep_leaves else None
        kept = []
        for ch in node.children:
            res = _prune(ch)
            if res is not None:
                kept.append(res)
        if len(kept) == 0:
            return None
        if len(kept) == 1:
            only = kept[0]
            only.length += node.length
            return only
        node.children = kept
        for ch in kept:
            ch.parent = node
        node.is_leaf = False
        return node

    new_root = _prune(root)
    new_root.parent = None
    new_root.length = 0.0
    return new_root

def index_tree(root):
    """Assign post-order IDs (0..N-1, root = N-1), compute depths, return lists."""
    postorder = []
    def dfs(node, d):
        node.depth = d
        node.is_leaf = (len(node.children) == 0)
        for ch in node.children:
            dfs(ch, d + ch.length)
        node.id = len(postorder)
        postorder.append(node)
    dfs(root, 0.0)
    return postorder

def get_leaves(node):
    if node.is_leaf:
        return [node]
    out = []
    for ch in node.children:
        out.extend(get_leaves(ch))
    return out

def find_mrca(root, target_names):
    """Find MRCA node of a set of leaf names."""
    target_set = set(target_names)
    best = [None]
    def dfs(node):
        if node.is_leaf:
            return 1 if node.name in target_set else 0
        cnt = sum(dfs(ch) for ch in node.children)
        if cnt == len(target_set) and best[0] is None:
            best[0] = node
        return cnt
    dfs(root)
    return best[0]

def compute_vcv(root, species_order):
    """Compute phylogenetic variance-covariance matrix V for species_order."""
    leaf_map = {lf.name: lf for lf in get_leaves(root)}
    # Precompute ancestor paths to root
    anc_paths = {}
    for sp in species_order:
        nd = leaf_map[sp]
        path = {}
        cur = nd
        while cur is not None:
            path[cur.id] = cur.depth
            cur = cur.parent
        anc_paths[sp] = path

    n = len(species_order)
    V = np.zeros((n, n), dtype=np.float64)
    for i, s1 in enumerate(species_order):
        p1 = anc_paths[s1]
        V[i, i] = leaf_map[s1].depth
        for j in range(i + 1, n):
            p2 = anc_paths[species_order[j]]
            # deepest shared ancestor
            shared = max(p1[k] for k in p1 if k in p2)
            V[i, j] = shared
            V[j, i] = shared
    return V

# ---------------------------------------------------------------------------
# 2. Exact Pagel's Lambda PGLS & Naive OLS
# ---------------------------------------------------------------------------
def fit_ols(y, X):
    n, p = X.shape
    beta, _, _, _ = linalg.lstsq(X, y)
    resid = y - X @ beta
    s2 = float(resid @ resid) / (n - p)
    cov = s2 * linalg.inv(X.T @ X)
    se = np.sqrt(np.diag(cov))
    tval = beta[1] / se[1]
    pval = float(2.0 * stats.t.sf(abs(tval), df=n - p))
    return float(beta[1]), float(se[1]), pval

def fit_pgls_lambda(y, X, V):
    n, p = X.shape
    diag_V = np.diag(np.diag(V))

    def neg_loglik(lam):
        C = lam * V + (1.0 - lam) * diag_V
        try:
            L = linalg.cholesky(C, lower=True)
        except linalg.LinAlgError:
            return 1e12
        logdet = 2.0 * np.sum(np.log(np.diag(L)))
        # Solve L * Z = X and L * z = y
        Z = linalg.solve_triangular(L, X, lower=True)
        z = linalg.solve_triangular(L, y, lower=True)
        beta, _, _, _ = linalg.lstsq(Z, z)
        r = z - Z @ beta
        s2_ml = float(r @ r) / n
        if s2_ml <= 0:
            return 1e12
        return 0.5 * (n * math.log(2.0 * math.pi * s2_ml) + logdet + n)

    res = optimize.minimize_scalar(neg_loglik, bounds=(0.0, 1.0), method="bounded", options={"xatol": 1e-6})
    cand = [(res.fun, float(res.x)), (neg_loglik(0.0), 0.0), (neg_loglik(1.0), 1.0)]
    _, lam_hat = min(cand, key=lambda t: t[0])

    C = lam_hat * V + (1.0 - lam_hat) * diag_V
    L = linalg.cholesky(C, lower=True)
    Z = linalg.solve_triangular(L, X, lower=True)
    z = linalg.solve_triangular(L, y, lower=True)
    beta, _, _, _ = linalg.lstsq(Z, z)
    r = z - Z @ beta
    s2 = float(r @ r) / (n - p)
    cov = s2 * linalg.inv(Z.T @ Z)
    se = np.sqrt(np.diag(cov))
    tval = beta[1] / se[1]
    pval = float(2.0 * stats.t.sf(abs(tval), df=n - p))
    ci_lo = beta[1] - 1.96 * se[1]
    ci_hi = beta[1] + 1.96 * se[1]
    return lam_hat, float(beta[1]), float(se[1]), ci_lo, ci_hi, pval

# ---------------------------------------------------------------------------
# 3. Vectorized Tree Parsimony & Linear CAR Engines
# ---------------------------------------------------------------------------
def fitch_parsimony_vectorized(postorder, leaf_states):
    """
    Exact two-pass Fitch parsimony across M binary characters simultaneously.
    leaf_states: dict[node_id -> np.ndarray(M, dtype=np.uint8)]
                 bitmask encoding: 1 = {0}, 2 = {1}, 3 = {0, 1} (ambiguous)
    Returns:
      states: np.ndarray(num_nodes, M, dtype=np.uint8) with resolved 0 or 1 at every node.
    """
    N = len(postorder)
    M = next(iter(leaf_states.values())).shape[0]
    down = np.zeros((N, M), dtype=np.uint8)

    # Bottom-up pass
    for nd in postorder:
        if nd.is_leaf:
            down[nd.id] = leaf_states[nd.id]
        else:
            # binary or multifurcating
            c0 = down[nd.children[0].id]
            c1 = down[nd.children[1].id]
            inter = c0 & c1
            res = np.where(inter != 0, inter, c0 | c1)
            for ch in nd.children[2:]:
                cx = down[ch.id]
                inter = res & cx
                res = np.where(inter != 0, inter, res | cx)
            down[nd.id] = res

    # Top-down pass (resolve root ambiguity {0,1} -> 1 if bit 2 set? Wait: standard Fitch
    # resolves root tie {0,1} to 0 or 1; let's check both and match original!)
    # Let's return both bitmask `down` and resolved `up` (root {0,1} -> 0 by default, or configurable)
    resolved = np.zeros((N, M), dtype=np.uint8)
    root = postorder[-1]
    # Root: bit 2 -> 1 if down==2 else 0 (conservative: only state 1 if unambiguously {1})
    # Wait: let's check whether original step7c resolved root {0,1} to 0 or 1!
    resolved[root.id] = (down[root.id] == 2).astype(np.uint8)

    for nd in reversed(postorder[:-1]):
        p_val = resolved[nd.parent.id]  # 0 or 1
        p_bit = np.where(p_val == 1, np.uint8(2), np.uint8(1))
        d = down[nd.id]
        # If parent state is in node's set, inherit parent state; else if d==2 -> 1 else 0
        has_p = (d & p_bit) != 0
        resolved[nd.id] = np.where(has_p, p_val, (d == 2).astype(np.uint8))

    return resolved, down

def sankoff_weighted_parsimony_vectorized(postorder, leaf_states, gain_cost=2.0, loss_cost=1.0):
    """
    Exact Sankoff / Dollo-weighted parsimony across M binary characters.
    c(0 -> 1) = gain_cost (e.g., 2.0), c(1 -> 0) = loss_cost (e.g., 1.0).
    leaf_states bitmask: 1 = {0}, 2 = {1}, 3 = {0, 1} (ambiguous: cost 0 for both).
    """
    N = len(postorder)
    M = next(iter(leaf_states.values())).shape[0]
    INF = np.float32(1e6)
    cost0 = np.zeros((N, M), dtype=np.float32)
    cost1 = np.zeros((N, M), dtype=np.float32)

    # Bottom-up DP
    for nd in postorder:
        if nd.is_leaf:
            st = leaf_states[nd.id]
            cost0[nd.id] = np.where(st == 2, INF, np.float32(0.0))
            cost1[nd.id] = np.where(st == 1, INF, np.float32(0.0))
        else:
            c0_acc = np.zeros(M, dtype=np.float32)
            c1_acc = np.zeros(M, dtype=np.float32)
            for ch in nd.children:
                ch0 = cost0[ch.id]
                ch1 = cost1[ch.id]
                # Parent 0 -> child 0 (0) or child 1 (+gain_cost)
                c0_acc += np.minimum(ch0, ch1 + gain_cost)
                # Parent 1 -> child 1 (0) or child 0 (+loss_cost)
                c1_acc += np.minimum(ch1, ch0 + loss_cost)
            cost0[nd.id] = c0_acc
            cost1[nd.id] = c1_acc

    # Top-down traceback
    resolved = np.zeros((N, M), dtype=np.uint8)
    root = postorder[-1]
    # Strict minimum cost at root (ties broken conservatively to 0, matching Fitch)
    resolved[root.id] = (cost1[root.id] < cost0[root.id]).astype(np.uint8)

    for nd in reversed(postorder[:-1]):
        p_val = resolved[nd.parent.id]
        # Total cost if child = 0 vs child = 1 given parent state
        tr0 = np.where(p_val == 0, np.float32(0.0), np.float32(loss_cost))
        tr1 = np.where(p_val == 1, np.float32(0.0), np.float32(gain_cost))
        tot0 = cost0[nd.id] + tr0
        tot1 = cost1[nd.id] + tr1
        # Tie breaks toward parent state
        resolved[nd.id] = np.where(tot1 < tot0, np.uint8(1),
                          np.where(tot0 < tot1, np.uint8(0), p_val))

    return resolved, cost0, cost1

def build_linear_cars_at_node(adj_list, present_mask, weights):
    """
    DESCHRAMBLER / MGRA-style conflict-free linear CAR assembly at a single ancestral node.
    adj_list: list of signed adjacencies ((g1, e1), (g2, e2))
    present_mask: boolean array of length M
    weights: float array of length M (phylogenetic support weights)
    Enforces:
      1. Degree <= 1 per gene extremity (g, e)
      2. Acyclic gene-level graph (no circular chromosomes)
    Returns:
      accepted_mask (bool array of len M), n_degree_conflicts, n_cycle_conflicts, n_cars
    """
    idxs = np.flatnonzero(present_mask)
    if len(idxs) == 0:
        return np.zeros(len(adj_list), dtype=bool), 0, 0, 0

    # Sort candidate adjacencies by descending support weight (deterministic tie-break by index)
    order = idxs[np.argsort(-weights[idxs], kind="mergesort")]

    used_ext = set()
    # Union-find over genes to forbid cycles (circular chromosomes)
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            parent[x] = parent.get(parent[x], parent[x])
            x = parent[x]
        return x

    accepted = np.zeros(len(adj_list), dtype=bool)
    deg_conflicts = 0
    cyc_conflicts = 0
    genes_touched = set()

    for idx in order:
        (g1, e1), (g2, e2) = adj_list[idx]
        if (g1, e1) in used_ext or (g2, e2) in used_ext:
            deg_conflicts += 1
            continue
        r1 = find(g1)
        r2 = find(g2)
        if r1 == r2:
            cyc_conflicts += 1
            continue
        # Accept edge
        used_ext.add((g1, e1))
        used_ext.add((g2, e2))
        parent[r1] = r2
        accepted[idx] = True
        genes_touched.add(g1)
        genes_touched.add(g2)

    # Number of linear CARs among touched genes = number of connected components
    roots = {find(g) for g in genes_touched}
    return accepted, deg_conflicts, cyc_conflicts, len(roots)

def compute_descendant_support_weights(postorder, leaf_states):
    """
    For every node u and every adjacency m, compute descendant support fraction:
    (# descendant leaves with state 1) / max(1, # descendant leaves with non-ambiguous state).
    """
    N = len(postorder)
    M = next(iter(leaf_states.values())).shape[0]
    cnt1 = np.zeros((N, M), dtype=np.float32)
    cnt_obs = np.zeros((N, M), dtype=np.float32)
    for nd in postorder:
        if nd.is_leaf:
            st = leaf_states[nd.id]
            cnt1[nd.id] = (st == 2).astype(np.float32)
            cnt_obs[nd.id] = (st != 3).astype(np.float32)
        else:
            for ch in nd.children:
                cnt1[nd.id] += cnt1[ch.id]
                cnt_obs[nd.id] += cnt_obs[ch.id]
    with np.errstate(divide="ignore", invalid="ignore"):
        frac = np.where(cnt_obs > 0, cnt1 / cnt_obs, 0.0)
    return frac, cnt1

# ---------------------------------------------------------------------------
# 4. Data Loading & Extraction of Unsigned / Signed Adjacencies
# ---------------------------------------------------------------------------
def load_real_dataset():
    master = pd.read_csv(MASTER_PATH)
    s7c = pd.read_csv(S7C_PATH)
    m139 = master[master["Species"].isin(s7c["Species"])].copy().reset_index(drop=True)

    # Parse and prune Upham tree to 139 species
    with open(NWK_PATH) as f:
        nwk_str = f.read().strip()
    root_raw = parse_newick(nwk_str)
    # Match species names (tree uses underscores)
    sp_to_tree = {sp: sp.replace(" ", "_") for sp in m139["Species"]}
    tree_to_sp = {v: k for k, v in sp_to_tree.items()}
    root = prune_tree(root_raw, set(sp_to_tree.values()))
    postorder = index_tree(root)
    # Rename leaves back to space-separated species names
    for nd in postorder:
        if nd.is_leaf:
            nd.name = tree_to_sp[nd.name]

    euth_species = m139[m139["Clade_Group"] == "Eutheria"]["Species"].tolist()
    euth_mrca = find_mrca(root, euth_species)
    print(f"Tree pruned: {len(postorder)} nodes ({sum(nd.is_leaf for nd in postorder)} leaves), "
          f"Root height={get_leaves(root)[0].depth:.2f} Myr, "
          f"Eutheria MRCA depth={euth_mrca.depth:.2f} Myr (age={get_leaves(root)[0].depth - euth_mrca.depth:.2f} Myr)")

    # Load all 139 coordinate files
    sp_coords = {}
    gene_counts = defaultdict(int)
    proto_genes = set()
    meta_counts = defaultdict(int)
    clade_map = dict(zip(m139["Species"], m139["Clade_Group"]))

    for _, row in m139.iterrows():
        sp = row["Species"]
        acc = row["RefSeq_Accession"]
        p = os.path.join(COORD_DIR, f"{acc}.tsv")
        df = pd.read_csv(p, sep="\t", usecols=["Human_GeneID", "Chromosome", "Start", "End", "Strand"])
        # Sort by Chromosome, Start
        df = df.sort_values(["Chromosome", "Start"], kind="mergesort").reset_index(drop=True)
        sp_coords[sp] = df
        gids = df["Human_GeneID"].unique()
        cl = clade_map[sp]
        for g in gids:
            gene_counts[g] += 1
            if cl == "Prototheria":
                proto_genes.add(g)
            elif cl == "Metatheria":
                meta_counts[g] += 1

    univ90 = sorted([g for g, c in gene_counts.items() if c >= 125 and g in proto_genes and meta_counts[g] >= 3])
    core100 = sorted([g for g, c in gene_counts.items() if c == len(m139)])
    print(f"Universal >=90% markers: {len(univ90)} | Strict 100% core (139/139): {len(core100)}")
    return m139, s7c, root, postorder, euth_mrca, sp_coords, univ90, core100

def extract_adjacencies(sp_coords, marker_set, signed=True):
    """
    Extract consecutive marker adjacencies per species on marker_set.
    If signed=True: adjacency is canonical tuple of two signed extremities:
      ((g1, right_ext), (g2, left_ext)) sorted, where 0=tail, 1=head.
      For '+': left=0 (tail), right=1 (head).
      For '-': left=1 (head), right=0 (tail).
    If signed=False: adjacency is canonical sorted tuple (g1, g2).
    Also stores per-species gene placement map: sp -> dict[gene -> (chrom, mid_pos)]
    """
    mset = set(marker_set)
    sp_adjs = {}
    sp_pos = {}
    adj_freq = defaultdict(int)

    for sp, df in sp_coords.items():
        sub = df[df["Human_GeneID"].isin(mset)]
        gids = sub["Human_GeneID"].values
        chroms = sub["Chromosome"].values
        starts = sub["Start"].values
        ends = sub["End"].values
        strands = sub["Strand"].values

        pos_map = {}
        adjs = set()
        n = len(gids)
        for i in range(n):
            g = int(gids[i])
            pos_map[g] = (chroms[i], 0.5 * (starts[i] + ends[i]))
            if i + 1 < n and chroms[i] == chroms[i + 1]:
                g2 = int(gids[i + 1])
                if signed:
                    e1 = 1 if strands[i] == "+" else 0       # right extremity of g
                    e2 = 0 if strands[i + 1] == "+" else 1   # left extremity of g2
                    a = ((g, e1), (g2, e2)) if (g, e1) < (g2, e2) else ((g2, e2), (g, e1))
                else:
                    a = (g, g2) if g < g2 else (g2, g)
                adjs.add(a)
        sp_adjs[sp] = adjs
        sp_pos[sp] = pos_map
        for a in adjs:
            adj_freq[a] += 1

    # Informative adjacencies: observed in >= 2 genomes
    inf_adjs = sorted([a for a, c in adj_freq.items() if c >= 2])
    return inf_adjs, sp_adjs, sp_pos

def build_leaf_state_matrix(postorder, inf_adjs, sp_adjs, sp_pos, signed=True, missing_as_absent=False):
    """Build bitmask leaf_states: 1={0}, 2={1}, 3={0,1} (or 1 if missing_as_absent)."""
    M = len(inf_adjs)
    # Pre-extract gene pairs
    if signed:
        g1_arr = [a[0][0] for a in inf_adjs]
        g2_arr = [a[1][0] for a in inf_adjs]
    else:
        g1_arr = [a[0] for a in inf_adjs]
        g2_arr = [a[1] for a in inf_adjs]

    adj_to_idx = {a: i for i, a in enumerate(inf_adjs)}
    leaf_states = {}
    miss_code = np.uint8(1) if missing_as_absent else np.uint8(3)

    for nd in postorder:
        if not nd.is_leaf:
            continue
        sp = nd.name
        pos = sp_pos[sp]
        adjs = sp_adjs[sp]
        st = np.full(M, np.uint8(1), dtype=np.uint8)  # default absent {0}
        # Mark missing flanking genes
        for i in range(M):
            if (g1_arr[i] not in pos) or (g2_arr[i] not in pos):
                st[i] = miss_code
        # Mark present adjacencies
        for a in adjs:
            idx = adj_to_idx.get(a)
            if idx is not None:
                st[idx] = np.uint8(2)
        leaf_states[nd.id] = st
    return leaf_states

def score_species_breaks(postorder, euth_mrca, root, inf_adjs, sp_adjs, sp_pos, node_states, signed=True):
    """
    Compute per-species break counts from:
      - Ancestral Placental (euth_mrca)
      - Ancestral Mammalian (root)
      - Immediate Parent (terminal branch)
    Computes BOTH:
      1. Macro-scale breaks (both markers placed, adj absent, diff chrom OR >= 1 Mb apart)
      2. All breaks (both markers placed, adj absent, regardless of distance - includes local inversions)
    """
    euth_idx = np.flatnonzero(node_states[euth_mrca.id] == 1)
    mamm_idx = np.flatnonzero(node_states[root.id] == 1)

    def count_breaks(sp, anc_indices):
        pos = sp_pos[sp]
        adjs = sp_adjs[sp]
        macro_b = 0
        all_b = 0
        for idx in anc_indices:
            a = inf_adjs[idx]
            if a in adjs:
                continue
            g1, g2 = (a[0][0], a[1][0]) if signed else a
            p1 = pos.get(g1)
            p2 = pos.get(g2)
            if p1 is None or p2 is None:
                continue
            all_b += 1
            if p1[0] != p2[0] or abs(p1[1] - p2[1]) >= 1_000_000.0:
                macro_b += 1
        return macro_b, all_b

    rows = []
    for nd in postorder:
        if not nd.is_leaf:
            continue
        sp = nd.name
        par_idx = np.flatnonzero(node_states[nd.parent.id] == 1)
        e_mac, e_all = count_breaks(sp, euth_idx)
        m_mac, m_all = count_breaks(sp, mamm_idx)
        t_mac, t_all = count_breaks(sp, par_idx)
        tbl = nd.length
        rows.append({
            "Species": sp,
            "TBL": tbl,
            "AncEuth_Macro": e_mac,
            "AncEuth_All": e_all,
            "AncMamm_Macro": m_mac,
            "AncMamm_All": m_all,
            "Term_Macro": t_mac,
            "Term_All": t_all,
            "TermRate_Macro": t_mac / tbl if tbl > 0 else np.nan,
            "TermRate_All": t_all / tbl if tbl > 0 else np.nan,
        })
    return pd.DataFrame(rows)

def run_pgls_battery(df_breaks, m139, root, method_label, scale_tag="Macro"):
    """Run Pagel's lambda PGLS & OLS on n=126 (non-human Eutheria) and n=127 (+Homo sapiens)."""
    merged = m139.merge(df_breaks, on="Species", how="inner")
    results = []

    cohorts = [
        ("Primary Strict-QC Non-Human Eutheria", merged[(merged["Primary_Eutherian_Cohort"] == True) & (merged["Species"] != "Homo sapiens")].copy()),
        ("Primary Strict-QC Eutheria + Homo sapiens", merged[(merged["Primary_Eutherian_Cohort"] == True) | (merged["Species"] == "Homo sapiens")].copy()),
    ]

    for cname, sub in cohorts:
        sub = sub.reset_index(drop=True)
        n = len(sub)
        V = compute_vcv(root, sub["Species"].tolist())
        log_life = np.log10(sub["AnAge_Max_Longevity_Yrs"].values)
        log_mass = np.log10(sub["AnAge_Adult_Weight_g"].values)
        log_lq = np.log10(sub["Longevity_Quotient_LQ"].values)
        log_n50 = np.log10(sub["Contig_N50_Mb"].values)
        log_tbl = np.log10(sub["TBL"].values)

        col_euth = f"AncEuth_{scale_tag}"
        col_mamm = f"AncMamm_{scale_tag}"
        col_term = f"Term_{scale_tag}"
        col_rate = f"TermRate_{scale_tag}"

        specs = [
            ("Ancestral Placental ~ Life + Mass + N50", np.log10(sub[col_euth].values + 1.0), np.column_stack([np.ones(n), log_life, log_mass, log_n50])),
            ("Ancestral Placental ~ LQ + N50", np.log10(sub[col_euth].values + 1.0), np.column_stack([np.ones(n), log_lq, log_n50])),
            ("Ancestral Mammalia ~ Life + Mass + N50", np.log10(sub[col_mamm].values + 1.0), np.column_stack([np.ones(n), log_life, log_mass, log_n50])),
            ("Ancestral Mammalia ~ LQ + N50", np.log10(sub[col_mamm].values + 1.0), np.column_stack([np.ones(n), log_lq, log_n50])),
            ("Terminal-Branch Breaks ~ Life + Mass + TBL + N50", np.log10(sub[col_term].values + 1.0), np.column_stack([np.ones(n), log_life, log_mass, log_tbl, log_n50])),
            ("Terminal-Branch Breaks ~ LQ + TBL + N50", np.log10(sub[col_term].values + 1.0), np.column_stack([np.ones(n), log_lq, log_tbl, log_n50])),
            ("Terminal-Branch Rate ~ Life + Mass + N50", np.log10(sub[col_rate].values + 0.01), np.column_stack([np.ones(n), log_life, log_mass, log_n50])),
            ("Terminal-Branch Rate ~ LQ + N50", np.log10(sub[col_rate].values + 0.01), np.column_stack([np.ones(n), log_lq, log_n50])),
        ]
        # Uniform log10(y + 1) across all count outcomes for exact 0.0000 parity with step7c
        for mname, y_vec, X_mat in specs:
            ols_b, ols_se, ols_p = fit_ols(y_vec, X_mat)
            lam, pb, pse, ci_lo, ci_hi, pp = fit_pgls_lambda(y_vec, X_mat, V)
            results.append({
                "Method": method_label,
                "Break_Scale": scale_tag,
                "Cohort": cname,
                "N": n,
                "Model": mname,
                "OLS_Beta": round(ols_b, 4),
                "OLS_P": ols_p,
                "Pagel_Lambda": round(lam, 4),
                "PGLS_Beta": round(pb, 4),
                "PGLS_SE": round(pse, 4),
                "PGLS_CI95": f"{ci_lo:+.4f} to {ci_hi:+.4f}",
                "PGLS_P": pp,
            })
    return pd.DataFrame(results)

# ---------------------------------------------------------------------------
# 5. Part C: Simulated Known-Truth Multichromosomal Rearrangement Benchmark
# ---------------------------------------------------------------------------
def simulate_signed_genome_evolution(root, postorder, euth_mrca, n_reps=20, G=2000, C=22,
                                     rate_per_myr=0.9, miss_rate=0.0167, seed=42):
    """
    Simulate known-truth signed multichromosomal rearrangements along the exact 139-leaf
    Upham et al. (2019) dated tree:
      - Root genome: G signed genes (+1..+G) distributed across C linear chromosomes.
      - Along each branch of length t Myr: Poisson(rate_per_myr * t) events:
          65% signed inversions (reversing segment & flipping gene signs)
          25% balanced reciprocal translocations (exchanging arms between 2 chromosomes)
           5% chromosome fissions
           5% chromosome fusions
      - Apply empirical missingness (miss_rate = 1.67%) independently to each leaf.
      - Reconstruct Ancestral Placental (euth_mrca), Ancestral Mammalian (root), and
        parent nodes using:
          1. Signed Fitch ({0,1} ambiguous)
          2. Signed Sankoff 2:1 ({0,1} ambiguous)
          3. Signed DESCHRAMBLER/MGRA-Style Linear CARs
          4. Signed Fitch (Naive Missing = 0)
          5. Unsigned Fitch ({0,1} ambiguous)
      - Evaluate Precision, Recall, F1 against true ancestral signed/unsigned adjacencies
        and Spearman rho / Pearson r of reconstructed vs true break counts!
    """
    rng = np.random.default_rng(seed)

    # Initial chromosome sizes (proportional to human 1..22)
    raw_w = np.array([249,242,198,190,181,171,159,145,138,134,135,133,114,107,102,90,83,80,59,64,47,51], dtype=float)
    sizes = np.maximum(20, np.round(raw_w / raw_w.sum() * G).astype(int))
    diff = G - sizes.sum()
    sizes[0] += diff

    def make_root_genome():
        chroms = []
        cur = 1
        for sz in sizes:
            chroms.append(np.arange(cur, cur + sz, dtype=np.int32))
            cur += sz
        return chroms

    def apply_event(chroms):
        r = rng.random()
        nc = len(chroms)
        if r < 0.65:
            # Signed inversion
            valid = [i for i, c in enumerate(chroms) if len(c) >= 2]
            if not valid:
                return chroms
            ci = valid[rng.integers(len(valid))]
            c = chroms[ci]
            L = len(c)
            a, b = sorted(rng.choice(L + 1, size=2, replace=False))
            if b - a == 0:
                return chroms
            # Flip segment [a:b] and negate signs
            new_c = c.copy()
            new_c[a:b] = -c[a:b][::-1]
            chroms[ci] = new_c
        elif r < 0.90 and nc >= 2:
            # Balanced reciprocal translocation
            i, j = rng.choice(nc, size=2, replace=False)
            c1, c2 = chroms[i], chroms[j]
            if len(c1) < 2 or len(c2) < 2:
                return chroms
            p1 = rng.integers(1, len(c1))
            p2 = rng.integers(1, len(c2))
            if rng.random() < 0.5:
                n1 = np.concatenate([c1[:p1], c2[p2:]])
                n2 = np.concatenate([c2[:p2], c1[p1:]])
            else:
                n1 = np.concatenate([c1[:p1], -c2[:p2][::-1]])
                n2 = np.concatenate([-c1[p1:][::-1], c2[p2:]])
            chroms[i] = n1
            chroms[j] = n2
        elif r < 0.95:
            # Fission
            valid = [i for i, c in enumerate(chroms) if len(c) >= 6]
            if not valid:
                return chroms
            ci = valid[rng.integers(len(valid))]
            c = chroms[ci]
            pt = rng.integers(3, len(c) - 2)
            chroms[ci] = c[:pt]
            chroms.append(c[pt:])
        else:
            # Fusion
            if nc <= 5:
                return chroms
            i, j = sorted(rng.choice(nc, size=2, replace=False))
            c1, c2 = chroms[i], chroms[j]
            if rng.random() < 0.5:
                c2 = -c2[::-1]
            chroms[i] = np.concatenate([c1, c2])
            chroms.pop(j)
        return chroms

    def genome_to_adjs(chroms, signed=True, drop_genes=None):
        adjs = set()
        for c in chroms:
            if drop_genes is not None:
                c = np.array([g for g in c if abs(int(g)) not in drop_genes], dtype=np.int32)
            for k in range(len(c) - 1):
                x, y = int(c[k]), int(c[k + 1])
                gx, gy = abs(x), abs(y)
                if signed:
                    e1 = 1 if x > 0 else 0
                    e2 = 0 if y > 0 else 1
                    a = ((gx, e1), (gy, e2)) if (gx, e1) < (gy, e2) else ((gy, e2), (gx, e1))
                else:
                    a = (gx, gy) if gx < gy else (gy, gx)
                adjs.add(a)
        return adjs

    euth_leaves = [nd for nd in get_leaves(euth_mrca)]
    all_leaves = [nd for nd in postorder if nd.is_leaf]

    bench_records = []
    for rep in range(n_reps):
        # Evolve top-down
        node_genomes = {root.id: make_root_genome()}
        for nd in reversed(postorder[:-1]):
            par_g = [c.copy() for c in node_genomes[nd.parent.id]]
            n_ev = rng.poisson(rate_per_myr * nd.length)
            for _ in range(n_ev):
                par_g = apply_event(par_g)
            node_genomes[nd.id] = par_g

        # True ancestral signed & unsigned adjacencies
        true_mamm_s = genome_to_adjs(node_genomes[root.id], signed=True)
        true_euth_s = genome_to_adjs(node_genomes[euth_mrca.id], signed=True)
        true_mamm_u = genome_to_adjs(node_genomes[root.id], signed=False)
        true_euth_u = genome_to_adjs(node_genomes[euth_mrca.id], signed=False)

        # True break counts per eutherian leaf (signed breaks)
        true_par_s = {nd.id: genome_to_adjs(node_genomes[nd.parent.id], signed=True) for nd in euth_leaves}
        true_leaf_s = {nd.id: genome_to_adjs(node_genomes[nd.id], signed=True) for nd in euth_leaves}

        true_euth_breaks = np.array([len(true_euth_s - true_leaf_s[nd.id]) for nd in euth_leaves], dtype=float)
        true_mamm_breaks = np.array([len(true_mamm_s - true_leaf_s[nd.id]) for nd in euth_leaves], dtype=float)
        true_term_breaks = np.array([len(true_par_s[nd.id] - true_leaf_s[nd.id]) for nd in euth_leaves], dtype=float)

        # Apply empirical leaf missingness
        obs_leaf_s = {}
        obs_leaf_u = {}
        obs_genes = {}
        adj_freq_s = defaultdict(int)
        adj_freq_u = defaultdict(int)

        for nd in all_leaves:
            drop = set(rng.choice(np.arange(1, G + 1), size=int(round(G * miss_rate)), replace=False).tolist())
            obs_genes[nd.id] = set(range(1, G + 1)) - drop
            sa = genome_to_adjs(node_genomes[nd.id], signed=True, drop_genes=drop)
            ua = genome_to_adjs(node_genomes[nd.id], signed=False, drop_genes=drop)
            obs_leaf_s[nd.id] = sa
            obs_leaf_u[nd.id] = ua
            for a in sa: adj_freq_s[a] += 1
            for a in ua: adj_freq_u[a] += 1

        inf_s = sorted([a for a, c in adj_freq_s.items() if c >= 2])
        inf_u = sorted([a for a, c in adj_freq_u.items() if c >= 2])
        idx_s = {a: i for i, a in enumerate(inf_s)}
        idx_u = {a: i for i, a in enumerate(inf_u)}

        # Build leaf state matrices
        def make_sim_states(inf_list, idx_map, obs_dict, signed_flag, miss_zero=False):
            M = len(inf_list)
            g1s = [a[0][0] if signed_flag else a[0] for a in inf_list]
            g2s = [a[1][0] if signed_flag else a[1] for a in inf_list]
            mc = np.uint8(1) if miss_zero else np.uint8(3)
            ls = {}
            for nd in all_leaves:
                og = obs_genes[nd.id]
                st = np.full(M, np.uint8(1), dtype=np.uint8)
                for i in range(M):
                    if g1s[i] not in og or g2s[i] not in og:
                        st[i] = mc
                for a in obs_dict[nd.id]:
                    ii = idx_map.get(a)
                    if ii is not None:
                        st[ii] = np.uint8(2)
                ls[nd.id] = st
            return ls

        ls_s_amb = make_sim_states(inf_s, idx_s, obs_leaf_s, True, miss_zero=False)
        ls_s_zero = make_sim_states(inf_s, idx_s, obs_leaf_s, True, miss_zero=True)
        ls_u_amb = make_sim_states(inf_u, idx_u, obs_leaf_u, False, miss_zero=False)

        # Reconstruct with 5 methods
        res_fitch_s, _ = fitch_parsimony_vectorized(postorder, ls_s_amb)
        res_sank_s, _, _ = sankoff_weighted_parsimony_vectorized(postorder, ls_s_amb, gain_cost=2.0, loss_cost=1.0)
        res_zero_s, _ = fitch_parsimony_vectorized(postorder, ls_s_zero)
        res_fitch_u, _ = fitch_parsimony_vectorized(postorder, ls_u_amb)

        # DESCHRAMBLER/MGRA-style Linear CARs at every internal node (Fitch-seeded & Sankoff 2:1-seeded)
        desc_frac, _ = compute_descendant_support_weights(postorder, ls_s_amb)
        res_car_s = res_fitch_s.copy()
        res_sank_car_s = res_sank_s.copy()
        for nd in postorder:
            if not nd.is_leaf:
                w = desc_frac[nd.id] + 0.5 * res_sank_s[nd.id]
                acc, _, _, _ = build_linear_cars_at_node(inf_s, res_fitch_s[nd.id] == 1, w)
                res_car_s[nd.id] = acc.astype(np.uint8)
                w_s = desc_frac[nd.id] + 0.5 * res_fitch_s[nd.id]
                acc_s, _, _, _ = build_linear_cars_at_node(inf_s, res_sank_s[nd.id] == 1, w_s)
                res_sank_car_s[nd.id] = acc_s.astype(np.uint8)

        # Helper to evaluate one method
        def eval_method(mname, states_arr, inf_list, obs_dict, true_euth, true_mamm, is_signed):
            rec_euth = {inf_list[i] for i in np.flatnonzero(states_arr[euth_mrca.id] == 1)}
            rec_mamm = {inf_list[i] for i in np.flatnonzero(states_arr[root.id] == 1)}

            def prf(rec, tru):
                tp = len(rec & tru)
                prec = tp / len(rec) if rec else 0.0
                reca = tp / len(tru) if tru else 0.0
                f1 = 2 * prec * reca / (prec + reca) if (prec + reca) > 0 else 0.0
                return prec, reca, f1

            ep, er, ef1 = prf(rec_euth, true_euth)
            mp, mr, mf1 = prf(rec_mamm, true_mamm)

            # Reconstructed breaks per eutherian leaf (ignoring missing genes)
            rec_e_b, rec_m_b, rec_t_b = [], [], []
            for nd in euth_leaves:
                og = obs_genes[nd.id]
                oa = obs_dict[nd.id]
                par_set = {inf_list[i] for i in np.flatnonzero(states_arr[nd.parent.id] == 1)}
                def cnt(aset):
                    c = 0
                    for a in aset:
                        if a in oa:
                            continue
                        g1, g2 = (a[0][0], a[1][0]) if is_signed else a
                        if g1 in og and g2 in og:
                            c += 1
                    return c
                rec_e_b.append(cnt(rec_euth))
                rec_m_b.append(cnt(rec_mamm))
                rec_t_b.append(cnt(par_set))

            # Compare reconstructed breaks vs TRUE signed breaks (tests whether unsigned misses inversions!)
            rho_e = stats.spearmanr(rec_e_b, true_euth_breaks).statistic
            r_e = stats.pearsonr(rec_e_b, true_euth_breaks).statistic
            rho_m = stats.spearmanr(rec_m_b, true_mamm_breaks).statistic
            r_m = stats.pearsonr(rec_m_b, true_mamm_breaks).statistic
            rho_t = stats.spearmanr(rec_t_b, true_term_breaks).statistic
            r_t = stats.pearsonr(rec_t_b, true_term_breaks).statistic
            # Bias in terminal breaks (mean(rec - true))
            term_bias = float(np.mean(np.array(rec_t_b) - true_term_breaks))

            bench_records.append({
                "Replicate": rep + 1,
                "Method": mname,
                "Euth_Precision": ep, "Euth_Recall": er, "Euth_F1": ef1,
                "Mamm_Precision": mp, "Mamm_Recall": mr, "Mamm_F1": mf1,
                "Euth_Break_Spearman": rho_e, "Euth_Break_Pearson": r_e,
                "Mamm_Break_Spearman": rho_m, "Mamm_Break_Pearson": r_m,
                "Term_Break_Spearman": rho_t, "Term_Break_Pearson": r_t,
                "Term_Break_MeanBias": term_bias,
            })

        eval_method("Signed Fitch ({0,1} Ambiguous)", res_fitch_s, inf_s, obs_leaf_s, true_euth_s, true_mamm_s, True)
        eval_method("Signed Sankoff 2:1 (Dollo-Weighted)", res_sank_s, inf_s, obs_leaf_s, true_euth_s, true_mamm_s, True)
        eval_method("Signed Linear CAR [Fitch-Seeded]", res_car_s, inf_s, obs_leaf_s, true_euth_s, true_mamm_s, True)
        eval_method("Signed Linear CAR [Sankoff 2:1-Seeded]", res_sank_car_s, inf_s, obs_leaf_s, true_euth_s, true_mamm_s, True)
        eval_method("Signed Fitch (Naive Missing = 0)", res_zero_s, inf_s, obs_leaf_s, true_euth_s, true_mamm_s, True)
        # For Unsigned Fitch, evaluate adjacency F1 against true UNSIGNED adjacencies AND break correlation against true SIGNED breaks
        eval_method("Unsigned Fitch ({0,1} Ambiguous)", res_fitch_u, inf_u, obs_leaf_u, true_euth_u, true_mamm_u, False)

    return pd.DataFrame(bench_records)

# ---------------------------------------------------------------------------
# Main Execution
# ---------------------------------------------------------------------------
def main():
    t0 = time.time()
    print("=" * 80)
    print("CRITIQUE #3: INDEPENDENT VALIDATION OF REFERENCE-FREE ANCESTRAL RECONSTRUCTION")
    print("=" * 80)

    m139, s7c, root, postorder, euth_mrca, sp_coords, univ90, core100 = load_real_dataset()

    # ------------------------------------------------------------------
    # SELF-CHECK: Reproduce Original Unsigned Fitch Baseline
    # ------------------------------------------------------------------
    print("\n--- SELF-CHECK: Reproducing Unsigned Fitch Baseline (13,996 markers) ---")
    inf_u90, sp_adjs_u90, sp_pos_u90 = extract_adjacencies(sp_coords, univ90, signed=False)
    ls_u90 = build_leaf_state_matrix(postorder, inf_u90, sp_adjs_u90, sp_pos_u90, signed=False, missing_as_absent=False)
    res_u90, _ = fitch_parsimony_vectorized(postorder, ls_u90)
    print(f"Unsigned informative adjacencies: {len(inf_u90)} (expected 22,999)")
    print(f"Unsigned AncEuth adjacencies: {int(res_u90[euth_mrca.id].sum())} (expected 13,952)")
    print(f"Unsigned AncMamm adjacencies: {int(res_u90[root.id].sum())} (expected 13,035)")
    df_u90 = score_species_breaks(postorder, euth_mrca, root, inf_u90, sp_adjs_u90, sp_pos_u90, res_u90, signed=False)
    # Check correlation with s7c
    chk = s7c.merge(df_u90, on="Species")
    max_diff_e = np.max(np.abs(chk["AncEuth_MacroBreaks"] - chk["AncEuth_Macro"]))
    max_diff_m = np.max(np.abs(chk["AncMamm_MacroBreaks"] - chk["AncMamm_Macro"]))
    max_diff_t = np.max(np.abs(chk["TermBranch_MacroBreaks"] - chk["Term_Macro"]))
    print(f"Max absolute diff vs step7c CSV -> AncEuth: {max_diff_e}, AncMamm: {max_diff_m}, Term: {max_diff_t}")

    # ------------------------------------------------------------------
    # PART A: Signed-Extremity Encoding & Method Comparison
    # ------------------------------------------------------------------
    print("\n--- PART A: Signed-Extremity Reconstruction (13,996 markers, 139 genomes) ---")
    inf_s90, sp_adjs_s90, sp_pos_s90 = extract_adjacencies(sp_coords, univ90, signed=True)
    ls_s90 = build_leaf_state_matrix(postorder, inf_s90, sp_adjs_s90, sp_pos_s90, signed=True, missing_as_absent=False)
    print(f"Signed-extremity informative adjacencies (>=2 genomes): {len(inf_s90)}")

    # Method 1: Signed Fitch (1:1)
    res_s_fitch, _ = fitch_parsimony_vectorized(postorder, ls_s90)
    # Method 2: Signed Sankoff/Dollo (2:1 gain:loss)
    res_s_sankoff, _, _ = sankoff_weighted_parsimony_vectorized(postorder, ls_s90, gain_cost=2.0, loss_cost=1.0)
    # Method 3: Signed DESCHRAMBLER / MGRA-Style Conflict-Free Linear CARs (from Fitch & from Sankoff 2:1)
    desc_frac_90, _ = compute_descendant_support_weights(postorder, ls_s90)
    res_s_car = res_s_fitch.copy()
    res_s_sank_car = res_s_sankoff.copy()
    car_stats = {}
    sank_car_stats = {}
    for nd in postorder:
        if not nd.is_leaf:
            w = desc_frac_90[nd.id] + 0.5 * res_s_sankoff[nd.id]
            acc, d_conf, c_conf, n_cars = build_linear_cars_at_node(inf_s90, res_s_fitch[nd.id] == 1, w)
            res_s_car[nd.id] = acc.astype(np.uint8)
            if nd.id in (euth_mrca.id, root.id):
                car_stats[nd.id] = (int(acc.sum()), d_conf, c_conf, n_cars)
            w_s = desc_frac_90[nd.id] + 0.5 * res_s_fitch[nd.id]
            acc_s, ds_conf, cs_conf, ns_cars = build_linear_cars_at_node(inf_s90, res_s_sankoff[nd.id] == 1, w_s)
            res_s_sank_car[nd.id] = acc_s.astype(np.uint8)
            if nd.id in (euth_mrca.id, root.id):
                sank_car_stats[nd.id] = (int(acc_s.sum()), ds_conf, cs_conf, ns_cars)

    e_fitch = int(res_s_fitch[euth_mrca.id].sum())
    m_fitch = int(res_s_fitch[root.id].sum())
    e_sank = int(res_s_sankoff[euth_mrca.id].sum())
    m_sank = int(res_s_sankoff[root.id].sum())
    e_car, e_dconf, e_cconf, e_ncars = car_stats[euth_mrca.id]
    m_car, m_dconf, m_cconf, m_ncars = car_stats[root.id]

    # Exact Jaccard agreement between Signed Fitch, Sankoff 2:1, and Linear CARs
    def jaccard(a, b):
        inter = int(np.sum((a == 1) & (b == 1)))
        union = int(np.sum((a == 1) | (b == 1)))
        return inter / union if union > 0 else 0.0

    print(f"Ancestral Placental (Eutheria):")
    print(f"  Signed Fitch:       {e_fitch} adjacencies")
    print(f"  Signed Sankoff 2:1: {e_sank} adjacencies (Jaccard vs Fitch = {jaccard(res_s_fitch[euth_mrca.id], res_s_sankoff[euth_mrca.id]):.5f})")
    print(f"  Signed Linear CARs: {e_car} adjacencies, {e_ncars} linear CARs (resolved {e_dconf} degree conflicts, {e_cconf} cycles; Jaccard vs Fitch = {jaccard(res_s_fitch[euth_mrca.id], res_s_car[euth_mrca.id]):.5f})")
    print(f"Ancestral Mammalian (Root):")
    print(f"  Signed Fitch:       {m_fitch} adjacencies")
    print(f"  Signed Sankoff 2:1: {m_sank} adjacencies (Jaccard vs Fitch = {jaccard(res_s_fitch[root.id], res_s_sankoff[root.id]):.5f})")
    print(f"  Signed Linear CARs: {m_car} adjacencies, {m_ncars} linear CARs (resolved {m_dconf} degree conflicts, {m_cconf} cycles; Jaccard vs Fitch = {jaccard(res_s_fitch[root.id], res_s_car[root.id]):.5f})")
    es_car, es_dconf, es_cconf, es_ncars = sank_car_stats[euth_mrca.id]
    ms_car, ms_dconf, ms_cconf, ms_ncars = sank_car_stats[root.id]
    print(f"  Sankoff 2:1 Linear CARs -> AncEuth: {es_car} adjs, {es_ncars} CARs (resolved {es_dconf} deg, {es_cconf} cyc) | AncMamm: {ms_car} adjs, {ms_ncars} CARs (resolved {ms_dconf} deg, {ms_cconf} cyc)")

    # Score breaks for all signed methods
    df_s_fitch = score_species_breaks(postorder, euth_mrca, root, inf_s90, sp_adjs_s90, sp_pos_s90, res_s_fitch, signed=True)
    df_s_sank = score_species_breaks(postorder, euth_mrca, root, inf_s90, sp_adjs_s90, sp_pos_s90, res_s_sankoff, signed=True)
    df_s_car = score_species_breaks(postorder, euth_mrca, root, inf_s90, sp_adjs_s90, sp_pos_s90, res_s_car, signed=True)
    df_s_sank_car = score_species_breaks(postorder, euth_mrca, root, inf_s90, sp_adjs_s90, sp_pos_s90, res_s_sank_car, signed=True)

    # Cross-method Spearman correlations across Primary Eutherian Cohort (n=126)
    p126 = set(m139[(m139["Primary_Eutherian_Cohort"] == True) & (m139["Species"] != "Homo sapiens")]["Species"])
    def sub126(df): return df[df["Species"].isin(p126)].sort_values("Species").reset_index(drop=True)
    u126, sf126, ss126, sc126 = sub126(df_u90), sub126(df_s_fitch), sub126(df_s_sank), sub126(df_s_car)

    print("\nCross-Method Spearman Correlations (n=126 Primary Eutheria):")
    for col in ["AncEuth_Macro", "AncMamm_Macro", "Term_Macro", "TermRate_Macro"]:
        r_us = stats.spearmanr(u126[col], sf126[col]).statistic
        r_fs = stats.spearmanr(sf126[col], ss126[col]).statistic
        r_fc = stats.spearmanr(sf126[col], sc126[col]).statistic
        print(f"  {col:16s}: Unsigned vs SignedFitch={r_us:.5f} | SignedFitch vs Sankoff2:1={r_fs:.5f} | SignedFitch vs LinearCAR={r_fc:.5f}")

    # Quantify local/micro inversions captured by Signed vs Unsigned
    print("\nMedian breaks across n=126 (Macro vs All Signed including local/micro inversions):")
    print(f"  Unsigned Fitch (Macro / All):    AncEuth {u126['AncEuth_Macro'].median():.1f} / {u126['AncEuth_All'].median():.1f} | Term {u126['Term_Macro'].median():.1f} / {u126['Term_All'].median():.1f}")
    print(f"  Signed Fitch   (Macro / All):    AncEuth {sf126['AncEuth_Macro'].median():.1f} / {sf126['AncEuth_All'].median():.1f} | Term {sf126['Term_Macro'].median():.1f} / {sf126['Term_All'].median():.1f}")
    print(f"  Signed Sankoff (Macro / All):    AncEuth {ss126['AncEuth_Macro'].median():.1f} / {ss126['AncEuth_All'].median():.1f} | Term {ss126['Term_Macro'].median():.1f} / {ss126['Term_All'].median():.1f}")
    print(f"  Signed LinCAR  (Macro / All):    AncEuth {sc126['AncEuth_Macro'].median():.1f} / {sc126['AncEuth_All'].median():.1f} | Term {sc126['Term_Macro'].median():.1f} / {sc126['Term_All'].median():.1f}")

    # ------------------------------------------------------------------
    # PART B: Missing-Marker Ambiguous-State {0, 1} Rule Validation
    # ------------------------------------------------------------------
    print("\n--- PART B: Missing-Marker {0, 1} Rule Validation ---")
    # (1) Strict 100%-Present Universal Core (3,559 genes, 0% missingness)
    inf_s100, sp_adjs_s100, sp_pos_s100 = extract_adjacencies(sp_coords, core100, signed=True)
    ls_s100 = build_leaf_state_matrix(postorder, inf_s100, sp_adjs_s100, sp_pos_s100, signed=True, missing_as_absent=False)
    # Verify literally zero ambiguous states in core100
    n_amb_100 = sum(int(np.sum(v == 3)) for v in ls_s100.values())
    res_s100, _ = fitch_parsimony_vectorized(postorder, ls_s100)
    df_s100 = score_species_breaks(postorder, euth_mrca, root, inf_s100, sp_adjs_s100, sp_pos_s100, res_s100, signed=True)

    # (2) Naive Missing-as-Absent (0) on 13,996 markers
    ls_s90_zero = build_leaf_state_matrix(postorder, inf_s90, sp_adjs_s90, sp_pos_s90, signed=True, missing_as_absent=True)
    res_s90_zero, _ = fitch_parsimony_vectorized(postorder, ls_s90_zero)
    df_s90_zero = score_species_breaks(postorder, euth_mrca, root, inf_s90, sp_adjs_s90, sp_pos_s90, res_s90_zero, signed=True)

    # Compare missingness impact
    s100_126 = sub126(df_s100)
    szero_126 = sub126(df_s90_zero)
    print(f"Strict 100%-Core (3,559 genes, {n_amb_100} ambiguous cells): inf_adjs={len(inf_s100)}, "
          f"AncEuth={int(res_s100[euth_mrca.id].sum())}, AncMamm={int(res_s100[root.id].sum())}")
    print(f"Naive Missing=0 (13,996 genes): AncEuth={int(res_s90_zero[euth_mrca.id].sum())} (vs {e_fitch} with {{0,1}}; lost {e_fitch - int(res_s90_zero[euth_mrca.id].sum())} ancestral adjacencies)")
    print(f"Naive Missing=0 (13,996 genes): AncMamm={int(res_s90_zero[root.id].sum())} (vs {m_fitch} with {{0,1}}; lost {m_fitch - int(res_s90_zero[root.id].sum())} ancestral adjacencies)")

    # Spurious terminal breaks prevented if we didn't mask missing genes (coding missing as absent 0 at leaf -> broken)
    # Specifically, count how many adjacencies present at parent node are missing a flanking marker in the leaf:
    spurious_term_if_zero = []
    for nd in postorder:
        if nd.is_leaf and nd.name in p126:
            sp = nd.name
            pos = sp_pos_s90[sp]
            par_idx = np.flatnonzero(res_s_fitch[nd.parent.id] == 1)
            miss_at_leaf = sum(1 for idx in par_idx if (inf_s90[idx][0][0] not in pos) or (inf_s90[idx][1][0] not in pos))
            spurious_term_if_zero.append(miss_at_leaf)
    print(f"Spurious terminal breaks prevented per species by {{0,1}} rule (n=126): "
          f"median={np.median(spurious_term_if_zero):.1f}, IQR={np.percentile(spurious_term_if_zero,25):.1f}-{np.percentile(spurious_term_if_zero,75):.1f}, max={np.max(spurious_term_if_zero)}")

    # Correlation between 100%-Core (zero missingness) and Full 13,996 {0,1}
    for col in ["AncEuth_Macro", "AncMamm_Macro", "Term_Macro", "AncEuth_All", "Term_All"]:
        rho_c = stats.spearmanr(s100_126[col], sf126[col]).statistic
        print(f"  100%-Core vs Full {{0,1}} ({col:14s}): Spearman rho = {rho_c:.4f}")

    # ------------------------------------------------------------------
    # Full PGLS Battery across ALL Methods & Regimes
    # ------------------------------------------------------------------
    print("\n--- Running Full Pagel's Lambda PGLS Battery across All Methods ---")
    pgls_frames = [
        run_pgls_battery(df_u90, m139, root, "Unsigned Fitch (Baseline, 13,996)", "Macro"),
        run_pgls_battery(df_s_fitch, m139, root, "Signed Fitch (13,996)", "Macro"),
        run_pgls_battery(df_s_fitch, m139, root, "Signed Fitch (13,996)", "All"),
        run_pgls_battery(df_s_sank, m139, root, "Signed Sankoff 2:1 (13,996)", "Macro"),
        run_pgls_battery(df_s_sank, m139, root, "Signed Sankoff 2:1 (13,996)", "All"),
        run_pgls_battery(df_s_sank_car, m139, root, "Signed Sankoff 2:1 Linear CAR (13,996)", "Macro"),
        run_pgls_battery(df_s_sank_car, m139, root, "Signed Sankoff 2:1 Linear CAR (13,996)", "All"),
        run_pgls_battery(df_s_car, m139, root, "Signed Linear CAR [DESCHRAMBLER/MGRA-Style] (13,996)", "Macro"),
        run_pgls_battery(df_s_car, m139, root, "Signed Linear CAR [DESCHRAMBLER/MGRA-Style] (13,996)", "All"),
        run_pgls_battery(df_s100, m139, root, "Signed Fitch 100%-Core (3,559; Zero Missingness)", "Macro"),
        run_pgls_battery(df_s100, m139, root, "Signed Fitch 100%-Core (3,559; Zero Missingness)", "All"),
    ]
    pgls_all = pd.concat(pgls_frames, ignore_index=True)
    pgls_all.to_csv(os.path.join(OUT_DIR, "step7c2_signed_ancestral_pgls.csv"), index=False)

    print("\nPGLS Summary (Min and Max PGLS p-values across all 16 models per Method/Scale):")
    for (meth, sc), grp in pgls_all.groupby(["Method", "Break_Scale"], sort=False):
        n_sig = int((grp["PGLS_P"] < 0.05).sum())
        min_p = grp["PGLS_P"].min()
        max_p = grp["PGLS_P"].max()
        print(f"  {meth:55s} [{sc:5s}]: sig(p<0.05)={n_sig}/16 | p range = {min_p:.4f} to {max_p:.4f}")

    # Save per-species signed ancestral metrics table
    sp_out = m139[["Species", "Clade_Group", "Order", "Primary_Eutherian_Cohort",
                   "AnAge_Max_Longevity_Yrs", "Longevity_Quotient_LQ"]].copy()
    sp_out = sp_out.merge(df_u90[["Species", "TBL", "AncEuth_Macro", "AncMamm_Macro", "Term_Macro"]].rename(
        columns={"AncEuth_Macro": "Unsigned_AncEuth_Macro", "AncMamm_Macro": "Unsigned_AncMamm_Macro", "Term_Macro": "Unsigned_Term_Macro"}
    ), on="Species")
    sp_out = sp_out.merge(df_s_fitch[["Species", "AncEuth_Macro", "AncEuth_All", "AncMamm_Macro", "Term_Macro", "Term_All", "TermRate_Macro"]].rename(
        columns={"AncEuth_Macro": "SignedFitch_AncEuth_Macro", "AncEuth_All": "SignedFitch_AncEuth_All",
                 "AncMamm_Macro": "SignedFitch_AncMamm_Macro", "Term_Macro": "SignedFitch_Term_Macro",
                 "Term_All": "SignedFitch_Term_All", "TermRate_Macro": "SignedFitch_TermRate_Macro"}
    ), on="Species")
    sp_out = sp_out.merge(df_s_sank[["Species", "AncEuth_Macro", "Term_Macro"]].rename(
        columns={"AncEuth_Macro": "Sankoff21_AncEuth_Macro", "Term_Macro": "Sankoff21_Term_Macro"}
    ), on="Species")
    sp_out = sp_out.merge(df_s_car[["Species", "AncEuth_Macro", "Term_Macro"]].rename(
        columns={"AncEuth_Macro": "LinearCAR_AncEuth_Macro", "Term_Macro": "LinearCAR_Term_Macro"}
    ), on="Species")
    sp_out = sp_out.merge(df_s100[["Species", "AncEuth_Macro", "Term_Macro"]].rename(
        columns={"AncEuth_Macro": "Core100_AncEuth_Macro", "Term_Macro": "Core100_Term_Macro"}
    ), on="Species")
    sp_out.to_csv(os.path.join(OUT_DIR, "step7c2_signed_ancestral_species_metrics.csv"), index=False)

    # ------------------------------------------------------------------
    # PART C: Simulated Known-Truth Benchmark (20 replicates x 277 nodes)
    # ------------------------------------------------------------------
    print("\n--- PART C: Simulated Known-Truth Rearrangement Benchmark (20 reps x 277 nodes = 5,540 genomes) ---")
    df_bench = simulate_signed_genome_evolution(root, postorder, euth_mrca, n_reps=20, G=2000, C=22,
                                                rate_per_myr=0.9, miss_rate=0.0167, seed=42)
    df_bench.to_csv(os.path.join(OUT_DIR, "step7c2_simulated_truth_benchmark_reps.csv"), index=False)

    summary_rows = []
    for mname, grp in df_bench.groupby("Method", sort=False):
        row = {"Method": mname, "Replicates": len(grp)}
        for col in ["Euth_Precision", "Euth_Recall", "Euth_F1",
                    "Mamm_Precision", "Mamm_Recall", "Mamm_F1",
                    "Euth_Break_Spearman", "Euth_Break_Pearson",
                    "Mamm_Break_Spearman", "Mamm_Break_Pearson",
                    "Term_Break_Spearman", "Term_Break_Pearson", "Term_Break_MeanBias"]:
            row[f"{col}_Mean"] = round(float(grp[col].mean()), 4)
            row[f"{col}_SD"] = round(float(grp[col].std(ddof=1)), 4)
        summary_rows.append(row)
    df_bench_sum = pd.DataFrame(summary_rows)
    df_bench_sum.to_csv(os.path.join(OUT_DIR, "step7c2_simulated_truth_benchmark_summary.csv"), index=False)

    print("\nSimulated Known-Truth Benchmark Summary (Mean +/- SD across 20 full-tree replicates):")
    for _, r in df_bench_sum.iterrows():
        print(f"  {r['Method']}:")
        print(f"    AncEuth F1={r['Euth_F1_Mean']:.4f}±{r['Euth_F1_SD']:.4f} (P={r['Euth_Precision_Mean']:.4f}, R={r['Euth_Recall_Mean']:.4f}) | "
              f"AncMamm F1={r['Mamm_F1_Mean']:.4f}±{r['Mamm_F1_SD']:.4f} (P={r['Mamm_Precision_Mean']:.4f}, R={r['Mamm_Recall_Mean']:.4f})")
        print(f"    Break Corr vs True Signed -> Euth rho={r['Euth_Break_Spearman_Mean']:.4f} (r={r['Euth_Break_Pearson_Mean']:.4f}) | "
              f"Mamm rho={r['Mamm_Break_Spearman_Mean']:.4f} | Term rho={r['Term_Break_Spearman_Mean']:.4f} (r={r['Term_Break_Pearson_Mean']:.4f}, bias={r['Term_Break_MeanBias_Mean']:+.2f})")

    # Save method-level structural summary CSV
    struct_rows = [
        {"Method": "Unsigned Fitch (Baseline, 13,996)", "Markers": len(univ90), "Missingness_Pct": 1.67, "Informative_Adjs": len(inf_u90),
         "AncEuth_Adjs": int(res_u90[euth_mrca.id].sum()), "AncMamm_Adjs": int(res_u90[root.id].sum()),
         "Euth_Linear_CARs": np.nan, "Euth_Conflicts_Resolved": 0, "Jaccard_vs_SignedFitch_Euth": np.nan,
         "Spearman_AncEuth_vs_SignedFitch": round(float(stats.spearmanr(u126["AncEuth_Macro"], sf126["AncEuth_Macro"]).statistic), 5),
         "Spearman_Term_vs_SignedFitch": round(float(stats.spearmanr(u126["Term_Macro"], sf126["Term_Macro"]).statistic), 5)},
        {"Method": "Signed Fitch (13,996; {0,1} Ambiguous)", "Markers": len(univ90), "Missingness_Pct": 1.67, "Informative_Adjs": len(inf_s90),
         "AncEuth_Adjs": e_fitch, "AncMamm_Adjs": m_fitch,
         "Euth_Linear_CARs": np.nan, "Euth_Conflicts_Resolved": 0, "Jaccard_vs_SignedFitch_Euth": 1.00000,
         "Spearman_AncEuth_vs_SignedFitch": 1.00000, "Spearman_Term_vs_SignedFitch": 1.00000},
        {"Method": "Signed Sankoff 2:1 (Dollo-Weighted, 13,996)", "Markers": len(univ90), "Missingness_Pct": 1.67, "Informative_Adjs": len(inf_s90),
         "AncEuth_Adjs": e_sank, "AncMamm_Adjs": m_sank,
         "Euth_Linear_CARs": np.nan, "Euth_Conflicts_Resolved": 0,
         "Jaccard_vs_SignedFitch_Euth": round(jaccard(res_s_fitch[euth_mrca.id], res_s_sankoff[euth_mrca.id]), 5),
         "Spearman_AncEuth_vs_SignedFitch": round(float(stats.spearmanr(sf126["AncEuth_Macro"], ss126["AncEuth_Macro"]).statistic), 5),
         "Spearman_Term_vs_SignedFitch": round(float(stats.spearmanr(sf126["Term_Macro"], ss126["Term_Macro"]).statistic), 5)},
        {"Method": "Signed Linear CAR [DESCHRAMBLER/MGRA-Style] (13,996)", "Markers": len(univ90), "Missingness_Pct": 1.67, "Informative_Adjs": len(inf_s90),
         "AncEuth_Adjs": e_car, "AncMamm_Adjs": m_car,
         "Euth_Linear_CARs": e_ncars, "Euth_Conflicts_Resolved": e_dconf + e_cconf,
         "Jaccard_vs_SignedFitch_Euth": round(jaccard(res_s_fitch[euth_mrca.id], res_s_car[euth_mrca.id]), 5),
         "Spearman_AncEuth_vs_SignedFitch": round(float(stats.spearmanr(sf126["AncEuth_Macro"], sc126["AncEuth_Macro"]).statistic), 5),
         "Spearman_Term_vs_SignedFitch": round(float(stats.spearmanr(sf126["Term_Macro"], sc126["Term_Macro"]).statistic), 5)},
        {"Method": "Signed Sankoff 2:1 Linear CAR (13,996)", "Markers": len(univ90), "Missingness_Pct": 1.67, "Informative_Adjs": len(inf_s90),
         "AncEuth_Adjs": es_car, "AncMamm_Adjs": ms_car,
         "Euth_Linear_CARs": es_ncars, "Euth_Conflicts_Resolved": es_dconf + es_cconf,
         "Jaccard_vs_SignedFitch_Euth": round(jaccard(res_s_fitch[euth_mrca.id], res_s_sank_car[euth_mrca.id]), 5),
         "Spearman_AncEuth_vs_SignedFitch": round(float(stats.spearmanr(sf126["AncEuth_Macro"], sub126(df_s_sank_car)["AncEuth_Macro"]).statistic), 5),
         "Spearman_Term_vs_SignedFitch": round(float(stats.spearmanr(sf126["Term_Macro"], sub126(df_s_sank_car)["Term_Macro"]).statistic), 5)},
        {"Method": "Signed Fitch 100%-Core (3,559; Zero Missingness)", "Markers": len(core100), "Missingness_Pct": 0.00, "Informative_Adjs": len(inf_s100),
         "AncEuth_Adjs": int(res_s100[euth_mrca.id].sum()), "AncMamm_Adjs": int(res_s100[root.id].sum()),
         "Euth_Linear_CARs": np.nan, "Euth_Conflicts_Resolved": 0, "Jaccard_vs_SignedFitch_Euth": np.nan,
         "Spearman_AncEuth_vs_SignedFitch": round(float(stats.spearmanr(s100_126["AncEuth_Macro"], sf126["AncEuth_Macro"]).statistic), 5),
         "Spearman_Term_vs_SignedFitch": round(float(stats.spearmanr(s100_126["Term_Macro"], sf126["Term_Macro"]).statistic), 5)},
        {"Method": "Signed Fitch Naive Missing=0 (13,996)", "Markers": len(univ90), "Missingness_Pct": 1.67, "Informative_Adjs": len(inf_s90),
         "AncEuth_Adjs": int(res_s90_zero[euth_mrca.id].sum()), "AncMamm_Adjs": int(res_s90_zero[root.id].sum()),
         "Euth_Linear_CARs": np.nan, "Euth_Conflicts_Resolved": 0,
         "Jaccard_vs_SignedFitch_Euth": round(jaccard(res_s_fitch[euth_mrca.id], res_s90_zero[euth_mrca.id]), 5),
         "Spearman_AncEuth_vs_SignedFitch": round(float(stats.spearmanr(szero_126["AncEuth_Macro"], sf126["AncEuth_Macro"]).statistic), 5),
         "Spearman_Term_vs_SignedFitch": round(float(stats.spearmanr(szero_126["Term_Macro"], sf126["Term_Macro"]).statistic), 5)},
    ]
    pd.DataFrame(struct_rows).to_csv(os.path.join(OUT_DIR, "step7c2_ancestral_method_comparison.csv"), index=False)

    print(f"\nCompleted in {time.time() - t0:.1f}s. Saved 4 validation CSVs to {OUT_DIR}/")

if __name__ == "__main__":
    main()
