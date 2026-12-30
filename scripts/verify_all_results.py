#!/usr/bin/env python3
"""Quick integrity check for the 140-mammal fragility and longevity repository.

Usage (from the repository root):
    python3 scripts/verify_all_results.py
    python3 scripts/verify_all_results.py --skip-sha
"""

import hashlib
import pathlib
import sys
import pandas as pd
import openpyxl

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
XLSX = ROOT / "manuscript" / "Supplementary_Tables_S1_to_S9.xlsx"


def check_checksums():
    manifest = ROOT / "SHA256SUMS.txt"
    if not manifest.exists():
        print("SHA256SUMS.txt not found; skipping checksum verification.")
        return
    n = 0
    for line in manifest.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        expected, rel_path = line.split("  ", 1)
        target = ROOT / rel_path
        assert target.exists(), f"Missing file: {rel_path}"
        actual = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual == expected, f"Checksum mismatch: {rel_path}"
        n += 1
    print(f"Checksums OK ({n}/{n} files matched).")


def check_summary_stats():
    s1 = pd.read_csv(DATA / "species_master_table_qc.csv")
    s5 = pd.read_csv(DATA / "step5_rearrangement_metrics.csv")
    s6 = pd.read_csv(DATA / "step6_rbm_vs_fbm_simulation.csv")
    s8f = pd.read_csv(DATA / "step8f_centromere_masked_phylo_hotspots.csv")
    s9b = pd.read_csv(DATA / "step9b_chrx_count_models.csv")

    assert len(s1) == 140, f"Expected 140 species in S1, found {len(s1)}"
    assert len(s5) == 138, f"Expected 138 non-human mammals in S5, found {len(s5)}"
    assert len(s8f) == 460, f"Expected 460 centromere-masked hotspots in S8f, found {len(s8f)}"

    med_ddcj = float(s5["dDCJ_k5"].median())
    med_brr = float(s5["BRR_k5"].median())
    assert abs(med_ddcj - 147.5) < 1e-6, f"Unexpected median dDCJ_k5: {med_ddcj}"
    assert abs(med_brr - 1.5178) < 1e-3, f"Unexpected median BRR_k5: {med_brr}"

    p_col = [c for c in s6.columns if "p_emp" in c.lower() or "pval" in c.lower() or "p_value" in c.lower()][0]
    n_rej = int((s6[p_col] <= 0.000362).sum())
    assert n_rej == 138, f"Expected 138/138 RBM rejections, found {n_rej}"

    print(
        f"Data OK (N={len(s1)} species, n={len(s5)} non-human, "
        f"median d_DCJ={med_ddcj:.1f}, median BRR={med_brr:.4f}, "
        f"RBM rejected={n_rej}/138, masked hotspots={len(s8f)}, ChrX models={len(s9b)})."
    )


def check_workbook():
    wb_f = openpyxl.load_workbook(str(XLSX), data_only=False)
    wb_v = openpyxl.load_workbook(str(XLSX), data_only=True)
    assert len(wb_f.sheetnames) == 28, f"Expected 28 sheets, found {len(wb_f.sheetnames)}"
    err_tokens = {"#REF!", "#VALUE!", "#DIV/0!", "#NAME?", "#N/A", "#NUM!", "#NULL!", "#SPILL!", "#CALC!"}
    n_formulas = 0
    for sname in wb_f.sheetnames:
        ws_f, ws_v = wb_f[sname], wb_v[sname]
        for r in range(1, ws_f.max_row + 1):
            for c in range(1, ws_f.max_column + 1):
                vf = ws_f.cell(r, c).value
                vv = ws_v.cell(r, c).value
                if isinstance(vf, str) and vf.startswith("="):
                    n_formulas += 1
                    assert vv is not None, f"Uncached formula at {sname}!R{r}C{c}"
                    assert str(vv).strip() not in err_tokens, f"Formula error {vv} at {sname}!R{r}C{c}"
    wb_f.close()
    wb_v.close()
    print(f"Workbook OK (28 sheets, {n_formulas} cached formulas, 0 errors).")


if __name__ == "__main__":
    if "--skip-sha" not in sys.argv:
        check_checksums()
    check_summary_stats()
    check_workbook()
    print("All checks passed.")
