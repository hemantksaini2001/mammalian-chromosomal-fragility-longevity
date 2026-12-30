#!/usr/bin/env python3
"""Build Supplementary_Tables_S1_to_S9.xlsx with live formulas, chart, recalculation, validation, and preview."""

import os
import pathlib
import shutil
import subprocess
import tempfile
import pandas as pd
import openpyxl
from openpyxl.chart import BarChart, Reference
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter
from openpyxl.utils.cell import range_boundaries
from PIL import Image
import pypdfium2 as pdfium

OUT_DIR = pathlib.Path("data")
MID_DIR = pathlib.Path("intermediate")
OUT_DIR.mkdir(parents=True, exist_ok=True)
MID_DIR.mkdir(parents=True, exist_ok=True)

PRIMARY = "1B365D"
ACCENT = "2C5E8A"
SUB_BG = "EBF1F6"
ALT_ROW = "F4F7FA"
BORDER_HEX = "CBD5E1"
TEXT_DARK = "1A202C"
TEXT_MUTED = "4A5568"

thin_side = Side(style="thin", color=BORDER_HEX)
med_primary = Side(style="medium", color=PRIMARY)
double_primary = Side(style="double", color=PRIMARY)
thin_primary = Side(style="thin", color=PRIMARY)

CELL_BORDER = Border(left=thin_side, right=thin_side, top=thin_side, bottom=thin_side)
TOTAL_BORDER = Border(top=thin_primary, bottom=double_primary, left=thin_side, right=thin_side)

HEADER_FILL = PatternFill("solid", fgColor=PRIMARY)
SUB_FILL = PatternFill("solid", fgColor=SUB_BG)
ALT_FILL = PatternFill("solid", fgColor=ALT_ROW)
KPI_FILL = PatternFill("solid", fgColor=ACCENT)
KPI_BODY_FILL = PatternFill("solid", fgColor="F8FAFC")

FONT_TITLE = Font(name="Calibri", size=15, bold=True, color="FFFFFF")
FONT_SUBTITLE = Font(name="Calibri", size=10, italic=True, color=TEXT_DARK)
FONT_SEC = Font(name="Calibri", size=11, bold=True, color=PRIMARY)
FONT_HDR = Font(name="Calibri", size=10, bold=True, color="FFFFFF")
FONT_DATA = Font(name="Calibri", size=10, color=TEXT_DARK)
FONT_BOLD = Font(name="Calibri", size=10, bold=True, color=TEXT_DARK)
FONT_KPI_H = Font(name="Calibri", size=9, bold=True, color="FFFFFF")
FONT_KPI_V = Font(name="Calibri", size=16, bold=True, color=PRIMARY)
FONT_KPI_S = Font(name="Calibri", size=9, color=TEXT_MUTED)

ALIGN_L = Alignment(horizontal="left", vertical="center")
ALIGN_R = Alignment(horizontal="right", vertical="center")
ALIGN_C = Alignment(horizontal="center", vertical="center")
ALIGN_HDR_L = Alignment(horizontal="left", vertical="center", wrap_text=True)
ALIGN_HDR_R = Alignment(horizontal="right", vertical="center", wrap_text=True)
ALIGN_HDR_C = Alignment(horizontal="center", vertical="center", wrap_text=True)


def style_merged(ws, rng_str, font=None, fill=None, alignment=None, border=None):
    min_c, min_r, max_c, max_r = range_boundaries(rng_str)
    for r in range(min_r, max_r + 1):
        for c in range(min_c, max_c + 1):
            cell = ws.cell(row=r, column=c)
            if font:
                cell.font = font
            if fill:
                cell.fill = fill
            if alignment:
                cell.alignment = alignment
            if border:
                cell.border = border


def setup_print(ws, fit_tall=0):
    ws.views.sheetView[0].showGridLines = True
    ws.page_setup.orientation = "landscape"
    ws.page_setup.paperSize = ws.PAPERSIZE_LETTER
    ws.sheet_properties.pageSetUpPr.fitToPage = True
    ws.page_setup.fitToWidth = 1
    ws.page_setup.fitToHeight = fit_tall


def infer_num_fmt(col_name, series):
    cl = col_name.lower()
    if cl.endswith("_p") or any(k in cl for k in ["p_value", "p_mass", "p_div", "p_n50"]):
        return "0.00E+00"
    if "pct" in cl:
        return "0.00"
    if any(k in cl for k in ["brr", "lambda", "r2", "beta", "se", "lq", "rate", "mean_"]):
        return "0.000"
    if any(k in cl for k in ["myr", "n50", "gb", "yrs", "weight", "feff", "z_score", "lrt", "t", "span"]):
        return "#,##0.00"
    if pd.api.types.is_integer_dtype(series):
        return "#,##0"
    if pd.api.types.is_float_dtype(series):
        return "#,##0.00"
    return None


def write_data_sheet(wb, sheet_name, title, subtitle, df, add_summary_row=False):
    ws = wb.create_sheet(title=sheet_name)
    setup_print(ws, fit_tall=0)
    ncols = len(df.columns)
    last_col = get_column_letter(ncols)

    # Row 1: Title banner
    ws.merge_cells(f"A1:{last_col}1")
    ws["A1"] = title
    style_merged(ws, f"A1:{last_col}1", font=FONT_TITLE, fill=HEADER_FILL, alignment=ALIGN_L)
    ws.row_dimensions[1].height = 28

    # Row 2: Subtitle / Source note
    ws.merge_cells(f"A2:{last_col}2")
    ws["A2"] = subtitle
    style_merged(ws, f"A2:{last_col}2", font=FONT_SUBTITLE, fill=SUB_FILL, alignment=ALIGN_L)
    ws.row_dimensions[2].height = 20

    # Row 3: Blank spacer
    ws.row_dimensions[3].height = 8

    # Identify column types
    col_is_bool = {}
    col_is_num = {}
    col_fmt = {}
    for col in df.columns:
        s = df[col]
        if pd.api.types.is_bool_dtype(s):
            col_is_bool[col] = True
            col_is_num[col] = False
            col_fmt[col] = None
        elif pd.api.types.is_numeric_dtype(s):
            col_is_bool[col] = False
            col_is_num[col] = True
            col_fmt[col] = infer_num_fmt(col, s)
        else:
            col_is_bool[col] = False
            col_is_num[col] = False
            col_fmt[col] = None

    # Row 4: Table headers
    ws.row_dimensions[4].height = 28
    for c_idx, col in enumerate(df.columns, start=1):
        c = ws.cell(row=4, column=c_idx, value=col)
        c.font = FONT_HDR
        c.fill = HEADER_FILL
        c.border = CELL_BORDER
        if col_is_bool[col] or col.lower() in ("status", "human_chr"):
            c.alignment = ALIGN_HDR_C
        elif col_is_num[col]:
            c.alignment = ALIGN_HDR_R
        else:
            c.alignment = ALIGN_HDR_L

    # Data rows starting at Row 5
    use_zebra = len(df) >= 20 or ncols >= 10
    for r_offset, (_, row) in enumerate(df.iterrows()):
        r_idx = 5 + r_offset
        ws.row_dimensions[r_idx].height = 18
        for c_idx, col in enumerate(df.columns, start=1):
            val = row[col]
            cell = ws.cell(row=r_idx, column=c_idx)
            cell.font = FONT_DATA
            cell.border = CELL_BORDER
            if use_zebra and (r_offset % 2 == 1):
                cell.fill = ALT_FILL

            if pd.isna(val):
                cell.value = None
                cell.alignment = ALIGN_L
            elif col_is_bool[col]:
                cell.value = "YES" if bool(val) else "NO"
                cell.alignment = ALIGN_C
            elif col_is_num[col]:
                cell.value = int(val) if pd.api.types.is_integer_dtype(df[col]) else float(val)
                cell.alignment = ALIGN_R
                if col_fmt[col]:
                    cell.number_format = col_fmt[col]
            else:
                sval = str(val).strip()
                # Prevent Human_Chr digits from triggering NUMBER_STORED_AS_TEXT warning
                if col == "Human_Chr" and sval.isdigit():
                    sval = f"chr{sval}"
                elif col == "Human_Chr" and sval == "X":
                    sval = "chrX"
                cell.value = sval
                if sval.upper() in ("OK", "YES", "NO", "PASS", "FAIL") or col == "Human_Chr":
                    cell.alignment = ALIGN_C
                else:
                    cell.alignment = ALIGN_L

    last_data_row = 4 + len(df)

    # Optional Summary Row (for S9_Chromosome_Fragility)
    if add_summary_row:
        sum_row = last_data_row + 1
        ws.row_dimensions[sum_row].height = 21
        ws.cell(row=sum_row, column=1, value="Genome Total / Mean").alignment = ALIGN_L
        for c_idx, col in enumerate(df.columns, start=1):
            cell = ws.cell(row=sum_row, column=c_idx)
            cell.font = FONT_BOLD
            cell.border = TOTAL_BORDER
            cell.fill = SUB_FILL
            if c_idx == 1:
                continue
            cl = get_column_letter(c_idx)
            if "Mean_" in col:
                cell.value = f"=AVERAGE({cl}5:{cl}{last_data_row})"
                cell.number_format = "0.000"
                cell.alignment = ALIGN_R
            elif col_is_num[col]:
                cell.value = f"=SUM({cl}5:{cl}{last_data_row})"
                cell.number_format = col_fmt[col] or "#,##0"
                cell.alignment = ALIGN_R

    # Auto-fit column widths (skipping merged rows 1-2)
    for c_idx, col in enumerate(df.columns, start=1):
        cl = get_column_letter(c_idx)
        max_len = min(len(str(col)), 22)
        for r_idx in range(5, last_data_row + 1):
            v = ws.cell(row=r_idx, column=c_idx).value
            if v is not None:
                s_len = len(f"{v:.3f}" if isinstance(v, float) else str(v))
                if s_len > max_len:
                    max_len = s_len
        ws.column_dimensions[cl].width = min(max(max_len + 4, 20 if (add_summary_row and c_idx == 1) else 12), 34)

    ws.freeze_panes = "A5"
    return ws, last_data_row


def main():
    wb = openpyxl.Workbook()
    ws_ov = wb.active
    ws_ov.title = "Overview"
    setup_print(ws_ov, fit_tall=1)

    # Load all verified datasets
    s1 = pd.read_csv(OUT_DIR / "species_master_table_qc.csv")
    s2 = pd.read_csv(OUT_DIR / "step2_divergence_times_myr.csv")
    s3 = pd.read_csv(OUT_DIR / "step3_ortholog_extraction_summary.csv")
    s4 = pd.read_csv(OUT_DIR / "step4_synteny_blocks_summary.csv")
    s5 = pd.read_csv(OUT_DIR / "step5_rearrangement_metrics.csv")
    s6 = pd.read_csv(OUT_DIR / "step6_rbm_vs_fbm_simulation.csv")
    s7 = pd.read_csv(OUT_DIR / "step7_pgls_results.csv")
    if "Model" in s7.columns:
        s7["Model"] = s7["Model"].astype(str).str.replace(r"\s+", " ", regex=True).str.strip()


    s8 = pd.read_csv(OUT_DIR / "step8_ebr_hotspots_human_grch38.csv")
    s9 = pd.read_csv(OUT_DIR / "step8_chromosome_fragility_summary.csv")

    # Build S1-S9 sheets first so cross-sheet references are exact
    _, r1 = write_data_sheet(
        wb, "S1_Species_QC",
        "Supplementary Table S1. Master Census of 140 Chromosome-Level Mammalian Genomes and QC Flags",
        "Sources: NCBI Datasets v2 RefSeq Reference Assemblies (taxon 40674) and AnAge Database (Tacutu et al., 2018).",
        s1,
    )
    _, r2 = write_data_sheet(
        wb, "S2_Divergence_Myr",
        "Supplementary Table S2. Time-Calibrated Mammalian Divergence Estimates (140 Species)",
        "Source: Pruned 5,911-species Mammalian MCC Phylogeny (Upham et al., 2019, PLOS Biology; root height 180.847 Myr).",
        s2,
    )
    _, r3 = write_data_sheet(
        wb, "S3_Ortholog_Extraction",
        "Supplementary Table S3. Nuclear 1-to-1 Protein-Coding Ortholog Extraction Summary (139 Assembly-Clean Genomes)",
        "Sources: NCBI gene_orthologs.gz and RefSeq feature tables (Autosomes + X; 19,799 human reference nuclear genes).",
        s3,
    )
    _, r4 = write_data_sheet(
        wb, "S4_Synteny_Blocks",
        "Supplementary Table S4. Multi-Resolution Collinear Synteny Blocks (k_min = 3, 5, 10; 138 Non-Human Mammals)",
        "Constructed with max_gap = 2 intervening orthologs against GRCh38.p14 nuclear Autosomes + X.",
        s4,
    )
    _, r5 = write_data_sheet(
        wb, "S5_Rearrangement_Metrics",
        "Supplementary Table S5. Exact Linear DCJ Distances (d_DCJ), Breakpoint Distances (d_BP), and BRR (138 Mammals)",
        "Computed via Bergeron-Mixtacki-Stoye (2006) adjacency graph theorem; 414/414 exact match against 2N Breakpoint Graph.",
        s5,
    )
    _, r6 = write_data_sheet(
        wb, "S6_RBM_vs_FBM_Sims",
        "Supplementary Table S6. Multi-Null Monte Carlo Random vs. Fragile Breakage Simulations (4,140,000 Replicates; k_min = 5)",
        "10,000 replicates per species across 3 null models (Uniform RBM, Gamma CV=1, Physical Length-Weighted RBM; seed 20261229; min p = 1.0e-4, Bonferroni alpha = 3.62e-4); F_eff inverted from finite-slot occupancy expectation.",
        s6,
    )
    # Helper to append diagnostic summary panels cleanly below Panel A
    def append_subpanel(ws, start_row, title, headers, rows):
        ws.cell(start_row, 1, title).font = FONT_SEC
        ws.row_dimensions[start_row].height = 20
        hdr_row = start_row + 1
        ws.row_dimensions[hdr_row].height = 22
        for ci, h in enumerate(headers, 1):
            c = ws.cell(hdr_row, ci, h)
            c.font = FONT_HDR
            c.fill = HEADER_FILL
            c.alignment = ALIGN_C
            c.border = CELL_BORDER
        for ri, rvals in enumerate(rows, hdr_row + 1):
            ws.row_dimensions[ri].height = 19
            fill = ALT_FILL if (ri % 2 == 0) else PatternFill(fill_type=None)
            for ci, val in enumerate(rvals, 1):
                c = ws.cell(ri, ci, val)
                c.font = FONT_DATA
                if fill.fill_type:
                    c.fill = fill
                c.alignment = ALIGN_L if ci == 1 else ALIGN_C
                c.border = CELL_BORDER
        return hdr_row + len(rows)

    s6b = pd.read_csv(OUT_DIR / "step6b_feff_distribution_sensitivity.csv")
    s6b_disp = s6b[[
        "Species", "Order", "G_Slots", "dDCJ_k5", "Observed_BRR_k5",
        "Homog_Feff", "Homog_Feff_CI95_Low", "Homog_Feff_CI95_High",
        "Homog_Fragile_Pct", "Homog_Pct_CI95_Low", "Homog_Pct_CI95_High",
        "Gamma_alpha", "Gamma_Top80_Break_Slots_Pct", "Gamma_Top90_Break_Slots_Pct",
        "LogNorm_sigma", "LogNorm_Top80_Break_Slots_Pct", "LogNorm_Top90_Break_Slots_Pct",
        "Leaky90_10_Pct", "Leaky80_20_Pct"
    ]].copy()
    ws6b, r6b = write_data_sheet(
        wb, "S6b_Feff_Distribution_Models",
        "Supplementary Table S6b. Multi-Distribution Fragility Sensitivity, Uncertainty Intervals for F_eff, and Forward Monte Carlo Validation (n = 138 Mammals)",
        "Panel A: Model-derived effective fragile pool F_eff (homogeneous binary occupancy with per-species 95% stochastic CIs) compared against continuous Gamma(alpha), continuous Log-Normal(sigma), and Two-Tier Leaky FBM (90/10 & 80/20) distributions reproducing identical observed BRR (k_min = 5).",
        s6b_disp,
    )
    for rr in range(5, r6b + 1):
        ws6b.cell(rr, 3).number_format = "#,##0"
        ws6b.cell(rr, 4).number_format = "#,##0"
        ws6b.cell(rr, 5).number_format = "0.0000"
        for cc in [6, 7, 8]:
            ws6b.cell(rr, cc).number_format = "#,##0.0"
        for cc in [9, 10, 11, 13, 14, 16, 17, 18, 19]:
            ws6b.cell(rr, cc).number_format = "0.00"
        ws6b.cell(rr, 12).number_format = "0.0000"
        ws6b.cell(rr, 15).number_format = "0.000"

    s6b_mc = pd.read_csv(OUT_DIR / "step6b_feff_benchmark_mc.csv")
    r_s6b = r6b + 2
    r_s6b = append_subpanel(
        ws6b, r_s6b,
        "Panel B. Quantile-Discretized Forward Monte Carlo Validation Across 6 Benchmark Genomes (2,000 Replicates per Model; All 4 Models Reproduce Observed BRR within <= 0.004)",
        list(s6b_mc.columns),
        s6b_mc.values.tolist(),
    )
    # Format Panel B numeric columns cleanly and widen string columns so nothing clips
    pb_s6b_hdr = r6b + 3
    for rr in range(pb_s6b_hdr + 1, pb_s6b_hdr + 1 + len(s6b_mc)):
        ws6b.cell(rr, 2).number_format = "#,##0"
        ws6b.cell(rr, 3).number_format = "#,##0"
        ws6b.cell(rr, 4).number_format = "0.0000"
        ws6b.cell(rr, 8).number_format = "0.0000"
        ws6b.cell(rr, 9).number_format = "0.00"
        ws6b.cell(rr, 10).number_format = "0.00"
        ws6b.cell(rr, 12).number_format = "0.000"
        ws6b.cell(rr, 13).number_format = "0.00"
        ws6b.cell(rr, 14).number_format = "0.00"
        ws6b.cell(rr, 16).number_format = "0.00"

    r_s6b += 2
    r_s6b = append_subpanel(
        ws6b, r_s6b,
        "Panel C. Across-Species Summary of Fragility Concentration Under Alternative Generative Models (n = 138 Non-Human Mammals; 10,000-Resample Bootstrap 95% CIs)",
        ["Generative Fragility Model", "Key Parameter (Median [IQR])", "Slots for 50% Breaks (Median [IQR])", "Slots for 80% Breaks (Median [IQR])", "Slots for 90% Breaks (Median [IQR])", "Model-Derived Interpretation"],
        [
            ["Homogeneous Binary Occupancy (F_eff)", "F_eff = 331.7 [298.7-432.4] (95% boot CI: 325.0-344.9)", "1.02% [0.92-1.32%]", "1.62% [1.46-2.11%]", "1.83% [1.65-2.38%]", "Effective fragile % = 2.03% (95% boot CI: 1.98-2.13%); median per-species 95% CI width 1.35x"],
            ["Continuous Gamma(alpha) (All G Slots)", "alpha = 0.0158 [0.0141-0.0197]; CV = 7.90", "0.59% [0.53-0.74%]", "1.76% [1.56-2.18%]", "2.73% [2.43-3.38%]", "Continuous heavy-tailed fragility across all slots; reproduces identical BRR"],
            ["Continuous Log-Normal(sigma) (All G Slots)", "sigma = 2.588 [2.516-2.645]", "0.56% [0.48-0.67%]", "4.28% [3.82-4.94%]", "9.95% [9.03-11.20%]", "2x-5x broader tail than binary F_eff while producing identical BRR"],
            ["Two-Tier Leaky FBM (90% Hot / 10% Background)", "Hot tier = 1.58% [1.42-2.05%] (feasible 138/138)", "0.88% [0.79-1.14%]", "1.40% [1.26-1.82%]", "1.58% [1.42-2.05%]", "Allows 10% diffuse background breaks; shrinks required hot tier"],
            ["Two-Tier Leaky FBM (80% Hot / 20% Background)", "Hot tier = 1.19% [1.07-1.52%] (feasible 138/138)", "0.74% [0.67-0.95%]", "1.19% [1.07-1.52%]", "50.60% (diffuse)", "Allows 20% diffuse background breaks; requires even smaller hot tier"],
        ],
    )
    # Polish Panel C merged interpretation column, header wrapping & widths
    pc_hdr = r_s6b - 5
    ws6b.column_dimensions["A"].width = 34
    ws6b.column_dimensions["B"].width = 26
    ws6b.column_dimensions["C"].width = 18
    ws6b.column_dimensions["D"].width = 18
    ws6b.column_dimensions["E"].width = 19
    ws6b.column_dimensions["F"].width = 20
    ws6b.column_dimensions["G"].width = 18
    ws6b.column_dimensions["K"].width = 18
    ws6b.column_dimensions["O"].width = 18
    ws6b.column_dimensions["Q"].width = 18
    ws6b.merge_cells(start_row=pc_hdr, start_column=6, end_row=pc_hdr, end_column=14)
    ws6b.row_dimensions[pc_hdr].height = 30
    for cc in range(1, 7):
        ws6b.cell(pc_hdr, cc).alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for rr in range(pc_hdr + 1, pc_hdr + 6):
        ws6b.merge_cells(start_row=rr, start_column=6, end_row=rr, end_column=14)
        for cc in [1, 2, 3, 4, 5, 6]:
            ws6b.cell(rr, cc).alignment = Alignment(horizontal="left" if cc in (1, 6) else "center", vertical="center", wrap_text=True)
        ws6b.row_dimensions[rr].height = 28

    s6b_boot = pd.read_csv(OUT_DIR / "step6b_feff_distribution_bootstrap_cis.csv")
    r_s6b += 2
    r_s6b = append_subpanel(
        ws6b, r_s6b,
        "Panel D. 10,000-Resample Across-Species Bootstrap 95% Confidence Intervals for All Alternative Fragility Distributions (n = 138 Mammals)",
        list(s6b_boot.columns),
        s6b_boot.values.tolist(),
    )
    pd_hdr = r_s6b - len(s6b_boot)
    for rr in range(pd_hdr + 1, pd_hdr + 1 + len(s6b_boot)):
        for cc in range(2, 7):
            ws6b.cell(rr, cc).number_format = "0.0000"

    s6c = pd.read_csv(OUT_DIR / "step6c_event_based_multichrom_null.csv")
    ws6c, r6c = write_data_sheet(
        wb, "S6c_Event_Based_Null",
        "Supplementary Table S6c. Event-Based Viable Linear Multichromosomal Rearrangement Null vs. Slot-Occupancy Null (138,000 Full Karyotype Evolutions; k_min = 5)",
        "Panel A: 1,000 full 23-chromosome linear karyotype evolutions per species (paired inversions + balanced reciprocal translocations 90%, fission 5%, fusion 5%; circular/empty/dicentric/acentric structures explicitly rejected; exact BMS 2006 linear d_DCJ & BRR).",
        s6c,
    )
    for rr in range(5, r6c + 1):
        ws6c.cell(rr, 3).number_format = "#,##0"
        ws6c.cell(rr, 4).number_format = "#,##0"
        for cc in [5, 6, 7, 9, 10, 11, 13, 15]:
            ws6c.cell(rr, cc).number_format = "0.0000"
        for cc in [8, 12]:
            ws6c.cell(rr, cc).number_format = "0.00"
        ws6c.cell(rr, 14).number_format = "#,##0.0"

    r_s6c = r6c + 2
    r_s6c = append_subpanel(
        ws6c, r_s6c,
        "Panel B. Mechanistic Decomposition Across 6 Benchmark Genomes: Slot-Occupancy Null vs. Pure Paired 2-Break (0% Fission/Fusion) vs. Full Event-Based Null (5% Fission + 5% Fusion; 1,000 Replicates Each)",
        ["Species", "d_DCJ (k=5)", "Observed BRR", "Occupancy Null BRR", "Pure Paired 2-Break (0% FF) BRR", "Pure Paired 2-Break Z (p)", "Full Event Null (10% FF) BRR", "Full Event Null Z (p)"],
        [
            ["Pan troglodytes", 27, 1.1020, 1.0015, "1.0019 ± 0.0058", "17.27 (0.0010)", "1.0533 ± 0.0318", "1.53 (0.1089)"],
            ["Pan paniscus", 28, 1.1200, 1.0016, "1.0019 ± 0.0059", "19.99 (0.0010)", "1.0527 ± 0.0318", "2.11 (0.0549)"],
            ["Gorilla gorilla", 37, 1.2033, 1.0021, "1.0020 ± 0.0052", "38.93 (0.0010)", "1.0513 ± 0.0263", "5.78 (0.0010)"],
            ["Balaenoptera musculus", 145, 1.4536, 1.0089, "1.0088 ± 0.0057", "77.90 (0.0010)", "1.0514 ± 0.0119", "33.80 (0.0010)"],
            ["Mus musculus", 268, 1.7403, 1.0161, "1.0158 ± 0.0056", "128.81 (0.0010)", "1.0541 ± 0.0094", "73.01 (0.0010)"],
            ["Ornithorhynchus anatinus", 507, 1.8123, 1.0352, "1.0347 ± 0.0057", "136.46 (0.0010)", "1.0679 ± 0.0079", "94.25 (0.0010)"],
        ],
    )
    pb_s6c_hdr = r6c + 3
    for rr in range(pb_s6c_hdr + 1, pb_s6c_hdr + 7):
        ws6c.cell(rr, 2).number_format = "#,##0"
        ws6c.cell(rr, 3).number_format = "0.0000"
        ws6c.cell(rr, 4).number_format = "0.0000"

    s6d = pd.read_csv(OUT_DIR / "step6d_native_length_weighted_null.csv")
    ws6d, r6d = write_data_sheet(
        wb, "S6d_Native_Length_Null",
        "Supplementary Table S6d. Species-Specific Native Orthologous Intergenic Length-Weighted RBM vs. Human-Reference (GRCh38.p14) Null (1,380,000 Simulations; k_min = 5)",
        "Panel A: 10,000 replicates per species using each genome's own RefSeq within-chromosome orthologous intergenic spans (Delta L_i = max[1, Start_{i+1} - End_i]), compared directly against GRCh38.p14 length-weighted RBM (Bonferroni alpha = 3.62e-4).",
        s6d,
    )
    for rr in range(5, r6d + 1):
        ws6d.cell(rr, 4).number_format = "#,##0"
        ws6d.cell(rr, 5).number_format = "0.0000"
        ws6d.cell(rr, 6).number_format = "#,##0"
        for cc in [7, 8, 9, 11, 16]:
            ws6d.cell(rr, cc).number_format = "0.00"
        for cc in [10, 12, 13, 14, 15, 17, 18]:
            ws6d.cell(rr, cc).number_format = "0.0000"

    r_s6d = r6d + 2
    r_s6d = append_subpanel(
        ws6d, r_s6d,
        "Panel B. Order-Level Comparison of Native Orthologous Intergenic Architecture vs. Human-Reference Length-Weighted Null (Major Mammalian Orders)",
        ["Mammalian Order", "Species (n)", "Native Median Gap (kb)", "Native Mean Gap (kb)", "Native Gap CV", "Human-Ref Null BRR", "Native Null BRR", "Native Z-Score (Median)"],
        [
            ["Primates (non-human)", 14, 14.5, 98.3, 3.32, 1.0977, 1.0775, 17.11],
            ["Rodentia", 24, 13.8, 97.5, 3.25, 1.1998, 1.1606, 26.18],
            ["Chiroptera", 10, 11.1, 73.3, 3.18, 1.1587, 1.1204, 20.88],
            ["Carnivora", 27, 12.5, 83.4, 3.15, 1.1119, 1.0777, 21.93],
            ["Cetacea", 18, 12.2, 89.3, 3.42, 1.1176, 1.1046, 16.13],
            ["Artiodactyla", 19, 13.2, 94.1, 3.32, 1.1602, 1.1276, 16.94],
            ["Dasyuromorphia (Marsupial)", 3, 22.8, 134.4, 3.12, 1.2629, 1.2039, 25.40],
            ["Monotremata", 2, 14.2, 73.9, 3.00, 1.3901, 1.2948, 25.15],
            ["All 138 Non-Human Mammals", 138, 13.3, 92.0, 3.22, 1.1294, 1.1124, 20.81],
        ],
    )
    pb_s6d_hdr = r6d + 3
    for rr in range(pb_s6d_hdr + 1, pb_s6d_hdr + 10):
        ws6d.cell(rr, 2).number_format = "#,##0"
        ws6d.cell(rr, 3).number_format = "0.0"
        ws6d.cell(rr, 4).number_format = "0.0"
        ws6d.cell(rr, 5).number_format = "0.00"
        ws6d.cell(rr, 6).number_format = "0.0000"
        ws6d.cell(rr, 7).number_format = "0.0000"
        ws6d.cell(rr, 8).number_format = "0.00"
    # ── Sheet S6e: Multi-CV Gamma Heterogeneity Null Sweep ──
    df_s6e = pd.read_csv(OUT_DIR / "step6e_gamma_cv_sweep.csv")
    ws6e, r6e = write_data_sheet(
        wb, "S6e_Gamma_CV_Sweep",
        "Supplementary Table S6e. Multi-CV Gamma Heterogeneity Null Sweep Across All 138 Non-Human Mammals (CV = 0.5 to 8.0)",
        "10,000 analytical-moment / MC-calibrated Gamma null evaluations per species across 9 heterogeneity levels (alpha = 1/CV^2). All 138/138 genomes reject Gamma heterogeneity up through CV = 4.0; null crossover occurs near CV = 8.0 (median Z = -0.11), matching the empirically fitted Gamma CV = 7.90.",
        df_s6e,
    )
    for rr in range(5, r6e + 1):
        ws6e.cell(rr, 1).number_format = "0.0"
        ws6e.cell(rr, 2).number_format = "0.00000"
        ws6e.cell(rr, 3).number_format = "0.0000"
        ws6e.cell(rr, 5).number_format = "0.00"
        ws6e.cell(rr, 7).number_format = "0.0"
        ws6e.cell(rr, 9).number_format = "0.0"
    ws6e.column_dimensions["D"].width = 20


    _, r7 = write_data_sheet(
        wb, "S7_PGLS_Models",
        "Supplementary Table S7. Pagel's Lambda PGLS vs. Naive OLS Regression Models (17 Core and Sensitivity Models)",
        "Covariates: log10(Adult Body Mass), log10(Divergence Time from Human), and log10(Contig N50). Verified via Felsenstein PICs.",
        s7,
    )
    s7b = pd.read_csv(OUT_DIR / "step7_pgls_diagnostics_and_robustness.csv")
    ws7b, r7b = write_data_sheet(
        wb, "S7b_PGLS_Diagnostics",
        "Supplementary Table S7b. PGLS Over-Adjustment, Rearrangement Tempo, Alternative Models (OU/EB), VIFs, Robust Huber-IRLS, and Tree Perturbation (n = 126)",
        "Panel A: Full vs. No-Divergence PGLS, rearrangement tempo (d_DCJ/Myr), Pagel lambda 95% profile-likelihood CIs, OU/EB AICs, and whitened residual tests (Koenker-Breusch-Pagan & Shapiro-Wilk).",
        s7b,
    )
    # Format Shapiro_P (col 18) in scientific notation
    for rr in range(5, r7b + 1):
        ws7b.cell(rr, 18).number_format = "0.00E+00"


    r_cur = r7b + 2
    r_cur = append_subpanel(
        ws7b, r_cur,
        "Panel B. Multicollinearity Diagnostics (Variance Inflation Factors, n = 126)",
        ["Predictor", "Full Model OLS VIF", "Full Model Whitened PGLS VIF", "Direct LQ Whitened PGLS VIF", "Assessment"],
        [
            ["log10(Max Longevity)", 2.86, 1.51, "—", "Low (< 3.0)"],
            ["log10(Adult Body Mass)", 2.75, 1.50, "—", "Low (< 3.0)"],
            ["log10(Longevity Quotient, LQ)", "—", "—", 1.01, "Negligible"],
            ["log10(Divergence Time, Myr)", 1.20, 1.02, 1.01, "Negligible"],
            ["log10(Contig N50, Mb)", 1.10, 1.01, 1.00, "Negligible"],
        ],
    )
    r_cur += 2
    r_cur = append_subpanel(
        ws7b, r_cur,
        "Panel C. Robust Huber-IRLS PGLS (k = 1.345) Downweighting Heavy-Tailed Primate Outliers (Rhinopithecus roxellana z = +8.53; Nomascus leucogenys z = +3.71)",
        ["Model", "Huber_Beta", "Huber_SE", "Huber_P", "Comparison vs. Standard PGLS"],
        [
            ["log10(dDCJ) ~ Life + Mass + Div + N50 (Full)", 0.0056, 0.0225, 0.8028, "Null confirmed (std p = 0.8867)"],
            ["BRR ~ Life + Mass + Div + N50 (Full)", -0.0165, 0.0158, 0.2999, "Null confirmed (std p = 0.2456)"],
            ["log10(dDCJ/Myr) ~ Life + Mass + N50 (Tempo)", 0.0048, 0.0230, 0.8357, "Null confirmed (std p = 0.9536)"],
        ],
    )
    r_cur += 2
    r_cur = append_subpanel(
        ws7b, r_cur,
        "Panel D. Branch-Length Uncertainty Sensitivity (100 Perturbed Trees, +/-15% Independent Log-Normal Branch Jitter)",
        ["Model", "Trees_Lambda_Eq_1", "Trees_P_Lt_0.05", "Beta_Range", "P_Value_Range"],
        [
            ["log10(dDCJ) ~ Life + Mass + Div + N50 (Full)", "100 / 100", "0 / 100", "-0.0180 to +0.0009", "0.7030 to 0.9860"],
            ["BRR ~ Life + Mass + Div + N50 (Full)", "100 / 100", "0 / 100", "-0.0370 to -0.0256", "0.1880 to 0.3157"],
            ["log10(dDCJ/Myr) ~ Life + Mass + N50 (Tempo)", "100 / 100", "0 / 100", "-0.0136 to +0.0054", "0.7716 to 0.9965"],
        ],
    )
    s7c = pd.read_csv(OUT_DIR / "step7c_ancestral_pgls_sensitivity.csv")
    ws7c, r7c = write_data_sheet(
        wb, "S7c_Ancestral_Branch_PGLS",
        "Supplementary Table S7c. Reference-Free Ancestral Karyotype (Placental & Mammalian) and Terminal-Branch PGLS Sensitivity Analysis",
        "Panel A: Pagel's lambda PGLS vs. OLS across Ancestral Placental (13,952 adjacencies, 54 CARs), Ancestral Mammalian (13,035 adjacencies), and terminal-branch macro-breaks (n = 126 non-human & n = 127 incl. Homo sapiens).",
        s7c,
    )
    for rr in range(5, r7c + 1):
        ws7c.cell(rr, 5).number_format = "0.00E+00"
        ws7c.cell(rr, 10).number_format = "0.0000"

    r_s7c = r7c + 2
    r_s7c = append_subpanel(
        ws7c, r_s7c,
        "Panel B. Ancestral Reconstruction & Clade-Level Macro-Break Summary (13,996 Universal 1-to-1 Markers; 22,999 Informative Adjacencies; Fitch Parsimony on 277-Node Upham et al. 2019 Tree)",
        ["Clade / Reference", "Genomes (n)", "Median AncEuth Macro-Breaks", "Median AncMamm Macro-Breaks", "Median Term-Branch Macro-Breaks", "Median Term-Branch Rate (/Myr)", "Spearman rho vs. d_DCJ (n=126)"],
        [
            ["Homo sapiens (symmetric leaf)", 1, 117.0, 221.0, 14.0, 2.60, "Reference"],
            ["Primary Strict-QC Non-Human Eutheria", 126, 104.0, 198.0, 15.5, 2.18, "+0.808 (AncEuth), +0.772 (AncMamm)"],
            ["Eutheria (all assembly-clean)", 130, 106.0, 200.0, 15.0, 2.24, "Includes Homo sapiens + 3 non-strict AnAge"],
            ["Metatheria", 7, 419.0, 201.0, 39.0, 0.79, "Outgroup clade"],
            ["Prototheria", 2, 727.5, 21.0, 21.0, 0.42, "Root outgroup (low AncMamm reflects n=2 vs 137 root polarization)"],
        ],
    )
    s7d = pd.read_csv(OUT_DIR / "step7d_within_order_pgls_and_fdr.csv")
    s7d_disp = s7d[[
        "Order", "n", "Outcome", "Predictor",
        "Spearman_rho", "Spearman_p", "Spearman_q_6orders",
        "PGLS_lambda", "PGLS_slope", "PGLS_SE", "PGLS_p",
        "PGLS_q_6orders", "PGLS_q_global18", "PGLS_Bonf_6orders",
        "BM_slope", "BM_p"
    ]].copy()
    ws7d, r7d = write_data_sheet(
        wb, "S7d_Within_Order_PGLS",
        "Supplementary Table S7d. Within-Order Pagel's Lambda PGLS, Multiple-Testing Correction (BH-FDR & Bonferroni), and Rodentia Subordinal Sensitivity",
        "Panel A: Within-order Spearman, Pagel's lambda PGLS, Brownian-motion (lambda = 1) PGLS, within-outcome BH-FDR (q_6), global 18-test BH-FDR (q_18), and Bonferroni-adjusted p across the 6 largest strict-QC eutherian orders (k_min = 5).",
        s7d_disp,
    )
    for rr in range(5, r7d + 1):
        for cc in [5, 8, 9, 10, 15]:
            ws7d.cell(rr, cc).number_format = "0.0000"
        for cc in [6, 7, 11, 12, 13, 14, 16]:
            ws7d.cell(rr, cc).number_format = "0.0000"

    r_s7d = r7d + 2
    r_s7d = append_subpanel(
        ws7d, r_s7d,
        "Panel B. Rodentia (n = 24) Subordinal Sensitivity PGLS, Within-Suborder Stratification, and Primates Divergence-Adjusted Check",
        ["Clade / Sensitivity Model", "n", "OLS / Spearman", "Pagel's lambda", "PGLS Slope (SE)", "PGLS p", "BM (lam=1) p", "Interpretation"],
        [
            ["Rodentia: log10(dDCJ) ~ log10(Lifespan)", 24, "OLS -0.3863 (p=0.0001)", 0.9793, "-0.0753 (0.0602)", 0.2237, 0.3559, "Collapses under subordinal phylogeny (q_6=0.336)"],
            ["Rodentia: log10(dDCJ) ~ log10(Lifespan) + log10(Mass)", 24, "OLS -0.3231 (p=0.0058)", 0.9841, "-0.0342 (0.0703)", 0.6310, 0.8185, "Non-significant after body-mass + phylogenetic control"],
            ["Rodentia: BRR ~ log10(Lifespan)", 24, "OLS -0.2959 (p=0.0002)", 0.9637, "-0.0853 (0.0513)", 0.1100, 0.1825, "Collapses under subordinal phylogeny (q_6=0.220)"],
            ["Rodentia: log10(dDCJ) ~ LQ", 24, "OLS -0.2268 (p=0.0026)", 0.9886, "-0.0192 (0.0398)", 0.6347, 0.7510, "Non-significant under PGLS (q_6=0.762)"],
            ["Rodentia: TermBranch_MacroBreaks ~ log10(Lifespan)", 24, "OLS -58.12 (p=0.2592)", 0.0000, "-58.12 (50.18)", 0.2592, 0.9842, "Reference-free terminal breaks null"],
            ["Rodentia: TermBranch_MacroRate ~ log10(Lifespan)", 24, "OLS -7.14 (p=0.3589)", 0.0000, "-7.14 (7.62)", 0.3589, 0.8831, "Reference-free terminal rate (/Myr) null"],
            ["Rodentia Within-Suborder: Myomorpha only (med 5.3 yr, dDCJ 263)", 15, "Spearman +0.006 (p=0.9823)", 0.0000, "-0.0307 (0.0562)", 0.5940, 0.5612, "Flat zero within Myomorpha; pooled signal is clade split"],
            ["Rodentia Within-Suborder: Sciuromorpha only (med 10.4 yr, dDCJ 135)", 7, "Spearman -0.667 (p=0.1019)", 0.0000, "-0.1140 (0.0625)", 0.1297, 0.7116, "Non-significant within Sciuromorpha (BM p=0.712)"],
            ["Primates: log10(dDCJ) ~ log10(Lifespan) + log10(Divergence)", 14, "Spearman -0.780 (p=0.0010)", 0.0000, "-0.7718 (0.7114)", 0.3013, 0.4053, "Collapses once 5.4-67.3 Myr human divergence is adjusted"],
            ["Primates: BRR ~ log10(Lifespan) + log10(Divergence)", 14, "Spearman -0.851 (p=0.0001)", 0.0000, "-0.4062 (0.3680)", 0.2931, 0.4085, "Collapses once 5.4-67.3 Myr human divergence is adjusted"],
        ],
    )
    # Polish S7d Panel B layout: merge Interpretation across H:P, wrap text, widen A and C
    ws7d.column_dimensions["A"].width = 44
    ws7d.column_dimensions["C"].width = 28
    pb_hdr_row = r7d + 3
    ws7d.merge_cells(start_row=pb_hdr_row, start_column=8, end_row=pb_hdr_row, end_column=16)
    for rr in range(pb_hdr_row + 1, pb_hdr_row + 11):
        ws7d.merge_cells(start_row=rr, start_column=8, end_row=rr, end_column=16)
        ws7d.cell(rr, 1).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws7d.cell(rr, 3).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws7d.cell(rr, 8).alignment = Alignment(horizontal="left", vertical="center", wrap_text=True)
        ws7d.row_dimensions[rr].height = 24
        for cc in [4, 6, 7]:
            ws7d.cell(rr, cc).number_format = "0.0000"

    # ── Sheet S7e: Independent Validation of Reference-Free Ancestral Reconstruction (Critique #3) ──
    s7e_meth = pd.read_csv(OUT_DIR / "step7c2_ancestral_method_comparison.csv")
    s7e_bench = pd.read_csv(OUT_DIR / "step7c2_simulated_truth_benchmark_summary.csv")
    s7e_pgls = pd.read_csv(OUT_DIR / "step7c2_signed_ancestral_pgls.csv")
    # Compact display columns for Panel A
    s7e_meth_disp = s7e_meth.rename(columns={
        "Missingness_Pct": "Missingness (%)",
        "Informative_Adjs": "Informative Adjs",
        "AncEuth_Adjs": "AncEuth Adjs",
        "AncMamm_Adjs": "AncMamm Adjs",
        "Euth_Linear_CARs": "Euth Linear CARs",
        "Euth_Conflicts_Resolved": "Euth Conflicts Resolved",
        "Jaccard_vs_SignedFitch_Euth": "Jaccard vs Signed Fitch",
        "Spearman_AncEuth_vs_SignedFitch": "AncEuth rho vs Signed Fitch",
        "Spearman_Term_vs_SignedFitch": "Term rho vs Signed Fitch",
    })
    ws7e, r7e = write_data_sheet(
        wb, "S7e_Ancestral_Validation",
        "Supplementary Table S7e. Independent Validation of Reference-Free Ancestral Karyotype Reconstruction (Signed Extremities, {0,1} Missing-Data Rule, Known-Truth Simulations, and Linear CAR Assembly)",
        "Panel A: Structural comparison across Unsigned Fitch, Signed-Extremity (g_t, g_h) Fitch, Signed Sankoff 2:1 (Dollo-weighted), DESCHRAMBLER/MGRA-Style Conflict-Free Linear CARs, Strict 100%-Core (3,559 genes, 0% missing), and Naive Missing=0 coding across 139 genomes (277 Upham nodes).",
        s7e_meth_disp,
    )
    # Panel B: Simulated Known-Truth Multichromosomal Benchmark
    bench_headers = [
        "Reconstructor (20 Full-Tree Reps, 5,540 Genomes)",
        "AncEuth Precision", "AncEuth Recall", "AncEuth F1 (Mean +/- SD)",
        "AncMamm Precision", "AncMamm Recall", "AncMamm F1 (Mean +/- SD)",
        "AncEuth Break rho (r)", "AncMamm Break rho", "Term Break rho (r)", "Term Mean Bias"
    ]
    bench_rows = []
    for _, br in s7e_bench.iterrows():
        bench_rows.append([
            br["Method"],
            round(float(br["Euth_Precision_Mean"]), 4),
            round(float(br["Euth_Recall_Mean"]), 4),
            f"{br['Euth_F1_Mean']:.4f} +/- {br['Euth_F1_SD']:.4f}",
            round(float(br["Mamm_Precision_Mean"]), 4),
            round(float(br["Mamm_Recall_Mean"]), 4),
            f"{br['Mamm_F1_Mean']:.4f} +/- {br['Mamm_F1_SD']:.4f}",
            f"{br['Euth_Break_Spearman_Mean']:.4f} ({br['Euth_Break_Pearson_Mean']:.4f})",
            round(float(br["Mamm_Break_Spearman_Mean"]), 4),
            f"{br['Term_Break_Spearman_Mean']:.4f} ({br['Term_Break_Pearson_Mean']:.4f})",
            round(float(br["Term_Break_MeanBias_Mean"]), 2),
        ])
    r7e_b = append_subpanel(
        ws7e, r7e + 2,
        "Panel B: Simulated Known-Truth Signed Multichromosomal Benchmark (G = 2,000 genes, C = 22 linear chromosomes; 65% inversions, 25% translocations, 5% fissions, 5% fusions; 1.67% leaf missingness)",
        bench_headers,
        bench_rows,
    )
    # Panel C: PGLS Summary Battery across all Methods & Break Scales (n = 126 Primary Non-Human Eutheria)
    pgls_126 = s7e_pgls[s7e_pgls["N"] == 126].copy()
    pgls_headers = [
        "Method", "Break Scale", "Cohort N", "Model",
        "OLS Beta", "OLS p", "Pagel Lambda", "PGLS Beta", "PGLS SE", "PGLS 95% CI", "PGLS p"
    ]
    pgls_rows = []
    for _, pr in pgls_126.iterrows():
        pgls_rows.append([
            pr["Method"], pr["Break_Scale"], int(pr["N"]), pr["Model"],
            round(float(pr["OLS_Beta"]), 4), round(float(pr["OLS_P"]), 5),
            round(float(pr["Pagel_Lambda"]), 4), round(float(pr["PGLS_Beta"]), 4),
            round(float(pr["PGLS_SE"]), 4), pr["PGLS_CI95"], round(float(pr["PGLS_P"]), 5)
        ])
    append_subpanel(
        ws7e, r7e_b + 2,
        "Panel C: Complete Pagel's Lambda PGLS Sensitivity Battery Across Signed, Linear CAR, Sankoff 2:1, and 100%-Core Reconstructions (n = 126 Primary Strict-QC Non-Human Eutheria; 0/144 valid models significant across n=126 & n=127)",
        pgls_headers,
        pgls_rows,
    )
    ws7e.column_dimensions["A"].width = 48
    ws7e.column_dimensions["B"].width = 16
    ws7e.column_dimensions["D"].width = 44
    ws7e.column_dimensions["J"].width = 22

    # ── Sheet S7f: PGLS Posterior Tree Topology Uncertainty Audit (Critique #8) ──
    s7f_div = pd.read_csv(OUT_DIR / "step7f_posterior_topology_diversity.csv")
    s7f_rub = pd.read_csv(OUT_DIR / "step7f_posterior_pgls_rubin_summary.csv")
    s7f_bb = pd.read_csv(OUT_DIR / "step7f_posterior_backbone_stratified.csv")

    div_disp = s7f_div[[
        "Posterior_Set", "Description", "N_Trees", "Matched_Species_Total",
        "Matched_Primary_Eutheria", "Unique_Pruned_Topologies",
        "Median_Norm_RF_vs_MCC", "Range_Norm_RF_vs_MCC", "Median_Pairwise_Norm_RF",
        "N_Atlantogenata", "N_Exafroplacentalia", "N_Epitheria"
    ]].copy()
    ws7f, r7f_a = write_data_sheet(
        wb, "S7f_Posterior_Tree_PGLS",
        "Supplementary Table S7f. Phylogenetic Tree Topology Uncertainty Audit Across 300 Official Upham et al. (2019) Posterior Trees",
        "Panel A: Topological diversity (unique pruned topologies, normalized Robinson-Foulds distances) and early-Eutherian backbone composition (Atlantogenata vs. Exafroplacentalia vs. Epitheria) across three official 100-tree Upham et al. (2019) posterior distributions (NDexp Completed, FBD Tip-Dated Zhou Backbone, and DNA-Only Unconstrained Topology).",
        div_disp,
    )

    rub_headers = [
        "Posterior_Set", "Model_ID", "Model_Specification", "n_Species", "Median_Lambda",
        "Rubin_Beta", "Rubin_SE", "Rubin_95CI", "Rubin_p",
        "Phylo_Var_FMI_Pct", "N_Trees_p_lt_005", "p_Value_Range"
    ]
    rub_rows = []
    for _, rr in s7f_rub.iterrows():
        ci_str = f"[{float(rr['Rubin_CI_Low']):+.4f}, {float(rr['Rubin_CI_High']):+.4f}]"
        p_rng = f"{float(rr['Min_p']):.4f} - {float(rr['Max_p']):.4f}"
        rub_rows.append([
            rr["Posterior_Set"], rr["Model_ID"], f"{rr['Cohort']} | {rr['Outcome']} ~ {rr['Predictor']}", int(rr["n_Species"]),
            round(float(rr["Median_Lambda"]), 4), round(float(rr["Rubin_Beta"]), 4),
            round(float(rr["Rubin_SE"]), 4), ci_str, round(float(rr["Rubin_p"]), 5),
            round(float(rr["Phylo_Variance_FMI_Pct"]), 2), int(rr["N_Trees_p_lt_005"]), p_rng
        ])
    r7f_b = append_subpanel(
        ws7f, r7f_a + 2,
        "Panel B. Rubin's Rules Posterior-Integrated Pagel's Lambda PGLS Across 11 Core, Ancestral, All-Mammal, and Rodentia Models x 3 Posterior Distributions (300 Trees Total; Dynamic Per-Tree Divergence Times)",
        rub_headers,
        rub_rows,
    )

    bb_headers = [
        "Posterior_Set", "Model_ID", "Early_Eutherian_Backbone", "N_Trees",
        "Median_Lambda", "Rubin_Beta", "Rubin_SE", "Rubin_95CI",
        "Rubin_p", "Min_p", "Max_p", "N_Trees_p_lt_005"
    ]
    bb_rows = []
    for _, br in s7f_bb.iterrows():
        ci_str = f"[{float(br['Rubin_CI_Low']):+.4f}, {float(br['Rubin_CI_High']):+.4f}]"
        bb_rows.append([
            br["Posterior_Set"], br["Model_ID"], br["Early_Eutherian_Backbone"], int(br["N_Trees"]),
            round(float(br["Median_Lambda"]), 4), round(float(br["Rubin_Beta"]), 4),
            round(float(br["Rubin_SE"]), 4), ci_str, round(float(br["Rubin_p"]), 5),
            round(float(br["Min_p"]), 5), round(float(br["Max_p"]), 5), int(br["N_Trees_p_lt_005"])
        ])
    append_subpanel(
        ws7f, r7f_b + 2,
        "Panel C. Early-Eutherian Backbone Stratification (Atlantogenata vs. Exafroplacentalia) Across Primary Eutherian PGLS Models (n = 126; 0/300 Trees Significant Under Either Rooting)",
        bb_headers,
        bb_rows,
    )
    ws7f.column_dimensions["A"].width = 24
    ws7f.column_dimensions["B"].width = 36
    ws7f.column_dimensions["C"].width = 48
    ws7f.column_dimensions["G"].width = 20
    ws7f.column_dimensions["H"].width = 24
    ws7f.column_dimensions["I"].width = 22
    ws7f.column_dimensions["L"].width = 18
    for r_i in range(5, 8):
        for c_i in (3, 4, 5, 6, 10, 11, 12):
            ws7f.cell(row=r_i, column=c_i).number_format = "#,##0"
        for c_i in (7, 9):
            ws7f.cell(row=r_i, column=c_i).number_format = "0.0000"
    # ── Sheet S7g: DCJ/BRR Saturation & Taxonomic Sampling Imbalance Audit ──
    df_sat_st = pd.read_csv(OUT_DIR / "step7g_brr_saturation_strata.csv")
    df_sat_pgls = pd.read_csv(OUT_DIR / "step7g_brr_saturation_pgls.csv")
    df_tax_pgls = pd.read_csv(OUT_DIR / "step7g_taxonomic_sampling_pgls.csv")
    ws7g, r7g = write_data_sheet(
        wb, "S7g_Saturation_Taxonomic_Audit",
        "Supplementary Table S7g. DCJ/BRR Upper-Boundary Saturation Audit & Taxonomic Sampling Imbalance (LOOO Across All 14 Eutherian Orders)",
        "Panel A: Divergence-stratum saturation profile (n = 138). Panel B: Boundary-free logit(BRR - 1), deep-divergence exclusions (>85 / >80 Myr), near-saturation exclusions (BRR > 1.75 / 1.70 / 1.65), and k_min = 3/10 PGLS (0/9 significant). Panel C: Order-equal-weighted, order-mean collapsed (n = 14), and Leave-One-Order-Out PGLS (31/32 non-significant; min p = 0.0343 excl. Cetacea BRR, Bonferroni p_adj = 1.00).",
        df_sat_st,
    )
    for rr in range(5, r7g + 1):
        ws7g.cell(rr, 3).number_format = "0.0"
        ws7g.cell(rr, 5).number_format = "0.0000"
        ws7g.cell(rr, 6).number_format = "0.0000"
    r_s7g = r7g + 2
    r_s7g = append_subpanel(
        ws7g, r_s7g,
        "Panel B. BRR Saturation Sensitivity PGLS Battery (Primary Strict-QC Eutheria, Pagel's lambda ML)",
        list(df_sat_pgls.columns),
        df_sat_pgls.values.tolist(),
    )
    pb_hdr = r_s7g - len(df_sat_pgls)
    for rr in range(pb_hdr + 1, pb_hdr + 1 + len(df_sat_pgls)):
        for cc in [3, 4, 5, 6, 7]:
            ws7g.cell(rr, cc).number_format = "0.0000"
        ws7g.cell(rr, 8).number_format = "0.00000"
    r_s7g += 2
    r_s7g = append_subpanel(
        ws7g, r_s7g,
        "Panel C. Taxonomic Sampling Imbalance: Order-Equal-Weighted, Order-Mean Collapsed (n = 16), and Systematic Leave-One-Order-Out (14 Eutherian Orders)",
        list(df_tax_pgls.columns),
        df_tax_pgls.values.tolist(),
    )
    pc_hdr7 = r_s7g - len(df_tax_pgls)
    for rr in range(pc_hdr7 + 1, pc_hdr7 + 1 + len(df_tax_pgls)):
        for cc in [3, 4, 5, 6, 7]:
            ws7g.cell(rr, cc).number_format = "0.0000"
        ws7g.cell(rr, 8).number_format = "0.00000"
    ws7g.column_dimensions["A"].width = 44


    _, r8 = write_data_sheet(
        wb, "S8_EBR_Hotspots",
        "Supplementary Table S8. Catalog of 221 Recurrent 1-Mb Evolutionary Breakpoint Hotspots on GRCh38.p14",
        "Windows broken in >= 20% of non-human mammals (>= 28/138 species) at k_min = 5.",
        s8,
    )
    s8b = pd.read_csv(OUT_DIR / "step8b_ebr_landscape_spatial_diagnostics.csv")
    ws8b, r8b = write_data_sheet(
        wb, "S8b_EBR_Landscape_Spatial",
        "Supplementary Table S8b. Full 3,040-Window Genomic Landscape, Spatial Autocorrelation, Ortholog-Anchor Adjustment, Circular-Shift Permutations, and Matched Controls",
        "Panel A: Continuous Newey-West HAC (maxlags = 5) regressions of log1p(Breaking_Mammals_N138) across all 3,040 windows and 2,938 callable GRCh38.p14 1-Mb bins.",
        s8b,
    )
    for rr in range(5, r8b + 1):
        ws8b.cell(rr, 8).number_format = "0.00E+00"

    r_s8b = r8b + 2
    r_s8b = append_subpanel(
        ws8b, r_s8b,
        "Panel B. Four-Stratum Genomic Landscape Across All 3,040 GRCh38.p14 1-Mb Windows (Lag-1 Spatial Autocorrelation: Pearson r = 0.2119, p = 5.67e-32; Spearman rho = 0.3491, p = 3.59e-87)",
        ["Breakage Stratum", "Windows (n)", "Median Genes/Mb", "Median Placed Orthologs", "Median GC (%)", "Median Repeat (%)", "Median SINE (%)", "Median SegDup (%)", "Mean SegDup (%)"],
        [
            ["Hotspot (>=28/138 mammals)", 221, 10.0, 7.4, 43.64, 51.96, 17.26, 5.24, 15.17],
            ["Intermediate (1-27/138)", 1754, 6.0, 4.9, 40.74, 51.22, 12.55, 0.39, 3.49],
            ["Zero-Break Gene-Bearing", 746, 3.0, 2.0, 39.10, 48.15, 9.85, 0.24, 6.69],
            ["Zero-Break Gene-Desert", 319, 0.0, 0.0, 36.46, 49.64, 5.16, 0.00, 3.57],
        ],
    )
    r_s8b += 2
    r_s8b = append_subpanel(
        ws8b, r_s8b,
        "Panel C. Chromosome-Matched Circular-Shift Permutation Tests (10,000 Permutations, n = 2,938 Callable Windows; Preserves Exact Within-Chromosome Spatial Autocorrelation)",
        ["Feature / Partial Residual Tested", "Observed Pearson r", "Empirical Permutation P (10,000x)", "Interpretation"],
        [
            ["log1p(Genes) [Unadjusted]", 0.4471, 0.0001, "Significant before anchor adjustment"],
            ["log1p(Ortholog_Anchors) [Unadjusted]", 0.4254, 0.0001, "Strong anchor-ascertainment effect"],
            ["GC_Pct [Unadjusted]", 0.3517, 0.0001, "Significant unadjusted; null in full HAC model"],
            ["Repeat_Total_Pct [Unadjusted]", 0.0720, 0.0033, "Significant; stronger in multivariate HAC"],
            ["log1p(SegDup_Pct) [Unadjusted]", 0.2626, 0.0001, "Strong unadjusted enrichment"],
            ["Genes | (GC + Repeat + SegDup)", 0.2750, 0.0001, "Survives without ortholog-anchor control"],
            ["Genes | (Orthologs + GC + Repeat + SegDup)", 0.0233, 0.2429, "ATTENUATED TO NULL after anchor adjustment"],
            ["SegDup | (Genes + Orthologs + GC + Repeat)", 0.1535, 0.0001, "ROBUST INDEPENDENT DRIVER"],
            ["Repeat | (Genes + Orthologs + GC + SegDup)", 0.1434, 0.0001, "ROBUST INDEPENDENT DRIVER"],
        ],
    )
    r_s8b += 2
    r_s8b = append_subpanel(
        ws8b, r_s8b,
        "Panel D. 1-to-1 Chromosome- & Covariate-Matched Control Comparisons (n = 218 Callable Hotspots vs. 218 Matched Non-Hotspots)",
        ["Matching Criteria (Same Chromosome)", "Hotspot Median Genes", "Matched Median Genes", "Genes Paired Wilcoxon P", "Hotspot Median SegDup (%)", "Matched Median SegDup (%)", "SegDup Paired Wilcoxon P"],
        [
            ["Chr + GC% + Repeat%", 11.0, 8.0, 9.42e-03, 5.75, 0.56, 1.19e-11],
            ["Chr + GC% + Repeat% + SegDup%", 11.0, 8.0, 5.39e-03, 5.75, 1.72, 9.29e-11],
            ["Chr + Orthologs + GC% + Repeat%", 11.0, 8.0, 7.99e-08, 5.75, 0.53, 6.18e-12],
            ["Chr + Orthologs + GC% + Repeat% + SegDup%", 11.0, 8.0, 4.74e-06, 5.75, 1.49, 1.21e-10],
        ],
    )
    for rr in range(r_s8b - 3, r_s8b + 1):
        ws8b.cell(rr, 4).number_format = "0.00E+00"
        ws8b.cell(rr, 7).number_format = "0.00E+00"

    # S8c: Phylogenetic Non-Independence Audit of EBR Hotspots (Critique #4 — Forensic Reanalysis v2)
    s8c_loci = pd.read_csv(OUT_DIR / "step8c_16p11_17p11_phylo_audit.csv")
    s8c_models = pd.read_csv(OUT_DIR / "step8c_ebr_phylo_recurrence_models.csv")
    s8c_perms = pd.read_csv(OUT_DIR / "step8c_ebr_phylo_circshift_perms.csv")
    s8c_hs = pd.read_csv(OUT_DIR / "step8c_ebr_221_hotspots_phylo_audit.csv").head(30)

    ws8c, r8c = write_data_sheet(
        wb, "S8c_EBR_Phylogenetic_Audit",
        "Supplementary Table S8c. Dual-Track Phylogenetic Non-Independence Audit of EBR Hotspots (276 Branches, GSC N_eff = 82.19, True Branch-Recurrence Bootstrap)",
        "Panel A: Dedicated audit of 16p11.2 (chr16:28-31 Mb) & 17p11.2 (chr17:15-21 Mb) across Track A (exact k_min=5) and Track B (adjacency-level Fitch & Sankoff 2:1; 0 accounting discrepancies). Panel B: Generalized recurrence models (n = 2,938 callable windows, HAC maxlags=5, aligned with S8b). Panel C: 10,000x circular-shift permutations. Panel D: Top 30 audited EBR hotspots.",
        s8c_loci,
    )
    for rr in range(5, r8c + 1):
        for cc in [4, 5, 9, 10, 20, 21, 22]:
            ws8c.cell(rr, cc).number_format = "0.00"
        for cc in [2, 3, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19]:
            ws8c.cell(rr, cc).number_format = "#,##0"

    r_s8c = r8c + 2
    r_s8c = append_subpanel(
        ws8c, r_s8c,
        "Panel B. Phylogenetic Recurrence Generalized Models Across All 2,938 Callable Windows (OLS-HAC maxlags=5 + Spatial Lag + Chr FE & NegBin GLMs; Aligned with S8b)",
        list(s8c_models.columns),
        s8c_models.values.tolist(),
    )
    pb_s8c_start = r8c + 4
    for rr in range(pb_s8c_start, pb_s8c_start + len(s8c_models)):
        ws8c.cell(rr, 3).number_format = "#,##0"
        ws8c.cell(rr, 4).number_format = "0.0000"
        ws8c.cell(rr, 6).number_format = "0.0000"
        ws8c.cell(rr, 7).number_format = "0.0000"
        ws8c.cell(rr, 8).number_format = "0.00"
        ws8c.cell(rr, 9).number_format = "0.00E+00"

    r_s8c += 2
    r_s8c = append_subpanel(
        ws8c, r_s8c,
        "Panel C. 10,000 Chromosome-Matched Circular-Shift Permutations on Phylogenetically Independent Outcomes (n = 2,938 Callable Windows)",
        list(s8c_perms.columns),
        s8c_perms.values.tolist(),
    )
    pc_s8c_start = r_s8c - len(s8c_perms) + 1
    for rr in range(pc_s8c_start, r_s8c + 1):
        ws8c.cell(rr, 3).number_format = "0.0000"
        ws8c.cell(rr, 4).number_format = "0.00E+00"

    r_s8c += 2
    r_s8c = append_subpanel(
        ws8c, r_s8c,
        "Panel D. Top 30 Most Phylogenetically Recurrent EBR Hotspots (Ranked by Adjacency-Level Non-Human Loss Branches; Full 221-Hotspot Audit in step8c_ebr_221_hotspots_phylo_audit.csv)",
        list(s8c_hs.columns),
        s8c_hs.values.tolist(),
    )
    pd_s8c_start = r_s8c - len(s8c_hs) + 1
    for rr in range(pd_s8c_start, r_s8c + 1):
        chr_v = str(ws8c.cell(rr, 1).value).strip()
        if chr_v.isdigit():
            ws8c.cell(rr, 1).value = f"chr{chr_v}"
        elif chr_v == "X":
            ws8c.cell(rr, 1).value = "chrX"
        ws8c.cell(rr, 1).alignment = ALIGN_C
        for cc in [4, 5, 9, 10, 20, 21, 22]:
            ws8c.cell(rr, cc).number_format = "0.00"
        for cc in [2, 3, 6, 7, 8, 11, 12, 13, 14, 15, 16, 17, 18, 19]:
            ws8c.cell(rr, cc).number_format = "#,##0"

    # S8d: EBR Hotspot Threshold Sensitivity Analysis (Critique #5)
    s8d_main = pd.read_csv(OUT_DIR / "step8d_ebr_threshold_sensitivity.csv")
    s8d_corr = pd.read_csv(OUT_DIR / "step8d_ebr_chr_rank_corr_matrix.csv")
    s8d_phylo = pd.read_csv(OUT_DIR / "step8d_ebr_phylo_threshold_sensitivity.csv")

    s8d_panel_a_cols = [
        "Threshold_Label", "Cutoff_Definition", "N_Hotspots_All3040", "Pct_All3040",
        "N_Hotspots_Callable2938", "ChrX_Hotspots", "Overlap_With_20Pct", "Jaccard_vs_20Pct",
        "Chr_Density_Spearman_rho_vs_20Pct", "Hotspot_Mean_SegDup_Pct", "NonHotspot_Mean_SegDup_Pct",
        "SegDup_Mean_Fold_Enrich", "HasSegDup_Fisher_OR", "CircShift_SegDup_p_2sided",
        "Logit_SegDup_OR_per_SD", "Logit_SegDup_p", "CircShift_Repeat_p_2sided",
        "Logit_Repeat_OR_per_SD", "Logit_Repeat_p", "Pct_Hotspots_Fitch_NH_Ge3",
        "Pct_Hotspots_PureHuman_k5"
    ]
    ws8d, r_s8d = write_data_sheet(
        wb, "S8d_EBR_Threshold_Sensitivity",
        "Supplementary Table S8d. EBR Hotspot Threshold Sensitivity Analysis (10%-30% Raw Cutoffs & Phylogenetic Loss Cutoffs)",
        "Panel A: Raw-species threshold sweep (10%, 15%, 20% primary, 25%, 30% of 138 mammals; n=3,040 total, n=2,938 callable) with Jaccard overlap, 23-chromosome rank correlation, SegDup/Repeat enrichment, 10,000x intra-chromosomal circular-shift permutations, and multivariable HC1 logistic regression. Panel B: Pairwise 23-chromosome Spearman rank correlation matrix. Panel C: Phylogenetic non-human loss threshold sweep (Fitch/Sankoff >= 2..6).",
        s8d_main[s8d_panel_a_cols],
        add_summary_row=False,
    )
    for rr in range(5, r_s8d + 1):
        for cc in [3, 5, 6, 7]:
            ws8d.cell(rr, cc).number_format = "#,##0"
        for cc in [4, 10, 11, 12, 13, 20, 21]:
            ws8d.cell(rr, cc).number_format = "0.00"
        for cc in [8, 9, 14, 15, 17, 18]:
            ws8d.cell(rr, cc).number_format = "0.0000"
        for cc in [16, 19]:
            ws8d.cell(rr, cc).number_format = "0.00E+00"

    r_s8d += 2
    r_s8d = append_subpanel(
        ws8d, r_s8d,
        "Panel B. Pairwise 23-Chromosome Hotspot Density Spearman Rank Correlation Matrix (10%-30% Cutoffs, Phylogenetic Loss Cutoffs, and Continuous Means)",
        list(s8d_corr.columns),
        s8d_corr.values.tolist(),
    )
    pb_start = r_s8d - len(s8d_corr) + 1
    for rr in range(pb_start, r_s8d + 1):
        for cc in range(2, len(s8d_corr.columns) + 1):
            ws8d.cell(rr, cc).number_format = "0.0000"

    s8d_panel_c_cols = [
        "Threshold_Label", "Cutoff_Definition", "N_Hotspots_All3040", "Pct_All3040",
        "ChrX_Hotspots", "Overlap_With_20Pct", "Chr_Density_Spearman_rho_vs_20Pct",
        "Hotspot_Mean_SegDup_Pct", "NonHotspot_Mean_SegDup_Pct", "SegDup_Mean_Fold_Enrich",
        "HasSegDup_Fisher_OR", "CircShift_SegDup_p_2sided", "Logit_SegDup_OR_per_SD",
        "Logit_SegDup_p", "CircShift_Repeat_p_2sided", "Logit_Repeat_OR_per_SD",
        "Logit_Repeat_p", "Retains_16p11_Core_29Mb", "Retains_17p11_Core_19Mb"
    ]
    r_s8d += 2
    r_s8d = append_subpanel(
        ws8d, r_s8d,
        "Panel C. Phylogenetically Independent Non-Human Loss Threshold Sensitivity (Fitch & Sankoff 2:1 Cutoffs, Immune to Human-Lineage Artifacts)",
        s8d_panel_c_cols,
        s8d_phylo[s8d_panel_c_cols].values.tolist(),
    )
    pc_start = r_s8d - len(s8d_phylo) + 1
    for rr in range(pc_start, r_s8d + 1):
        for cc in [3, 5, 6, 18, 19]:
            ws8d.cell(rr, cc).number_format = "#,##0"
        for cc in [4, 8, 9, 10, 11]:
            ws8d.cell(rr, cc).number_format = "0.00"
        for cc in [7, 12, 13, 15, 16]:
            ws8d.cell(rr, cc).number_format = "0.0000"
        for cc in [14, 17]:
            ws8d.cell(rr, cc).number_format = "0.00E+00"

    # Enrich S9 with ortholog-anchor normalization and architectural features from 3,040-window GRCh38 tracks
    df_win_s9 = pd.read_csv(OUT_DIR / "step8b_all_3040_windows_features.csv")
    df_win_s9["_chr_key"] = df_win_s9["Human_Chr"].astype(str).str.replace("^chr", "", regex=True)
    chr_arch = df_win_s9.groupby("_chr_key").agg(
        Mean_Placed_Orthologs=("Mean_Placed_Orthologs", "sum"),
        LINE1_Pct=("LINE_Pct", "mean"),
        Repeat_Total_Pct=("Repeat_Total_Pct", "mean"),
        SegDup_Pct=("SegDup_Pct", "mean"),
    ).reset_index()
    s9_tmp = s9.copy()
    s9_tmp["_chr_key"] = s9_tmp["Human_Chr"].astype(str).str.replace("^chr", "", regex=True)
    s9_enr = s9_tmp.merge(chr_arch, on="_chr_key", how="left").drop(columns=["_chr_key"])
    s9_enr["Ortholog_Placement_Pct"] = (100.0 * s9_enr["Mean_Placed_Orthologs"] / s9_enr["Protein_Coding_Genes"]).round(1)
    s9_enr["Placed_Orthologs_Per_Mb"] = (s9_enr["Mean_Placed_Orthologs"] / s9_enr["Span_Mb"]).round(2)
    s9_enr["InterChr_Per_1000Orth_Per_Mammal"] = (1000.0 * s9_enr["InterChromosomal_Breaks"] / (138.0 * s9_enr["Mean_Placed_Orthologs"])).round(3)
    s9_enr["IntraChr_Per_1000Orth_Per_Mammal"] = (1000.0 * s9_enr["IntraChromosomal_Breaks"] / (138.0 * s9_enr["Mean_Placed_Orthologs"])).round(3)
    s9_enr["InterChr_Share_Pct"] = (100.0 * s9_enr["InterChromosomal_Breaks"] / s9_enr["Total_Breaks_Across_138_Mammals"]).round(1)
    s9_enr["LINE1_Pct"] = s9_enr["LINE1_Pct"].round(1)
    s9_enr["Repeat_Total_Pct"] = s9_enr["Repeat_Total_Pct"].round(1)
    s9_enr["SegDup_Pct"] = s9_enr["SegDup_Pct"].round(1)
    # ── Sheet S8e: Spatial Lag Endogeneity Audit ──
    df_s8e = pd.read_csv(OUT_DIR / "step8e_spatial_lag_endogeneity.csv")
    ws8e, r8e = write_data_sheet(
        wb, "S8e_Spatial_Lag_Endogeneity",
        "Supplementary Table S8e. Spatial Lag Endogeneity Audit Across n = 2,938 Callable 1-Mb Windows (OLS-Wy HAC vs. Reduced Form, 2SLS-IV, Exact ML SAR & SEM)",
        "Compares endogenous OLS with spatial lag (W*y) against four endogeneity-free estimators (No-Lag Reduced-Form HAC, 2SLS-IV with W*X instruments, Exact ML SAR [Anselin 1988], and Exact ML SEM) for both raw breakage and Track B universal-adjacency Fitch non-human loss branches. Rows 5-14 use primary log1p-scaled covariates (log1p(SegDup_Pct), log1p(Genes), log1p(Anchors)) matched to S8b/S8c; Rows 15-24 report untransformed linear-covariate sensitivity (where extreme zero-anchor heterochromatic SegDup_Pct outliers attenuate linear SegDup slopes).",
        df_s8e,
    )
    for rr in range(5, r8e + 1):
        for cc in [3, 4, 6, 8]:
            ws8e.cell(rr, cc).number_format = "0.0000"
        for cc in [5, 7, 9]:
            ws8e.cell(rr, cc).number_format = "0.00E+00"
    ws8e.column_dimensions["A"].width = 30
    ws8e.column_dimensions["B"].width = 36

    # ── Sheet S8f: Centromere-Masked Phylogenetically Independent Hotspots (Table 4) ──
    df_s8f = pd.read_csv(OUT_DIR / "step8f_centromere_masked_phylo_hotspots.csv")
    ws8f, r8f = write_data_sheet(
        wb, "S8f_Centromere_Masked_Hotspots",
        "Supplementary Table S8f. Centromere-Masked Phylogenetically Independent EBR Hotspots (n = 460; >= 3 Independent Non-Human Losses in Both Track A & Track B)",
        "Excludes 196 pericentromeric windows (+/-2 Mb around every GRCh38 primary centromere), assembly-gap bins (<50% non-N), and zero-gene heterochromatin transitions. Primary definition requires >=3 independent non-human loss branches in both Track A (k_min=5) and Track B (universal Fitch). Top 10 rows match manuscript Table 4 verbatim (chrX:51-52 Mb flagged as Xp XAR <58 Mb).",
        df_s8f,
    )
    for rr in range(5, r8f + 1):
        ws8f.cell(rr, 3).number_format = "0.0"
        ws8f.cell(rr, 5).number_format = "0.00"
        ws8f.cell(rr, 6).number_format = "0.00"
        ws8f.cell(rr, 14).number_format = "0.0"
    ws8f.column_dimensions["P"].width = 28

    s9_enr = s9_enr.drop(columns=["Mean_Placed_Orthologs"])
    ws9, r9 = write_data_sheet(
        wb, "S9_Chromosome_Fragility",
        "Supplementary Table S9. Human Chromosome-Level Breakage Rates, Anchor-Normalized Rates, Architecture, and X-Chromosome Audit",
        "Across 138 non-human mammals (GRCh38.p14). Panel A: per-Mb and per-1,000-ortholog-anchor rates + UCSC Repeat/LINE-1/SegDup architecture; Panel B: clade-specific Chr X XAR/XCR breakdown.",
        s9_enr,
        add_summary_row=True,
    )
    # Fix summary row (r9 + 1) for percentage & rate columns J..Q to use AVERAGE instead of SUM
    sum_row_s9 = r9 + 1
    for col_idx in range(10, 18):
        col_l = get_column_letter(col_idx)
        c = ws9.cell(row=sum_row_s9, column=col_idx)
        c.value = f"=AVERAGE({col_l}5:{col_l}{r9})"
        c.number_format = "0.000" if col_idx in (15, 16) else ("0.00" if col_idx == 14 else "0.0")
    r_s9 = r9 + 3
    r_s9 = append_subpanel(
        ws9, r_s9,
        "Panel B. Chromosome X Alternative-Explanation Audit: Clade-Specific Inter-Chromosomal Breakage & XAR/XCR Partitioning",
        ["Mammalian Clade", "Species (n)", "Chr X Inter-Chr Breaks", "Inter-Chr Breaks / Species", "Xp XAR (<58 Mb) Breaks", "Xq XCR (>=58 Mb) Breaks", "Biological / Architectural Interpretation"],
        [
            ["Eutheria (Non-Human)", 129, 21, 0.163, "13 / 21", "8 / 21", "Strongly suppressed X-autosome breakage despite elevated LINE-1 (32.7%) & Repeat (61.5%)"],
            ["Metatheria (Marsupials)", 7, 10, 1.429, "10 / 10 (100%)", "0 / 10 (0%)", "8.8x Eutherian rate; 100% map to eutherian X-added region (XAR, 9.99-47.56 Mb), 0% on ancestral XCR"],
            ["Prototheria (Monotremes)", 2, 4, 2.000, "4 / 4 (100%)", "0 / 4 (0%)", "12.3x Eutherian rate; monotreme sex chromosomes are avian-Z-homologous (human X maps to autosomes)"],
            ["All Non-Human Mammals", 138, 35, 0.254, "27 / 35", "8 / 35", "Chr X: 9.2x lower per 100 Mb (7.1x lower per 1,000 ortholog anchors); intra-chr rate 0.87x autosomes"],
        ],
    )
    # Merge Panel B interpretation column across G..Q so long text never clips and aligns with Panel A width
    ws9.merge_cells(f"A{r_s9 - 5}:Q{r_s9 - 5}")
    style_merged(ws9, f"A{r_s9 - 5}:Q{r_s9 - 5}", font=FONT_SEC, fill=SUB_FILL, alignment=ALIGN_L)
    ws9.merge_cells(f"G{r_s9 - 4}:Q{r_s9 - 4}")
    style_merged(ws9, f"G{r_s9 - 4}:Q{r_s9 - 4}", font=FONT_HDR, fill=HEADER_FILL, alignment=ALIGN_HDR_L, border=CELL_BORDER)
    for rr in range(r_s9 - 3, r_s9 + 1):
        ws9.merge_cells(f"G{rr}:Q{rr}")
        style_merged(ws9, f"G{rr}:Q{rr}", font=FONT_DATA, alignment=ALIGN_L, border=CELL_BORDER)

    # S9b: Chromosome X Formal Statistical Validation (Critique #7)
    s9b_mod = pd.read_csv(OUT_DIR / "step9b_chrx_count_models.csv")
    s9b_clade = pd.read_csv(OUT_DIR / "step9b_chrx_clade_stratified.csv")
    s9b_diag = pd.read_csv(OUT_DIR / "step9b_chrx_heterogeneity_diagnostics.csv")

    ws9b, r_s9b = write_data_sheet(
        wb, "S9b_ChrX_Statistical_Validation",
        "Supplementary Table S9b. Formal Statistical Validation of Chromosome X Inter-Chromosomal Conservation (N = 138 Species x 23 Chromosomes = 3,174 Observations)",
        "Panel A: Whole-cohort Poisson, Negative Binomial (NB2), Species Fixed-Effects NB2, Two-Way (Species + Chr) Cluster-Robust NB2, Exchangeable GEE, Architecture-Adjusted NB2, and Intra-Chromosomal Negative Controls with Span_Mb and exact per-species Placed_Orthologs offsets. Panel B: Clade-stratified NB2 estimates (Eutheria n=129, Metatheria n=7, Prototheria n=2) with 95% CIs and 1,000x Order-Clustered Bootstrap. Panel C: Overdispersion LR test, Clade x ChrX interactions (NOTE: Metatheria 10/10 XAR events reflect ancestral autosomal state / eutherian XAR fusion, with 0/10 breaks on homologous XCR >=58 Mb; Prototheria human-X genes are wholly autosomal & non-homologous, NOT X suppression), and leave-one-order-out diagnostics.",
        s9b_mod,
        add_summary_row=False,
    )
    for rr in range(5, r_s9b + 1):
        for cc in [5, 6]:
            ws9b.cell(rr, cc).number_format = "#,##0"
        for cc in [7, 8, 9, 15]:
            ws9b.cell(rr, cc).number_format = "0.0000"
        for cc in [10, 11, 12, 13, 16]:
            ws9b.cell(rr, cc).number_format = "0.00"
        ws9b.cell(rr, 14).number_format = "0.00E+00"
        ws9b.cell(rr, 17).number_format = "#,##0.0"

    r_s9b += 2
    r_s9b = append_subpanel(
        ws9b, r_s9b,
        "Panel B. Clade-Stratified Chromosome X Inter-Chromosomal Count Models (Eutheria, Metatheria, Prototheria) with 95% CIs & 1,000x Order-Clustered Bootstrap",
        list(s9b_clade.columns),
        s9b_clade.values.tolist(),
    )
    pb9_start = r_s9b - len(s9b_clade) + 1
    for rr in range(pb9_start, r_s9b + 1):
        for cc in [2, 3, 4, 5, 6]:
            ws9b.cell(rr, cc).number_format = "#,##0"
        for cc in [8, 10, 11, 12, 17]:
            ws9b.cell(rr, cc).number_format = "0.0000"
        for cc in [13, 14, 15]:
            ws9b.cell(rr, cc).number_format = "0.00"
        ws9b.cell(rr, 16).number_format = "0.00E+00"

    r_s9b += 2
    r_s9b = append_subpanel(
        ws9b, r_s9b,
        "Panel C. Heterogeneity, Overdispersion LR Test, Clade x ChrX Interactions, Metatheria XAR/XCR Exact Test, and Leave-One-Order-Out Stability",
        list(s9b_diag.columns),
        s9b_diag.values.tolist(),
    )

    # ── S6f: Matched k_min=5 Null & Moffett–Di Pierro (2026) 2-Cut CBM Audit ──
    s6f_df = pd.read_csv(OUT_DIR / "step6f_kmin5_cbm_moffett2026_audit.csv")
    ws6f, r_s6f_end = write_data_sheet(
        wb,
        "S6f_kmin5_CBM_Moffett2026",
        "Table S6f. Matched k_min = 5 Null Filtering & Moffett-Di Pierro (2026) 2-Cut Correlated Breakage Model (CBM) Audit",
        "4 benchmark species: Unfiltered RBM vs. k_min=5-filtered RBM (100 reps), 2-cut CBM (geom_mean=5..100, 100 reps), and i.i.d. Gamma slot-rate heterogeneity (CV=4.0, 7.9; 40 reps). Note: Obs_Med_Len/KS_Stat reflect unmerged Table S4 vs. merged simulated blocks (retained for audit only); interpret BRR columns.",
        s6f_df,
    )
    for rr in range(5, 5 + len(s6f_df)):
        for cc in [4, 5, 6, 10]:
            ws6f.cell(rr, cc).number_format = "0.0000"
        for cc in [7, 8, 9]:
            ws6f.cell(rr, cc).number_format = "#,##0.0"

    # ── S7h: Rhinopithecus roxellana Assembly Forensics & Contig N50 Sensitivity PGLS ──
    s7h_df = pd.read_csv(OUT_DIR / "step7h_rhinopithecus_n50_sensitivity.csv")
    ws7h, r_s7h_end = write_data_sheet(
        wb,
        "S7h_Rhino_ContigN50_Audit",
        "Table S7h. Rhinopithecus roxellana Assembly Outlier Forensics & Contig N50 Sensitivity PGLS Audit",
        "Panel A: Pagel's lambda PGLS sensitivity excluding R. roxellana (GCF_007565055.1) and restricting to higher Contig N50 thresholds (>=5, 10, 20 Mb) plus Primates (n=14 vs. n=13).",
        s7h_df,
    )
    for rr in range(5, 5 + len(s7h_df)):
        ws7h.cell(rr, 3).number_format = "#,##0"
        for cc in [4, 5, 6, 8, 9, 10]:
            ws7h.cell(rr, cc).number_format = "0.0000"
        for cc in [7, 11]:
            ws7h.cell(rr, cc).number_format = "0.0000"

    r_s7h = r_s7h_end + 2
    forensics_cols = [
        "Species", "RefSeq_Assembly", "Divergence_Myr", "Contig_N50_Mb",
        "Scaffold_N50_Mb", "dDCJ_k5", "Rate_dDCJ_per_Myr", "BRR_k5",
        "Blocks_k5", "Same_Chr_Sign_Flips", "Inter_Chr_Switches",
    ]
    forensics_rows = [
        ["Rhinopithecus roxellana", "GCF_007565055.1", 20.935, 5.72, 144.56, 403, 19.2501, 1.8194, 605, 226, 12],
        ["Macaca thibetana", "GCF_024542745.1", 20.935, 48.62, "Chr-level", 66, 3.1526, "NA", "NA", 64, "NA"],
        ["Macaca nemestrina", "GCF_043159975.1", 20.935, 40.84, "Chr-level", 56, 2.6749, "NA", "NA", 57, "NA"],
        ["Mus musculus", "GCF_000001635.27", 74.19, 59.46, "Chr-level", 268, 3.6123, 1.7403, "NA", 97, "NA"],
    ]
    r_s7h = append_subpanel(
        ws7h, r_s7h,
        "Panel B. Assembly Contiguity and k_min=5 Orientation-Flip Comparison (R. roxellana vs. Macaques and Mus musculus)",
        forensics_cols,
        forensics_rows,
    )
    for rr in range(r_s7h - len(forensics_rows) + 1, r_s7h + 1):
        ws7h.cell(rr, 3).number_format = "0.000"
        ws7h.cell(rr, 4).number_format = "0.00"
        ws7h.cell(rr, 6).number_format = "#,##0"
        ws7h.cell(rr, 7).number_format = "0.0000"
        ws7h.cell(rr, 10).number_format = "#,##0"

    # ── Build Overview Dashboard (Unified width A:H = 8 columns) ──
    ws_ov.merge_cells("A1:H1")
    ws_ov["A1"] = "Supplementary Data Workbook — Mammalian Fragile Breakage & Longevity (140 Genomes)"
    style_merged(ws_ov, "A1:H1", font=FONT_TITLE, fill=HEADER_FILL, alignment=ALIGN_L)
    ws_ov.row_dimensions[1].height = 30

    ws_ov.merge_cells("A2:H2")
    ws_ov["A2"] = "Live cross-sheet KPI dashboard and order-level summary (Tables S1–S9b across 28 worksheets; Sources: NCBI RefSeq, AnAge, Upham et al. 2019)"
    style_merged(ws_ov, "A2:H2", font=FONT_SUBTITLE, fill=SUB_FILL, alignment=ALIGN_L)
    ws_ov.row_dimensions[2].height = 20
    ws_ov.row_dimensions[3].height = 10

    # 4 Symmetric KPI Cards across A:B, C:D, E:F, G:H (Rows 4-6)
    kpis = [
        ("A4:B4", "Total Mammalian Genomes", "A5:B5", f"=COUNTA(S1_Species_QC!D5:D{r1})", "0", "A6:B6", "19 Orders (NCBI RefSeq + AnAge)"),
        ("C4:D4", "Primary Strict-QC Eutheria", "C5:D5", f'=COUNTIF(S5_Rearrangement_Metrics!G5:G{r5},"YES")', "0", "C6:D6", "Non-human PGLS primary cohort"),
        ("E4:F4", "RBM Rejected (p < 0.01)", "E5:F5", f'=COUNTIF(S6_RBM_vs_FBM_Sims!P5:P{r6},"<0.01")', "0", "E6:F6", "100% of 138 non-human mammals"),
        ("G4:H4", "Recurrent 1-Mb EBR Hotspots", "G5:H5", f"=COUNTA(S8_EBR_Hotspots!A5:A{r8})", "0", "G6:H6", "Broken in >= 20% of mammals"),
    ]
    ws_ov.row_dimensions[4].height = 20
    ws_ov.row_dimensions[5].height = 28
    ws_ov.row_dimensions[6].height = 18

    for h_rng, h_txt, v_rng, v_formula, v_fmt, s_rng, s_txt in kpis:
        ws_ov.merge_cells(h_rng)
        ws_ov[h_rng.split(":")[0]] = h_txt
        style_merged(ws_ov, h_rng, font=FONT_KPI_H, fill=KPI_FILL, alignment=ALIGN_C, border=CELL_BORDER)

        ws_ov.merge_cells(v_rng)
        v_cell = ws_ov[v_rng.split(":")[0]]
        v_cell.value = v_formula
        v_cell.number_format = v_fmt
        style_merged(ws_ov, v_rng, font=FONT_KPI_V, fill=KPI_BODY_FILL, alignment=ALIGN_C, border=CELL_BORDER)

        ws_ov.merge_cells(s_rng)
        ws_ov[s_rng.split(":")[0]] = s_txt
        style_merged(ws_ov, s_rng, font=FONT_KPI_S, fill=KPI_BODY_FILL, alignment=ALIGN_C, border=CELL_BORDER)

    # 2 blank spacer rows (Rows 7-8)
    ws_ov.row_dimensions[7].height = 10
    ws_ov.row_dimensions[8].height = 10

    # Section 1: Live Order-Level Summary Table (Top 10 Orders by species count, Rows 9-21, Cols A:H)
    ws_ov.merge_cells("A9:H9")
    ws_ov["A9"] = "Order-Level Comparative Summary (Live Cross-Sheet Formulas from Tables S5 & S6; k_min = 5)"
    style_merged(ws_ov, "A9:H9", font=FONT_SEC, fill=SUB_FILL, alignment=ALIGN_L)
    ws_ov.row_dimensions[9].height = 22

    ov_headers = [
        "Mammalian Order",
        "Species (n)",
        "Mean Max Lifespan (yrs)",
        "Mean LQ",
        "Mean d_DCJ (k=5)",
        "Mean BRR (k=5)",
        "Mean F_eff (Slots)",
        "Mean Fragile %",
    ]
    ws_ov.row_dimensions[10].height = 26
    for c_idx, h in enumerate(ov_headers, start=1):
        c = ws_ov.cell(row=10, column=c_idx, value=h)
        c.font = FONT_HDR
        c.fill = HEADER_FILL
        c.border = CELL_BORDER
        c.alignment = ALIGN_HDR_L if c_idx == 1 else ALIGN_HDR_R

    top_orders = [
        "Carnivora", "Rodentia", "Artiodactyla", "Cetacea", "Primates",
        "Chiroptera", "Perissodactyla", "Lagomorpha", "Dasyuromorphia", "Monotremata"
    ]
    for idx, order_name in enumerate(top_orders):
        r = 11 + idx
        ws_ov.row_dimensions[r].height = 19
        row_vals = [
            order_name,
            f'=COUNTIF(S5_Rearrangement_Metrics!$D$5:$D${r5}, A{r})',
            f'=AVERAGEIF(S5_Rearrangement_Metrics!$D$5:$D${r5}, A{r}, S5_Rearrangement_Metrics!$H$5:$H${r5})',
            f'=AVERAGEIF(S5_Rearrangement_Metrics!$D$5:$D${r5}, A{r}, S5_Rearrangement_Metrics!$J$5:$J${r5})',
            f'=AVERAGEIF(S5_Rearrangement_Metrics!$D$5:$D${r5}, A{r}, S5_Rearrangement_Metrics!$T$5:$T${r5})',
            f'=AVERAGEIF(S5_Rearrangement_Metrics!$D$5:$D${r5}, A{r}, S5_Rearrangement_Metrics!$V$5:$V${r5})',
            f'=AVERAGEIF(S6_RBM_vs_FBM_Sims!$C$5:$C${r6}, A{r}, S6_RBM_vs_FBM_Sims!$Q$5:$Q${r6})',
            f'=AVERAGEIF(S6_RBM_vs_FBM_Sims!$C$5:$C${r6}, A{r}, S6_RBM_vs_FBM_Sims!$R$5:$R${r6})',
        ]
        fmts = [None, "#,##0", "0.0", "0.00", "#,##0.0", "0.000", "#,##0.0", "0.00"]
        for c_idx, (val, fmt) in enumerate(zip(row_vals, fmts), start=1):
            c = ws_ov.cell(row=r, column=c_idx, value=val)
            c.font = FONT_DATA
            c.border = CELL_BORDER
            c.alignment = ALIGN_L if c_idx == 1 else ALIGN_R
            if fmt:
                c.number_format = fmt

    # Total / Overall Row (Row 21)
    r_tot = 21
    ws_ov.row_dimensions[r_tot].height = 21
    tot_vals = [
        "All 138 Non-Human Mammals",
        f"=COUNTA(S5_Rearrangement_Metrics!A5:A{r5})",
        f"=AVERAGE(S5_Rearrangement_Metrics!H5:H{r5})",
        f"=AVERAGE(S5_Rearrangement_Metrics!J5:J{r5})",
        f"=AVERAGE(S5_Rearrangement_Metrics!T5:T{r5})",
        f"=AVERAGE(S5_Rearrangement_Metrics!V5:V{r5})",
        f"=AVERAGE(S6_RBM_vs_FBM_Sims!Q5:Q{r6})",
        f"=AVERAGE(S6_RBM_vs_FBM_Sims!R5:R{r6})",
    ]
    tot_fmts = [None, "#,##0", "0.0", "0.00", "#,##0.0", "0.000", "#,##0.0", "0.00"]
    for c_idx, (val, fmt) in enumerate(zip(tot_vals, tot_fmts), start=1):
        c = ws_ov.cell(row=r_tot, column=c_idx, value=val)
        c.font = FONT_BOLD
        c.border = TOTAL_BORDER
        c.fill = SUB_FILL
        c.alignment = ALIGN_L if c_idx == 1 else ALIGN_R
        if fmt:
            c.number_format = fmt

    # 2 blank spacer rows (Rows 22-23) before stacked native chart
    ws_ov.row_dimensions[22].height = 10
    ws_ov.row_dimensions[23].height = 10

    # Embedded Native BarChart anchored at A24 (spans cleanly within A:H)
    chart = BarChart()
    chart.type = "col"
    chart.style = 10
    chart.title = "Mean Linear DCJ Rearrangement Distance (k_min = 5) Across Major Mammalian Orders"
    chart.y_axis.title = "Mean d_DCJ (Rearrangement Steps)"
    chart.x_axis.title = "Mammalian Order"
    chart.legend = None
    chart.width = 24.0
    chart.height = 10.0

    data_ref = Reference(ws_ov, min_col=5, min_row=10, max_row=20)
    cats_ref = Reference(ws_ov, min_col=1, min_row=11, max_row=20)
    chart.add_data(data_ref, titles_from_data=True)
    chart.set_categories(cats_ref)
    chart.series[0].graphicalProperties.solidFill = PRIMARY
    ws_ov.add_chart(chart, "A24")

    # Compute safe row below chart: 24 + int(10.0 / 0.5) + 3 = 47
    dir_start = 47
    ws_ov.merge_cells(f"A{dir_start}:H{dir_start}")
    ws_ov[f"A{dir_start}"] = "Workbook Directory & Data Provenance"
    style_merged(ws_ov, f"A{dir_start}:H{dir_start}", font=FONT_SEC, fill=SUB_FILL, alignment=ALIGN_L)
    ws_ov.row_dimensions[dir_start].height = 22

    dir_rows = [
        ("S1_Species_QC", "140 mammals across 19 orders; NCBI RefSeq assembly metrics, AnAge longevity/mass/LQ, and QC flags."),
        ("S2_Divergence_Myr", "140-species divergence times from Homo sapiens and terminal branch lengths (Upham et al., 2019 MCC tree)."),
        ("S3_Ortholog_Extraction", "139 assembly-clean genomes; nuclear protein-coding genes and placed 1-to-1 orthologs."),
        ("S4_Synteny_Blocks", "138 non-human mammals; collinear synteny block counts and gene coverage at k_min = 3, 5, and 10."),
        ("S5_Rearrangement_Metrics", "138 non-human mammals; exact d_DCJ, d_BP, BRR, and rearrangement rates across all three resolutions."),
        ("S6_RBM_vs_FBM_Sims", "138 non-human mammals; 4,140,000 Monte Carlo simulations (10,000/species x 3 null models: Uniform RBM, Gamma CV=1, Length-Weighted RBM), Z-scores, p-values, F_eff, and fragile %."),
        ("S6b_Feff_Distribution_Models", "138 non-human mammals; homogeneous binary occupancy F_eff with per-species 95% stochastic CIs, continuous Gamma/Log-Normal & Leaky 90/10-80/20 fragility models, and 2,000-replicate forward MC validation."),
        ("S6e_Gamma_CV_Sweep", "Multi-CV Gamma heterogeneity null sweep (CV = 0.5 to 8.0) across all 138 genomes: 138/138 reject up through CV = 4.0, null crossover near CV = 8.0 matching fitted CV = 7.90."),
        ("S6c_Event_Based_Null", "138 non-human mammals; 138,000 full 23-chromosome viable linear multichromosomal evolutions (paired inversions, balanced translocations, 5% fission, 5% fusion) vs. slot-occupancy null."),
        ("S6d_Native_Length_Null", "138 non-human mammals; 1,380,000 species-specific native orthologous intergenic length-weighted RBM simulations vs. GRCh38.p14 length-weighted null."),
        ("S6f_kmin5_CBM_Moffett2026", "Matched k_min=5 null filtering audit & Moffett-Di Pierro (2026) 2-cut Correlated Breakage Model (CBM, geom_mean=5..100) vs. RBM and Gamma FBM (4 benchmark species; KS block-length fit)."),
        ("S7_PGLS_Models", "17 Pagel's lambda PGLS vs. OLS models across primary, LQ, multi-resolution, and cohort sensitivity tests."),
        ("S7b_PGLS_Diagnostics", "PGLS over-adjustment, rearrangement tempo, Pagel lambda 95% CIs, OU/EB AICs, whitened residuals, VIFs, Huber-IRLS PGLS, and 100-tree perturbation."),
        ("S7c_Ancestral_Branch_PGLS", "Reference-free Fitch-parsimony Ancestral Placental & Mammalian karyotype and terminal-branch PGLS sensitivity analysis (n = 126 & n = 127)."),
        ("S7d_Within_Order_PGLS", "Within-order Pagel's lambda & BM PGLS, BH-FDR/Bonferroni multiple-testing corrections across 6 orders, and Rodentia (n = 24) subordinal sensitivity."),
        ("S7e_Ancestral_Validation", "Independent validation of reference-free ancestral reconstruction: signed extremities (g_t, g_h), DESCHRAMBLER/MGRA-style Linear CARs, 100%-core (3,559 genes) {0,1} rule audit, 20-rep known-truth simulations, and 144-model PGLS battery."),
        ("S7f_Posterior_Tree_PGLS", "Phylogenetic topology uncertainty audit across 300 official Upham et al. (2019) posterior trees (NDexp, FBD tip-dated, DNA-only topoFree): RF topological diversity, Rubin's Rules pooled PGLS (11 models x 3 sets), FMI%, and Atlantogenata vs. Exafroplacentalia backbone stratification."),
        ("S7g_Saturation_Taxonomic_Audit", "DCJ/BRR upper-boundary saturation audit (divergence strata, boundary-free logit(BRR-1), deep-divergence & BRR cutoffs, k=3/10) and taxonomic sampling imbalance audit (order-equal-weighted, order-mean n=14, 14-order LOOO: 31/32 null)."),
        ("S7h_Rhino_ContigN50_Audit", "Rhinopithecus roxellana (GCF_007565055.1; 226 same-chr sign flips) outlier forensics & Contig N50 sensitivity PGLS (excl. R. roxellana n=125; N50>=5/10/20 Mb; Primates n=14 vs 13)."),
        ("S8_EBR_Hotspots", "221 recurrent 1-Mb evolutionary breakpoint hotspots on GRCh38.p14 broken in >= 20% of mammals."),
        ("S8b_EBR_Landscape_Spatial", "Full 3,040-window genomic landscape, HAC + spatial-lag regressions, ortholog-anchor control, 10,000x circular-shift permutations, and matched controls."),
        ("S8c_EBR_Phylogenetic_Audit", "Phylogenetic non-independence audit of EBR hotspots: 276-branch Fitch/Sankoff mapping, GSC N_eff = 82.19, 1,000x order-cluster & true branch-recurrence bootstraps, 16p11.2/17p11.2 audit, HAC/NegBin recurrence models, and 10,000x circular-shift permutations."),
        ("S8d_EBR_Threshold_Sensitivity", "EBR hotspot threshold sensitivity (10%-30% raw & Fitch/Sankoff >= 2..6 phylogenetic cutoffs): Jaccard overlap, 23-chr Spearman rank correlations, SegDup/Repeat enrichment, 10,000x circular-shift permutations, and HC1 multivariable logit."),
        ("S8e_Spatial_Lag_Endogeneity", "Spatial lag endogeneity audit across n = 2,938 callable 1-Mb windows comparing endogenous OLS-Wy HAC with No-Lag Reduced-Form HAC, 2SLS-IV (W*X), Exact ML SAR, and Exact ML SEM."),
        ("S8f_Centromere_Masked_Hotspots", "Centromere-masked (+/-2 Mb) phylogenetically independent EBR hotspots (n = 460; >=3 independent non-human losses in both Track A & Track B; 239 with >=80% branch bootstrap; source of Table 4)."),
        ("S9_Chromosome_Fragility", "23 human chromosomes (Autosomes + X) with per-Mb & anchor-normalized breakage rates, repeat/SegDup architecture, and clade-specific Chr X XAR/XCR audit."),
        ("S9b_ChrX_Statistical_Validation", "Formal species-by-chromosome count validation (N = 3,174): Poisson vs NB2, Species FE, Two-Way (Species+Chr) & GEE SEs, architecture-adjusted IRR, clade-stratified 95% CIs (Eutheria/Metatheria/Prototheria), Clade x ChrX interactions, and Metatheria XAR/XCR exact test."),
    ]
    for offset, (tab_name, desc) in enumerate(dir_rows, start=1):
        r = dir_start + offset
        ws_ov.row_dimensions[r].height = 28 if len(desc) > 105 else 20
        c1 = ws_ov.cell(row=r, column=1, value=tab_name)
        c1.font = FONT_BOLD
        c1.alignment = ALIGN_L
        c1.border = CELL_BORDER
        ws_ov.merge_cells(f"B{r}:H{r}")
        ws_ov[f"B{r}"] = desc
        style_merged(ws_ov, f"B{r}:H{r}", font=FONT_DATA, alignment=Alignment(horizontal="left", vertical="center", wrap_text=True), border=CELL_BORDER)

    # Set clean balanced column widths on Overview
    ov_widths = {"A": 32, "B": 13, "C": 18, "D": 13, "E": 16, "F": 15, "G": 16, "H": 15}
    for col_l, w in ov_widths.items():
        ws_ov.column_dimensions[col_l].width = w

    ws_ov.freeze_panes = "A11"

    # 0. Global Post-Pass: Clean extra spaces in S7 and auto-size/wrap any clipped columns across all data sheets
    if "S7_PGLS_Models" in wb.sheetnames:
        ws_s7_clean = wb["S7_PGLS_Models"]
        for rr in range(5, ws_s7_clean.max_row + 1):
            v = ws_s7_clean.cell(rr, 1).value
            if isinstance(v, str) and "  " in v:
                ws_s7_clean.cell(rr, 1).value = " ".join(v.split())

    for sh_name in wb.sheetnames:
        if sh_name == "Overview":
            continue
        ws_c = wb[sh_name]
        merged_cells_set = set()
        for rng in ws_c.merged_cells.ranges:
            for rr in range(rng.min_row, rng.max_row + 1):
                for cc in range(rng.min_col, rng.max_col + 1):
                    merged_cells_set.add((rr, cc))
        for cc in range(1, ws_c.max_column + 1):
            col_l = get_column_letter(cc)
            cur_w = ws_c.column_dimensions[col_l].width or 12
            needed_w = cur_w
            for rr in range(4, ws_c.max_row + 1):
                if (rr, cc) in merged_cells_set:
                    continue
                if cc == 1 and ws_c.cell(rr, 2).value is None:
                    continue
                val = ws_c.cell(rr, cc).value
                if isinstance(val, str):
                    if len(val) > needed_w:
                        needed_w = min(max(needed_w, len(val) + 3), 46)
                    if len(val) > 42:
                        old_a = ws_c.cell(rr, cc).alignment
                        ws_c.cell(rr, cc).alignment = Alignment(
                            horizontal=old_a.horizontal if old_a and old_a.horizontal else "left",
                            vertical="center",
                            wrap_text=True,
                        )
                        lines_est = max(2, int((len(val) + 41) // 42))
                        cur_h = ws_c.row_dimensions[rr].height or 19
                        ws_c.row_dimensions[rr].height = max(cur_h, lines_est * 15)
            if needed_w > cur_w:
                ws_c.column_dimensions[col_l].width = needed_w

    # 1. Save Workbook
    out_path = OUT_DIR / "Supplementary_Tables_S1_to_S9.xlsx"
    wb.save(str(out_path))
    print(f"Saved initial workbook: {out_path}")

    # 2. Recalculate via Headless LibreOffice
    recalc_dir = MID_DIR / "recalc_tmp"
    recalc_dir.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
        subprocess.run(
            [
                "libreoffice",
                f"-env:UserInstallation=file://{lo_profile}",
                "--headless", "--nologo", "--nolockcheck", "--norestore",
                "--calc", "--convert-to", "xlsx",
                "--outdir", str(recalc_dir), str(out_path),
            ],
            env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
            timeout=60,
            check=True,
        )
    shutil.move(recalc_dir / out_path.name, out_path)
    shutil.rmtree(recalc_dir, ignore_errors=True)
    print("LibreOffice formula recalculation complete.")

    # 3. Validate with bundled validate_excel.py
    subprocess.run(
        ["python3", "scripts/verify_all_results.py", "--skip-sha"],
        check=True,
    )

    # 4. Convert to PDF and render Overview + contact sheet PNGs
    with tempfile.TemporaryDirectory(prefix="lo_profile_") as lo_profile:
        subprocess.run(
            [
                "libreoffice",
                f"-env:UserInstallation=file://{lo_profile}",
                "--headless", "--nologo", "--nolockcheck", "--norestore",
                "--calc", "--convert-to", "pdf",
                "--outdir", str(MID_DIR), str(out_path),
            ],
            env={**os.environ, "HOME": "/tmp", "TMPDIR": "/tmp"},
            timeout=60,
            check=True,
        )
    pdf_path = MID_DIR / f"{out_path.stem}.pdf"
    doc = pdfium.PdfDocument(str(pdf_path))
    tiles = []
    try:
        # Render Page 1 (Overview) + representative sample pages up to 6 tiles for crisp contact sheet
        sample_indices = sorted(set([0, 1, min(len(doc) - 1, 2), min(len(doc) - 1, len(doc) // 2), max(0, len(doc) - 2), len(doc) - 1]))
        cols = 3
        tw = 720
        for i in sample_indices:
            im = doc[i].render(scale=2.0).to_pil().convert("RGB")
            img_path = (MID_DIR / f"{out_path.stem}_page_{i + 1}.png").resolve()
            im.save(str(img_path))
            tiles.append(im.resize((tw, max(1, int(round(im.height * tw / max(1, im.width)))))))
            print(f"Rendered Excel preview: {img_path}")
        print(f"Total Excel PDF pages: {len(doc)}")
    finally:
        doc.close()

    if len(tiles) >= 2:
        th = max(t.height for t in tiles)
        rows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (cols * (tw + 10) + 10, rows * (th + 10) + 10), (64, 64, 64))
        for idx, t in enumerate(tiles):
            sheet.paste(t, (10 + (idx % cols) * (tw + 10), 10 + (idx // cols) * (th + 10)))
        sheet_path = (MID_DIR / f"{out_path.stem}_contact_sheet.png").resolve()
        sheet.save(str(sheet_path))
        print(f"Contact sheet: {sheet_path} ({len(tiles)} pages)")


if __name__ == "__main__":
    main()
