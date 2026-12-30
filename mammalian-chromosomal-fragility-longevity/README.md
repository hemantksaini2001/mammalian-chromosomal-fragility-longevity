# Mammalian Chromosomal Fragility and Longevity (140 Genomes)

Data, analysis scripts, figures, and supplementary files for:

**Phylogenetic Confounding Nullifies Apparent Longevity-Rearrangement Links While Confirming Fragile Breakage Across 140 Mammals**  
Hemant K. Saini ([ORCID: 0009-0000-2163-019X](https://orcid.org/0009-0000-2163-019X), hemantksaini2@gmail.com) and Jitendra Kumar Meena  
Jaipur, Rajasthan, India / Indian Institute of Technology Madras, Chennai, Tamil Nadu, India

## Summary of the study

We analyzed 140 mammalian reference genomes across 19 orders (131 Eutheria, 7 Metatheria, 2 Prototheria; 126 strict-QC Eutheria in the primary PGLS panel) using 13,996 universal single-copy orthologous markers and 138 pairwise linear-DCJ comparisons against GRCh38 (median d_DCJ = 147.5, median BRR = 1.5178 at k_min = 5).

Two main patterns emerge from the analyses. First, chromosomal breakage is strongly non-random: the uniform Random Breakage Model is rejected in all 138 non-human mammals (Bonferroni-corrected p = 1.0e-4), and remains rejected under Gamma heterogeneity (138/138), human and native length-weighted nulls (136/138), event-based multi-chromosome nulls (136/138), while in a 4-species matched k_min = 5 benchmark, filtering removes excess reuse in Pan troglodytes (Z = +0.54) and 2-cut Correlated Breakage Model inversions narrow excess reuse in deeper lineages. Across the human reference, 460 centromere-masked phylogenetic breakpoint hotspots (221 raw-prevalence reference hotspots) are enriched in repeat- and segmental-duplication-rich architecture (pure terminal-branch HAC p <= 4.47e-6), whereas Eutherian Chromosome X shows 11.3-fold lower ortholog-normalized inter-chromosomal breakage than autosomes (NB2 IRR = 0.0887, p = 1.87e-10). Second, the apparent negative OLS association between maximum lifespan and rearrangement burden (d_DCJ beta = -0.1958; BRR beta = -0.1518) disappears once phylogeny is accounted for with Pagel's lambda PGLS (LRT = 78.19 and 99.24, p < 1e-15; body-mass-adjusted d_DCJ 95% CI -0.0945 to +0.0816, or -19.5% to +20.7%). The null result for cumulative rearrangement distance (d_DCJ) holds across 300 Upham et al. (2019) posterior trees (NDexp, FBD, topoFree), signed ancestral linear-CAR reconstructions (0/144), within-order regressions, and higher-contiguity assemblies (contig N50 >= 5, 10, 20 Mb), whereas BRR_k5 turns nominally negative in higher-contiguity cohorts (p = 0.0135-0.0253).

## What is in this repository

- `manuscript/` contains the main manuscript (`Mammalian_Chromosomal_Fragility_Longevity_Manuscript.docx`), the supplementary text (`Supplementary_Methods_and_Notes.docx`), and the 28-sheet supplementary workbook (`Supplementary_Tables_S1_to_S9.xlsx`).
- `data/` holds the pruned 140-species phylogeny (`mammals_pruned_upham2019.nwk`), the Upham et al. (2019) MCC tree (`upham2019_mcc.tre`), the curated species/QC table (`species_master_table_qc.csv`), the 3,040-window genomic feature tables, and all intermediate and final result CSVs (`step2_*.csv` through `step9b_*.csv`).
- `figures/` contains the four high-resolution manuscript figures (`Fig1` through `Fig4`).
- `scripts/` contains the Python scripts used for QC, null simulations, PGLS robustness audits, EBR and Chromosome X analyses, workbook generation, and checksum verification.
- `SHA256SUMS.txt` lists SHA-256 hashes for every file in the repository.

## Running the verification and analysis scripts

Install the Python dependencies and run the integrity check from the repository root:

```bash
pip install -r requirements.txt
python3 scripts/verify_all_results.py
```

`verify_all_results.py` checks all SHA-256 hashes, verifies core cohort and rearrangement statistics directly from `data/`, and inspects all 28 sheets and 41 cached formulas in `manuscript/Supplementary_Tables_S1_to_S9.xlsx`.

The following scripts run directly against the files included in `data/` without any extra downloads:
- `scripts/verify_all_results.py`
- `scripts/step1_verify_species_panel.py`
- `scripts/run_additional_technical_audits.py`
- `scripts/run_ebr_threshold_sensitivity.py`
- `scripts/run_event_based_null.py`
- `scripts/build_supplementary_excel.py`
- `scripts/rebuild_excel_compatible.py`

Six upstream scripts (`run_native_length_null.py`, `run_cbm_and_rhino_audit.py`, `run_signed_ancestral_validation.py`, `run_ebr_phylogenetic_audit.py`, `run_chrx_statistical_validation.py`, and `run_pgls_posterior_topology_audit.py`) read the full NCBI RefSeq gene-coordinate tables (`intermediate/step3_coords/`), per-species synteny JSONs (`intermediate/step4_synteny/`), or the Upham et al. (2019) posterior tree archives (`intermediate/upham_posteriors/`). Because those raw intermediate files total ~181 MB, they are omitted from the repository; all derived output tables produced by those scripts are archived in `data/`.

## Data sources and license

Genomes and gene annotations come from NCBI RefSeq (GRCh38.p14 and 139 non-human mammalian reference assemblies), lifespan and body-mass records from AnAge (Build 15), and divergence times and trees from Upham et al. (2019, PLOS Biology 17(12): e3000494). Code and derived data are shared under the MIT License (see `LICENSE`).
