"""
Step 1: Verify Chromosome-Level RefSeq Genomes (NCBI Datasets v2 API)
and Merge AnAge Lifespan / Body-Mass Traits for Paired Mammalian Panel.

Usage:
    python3 step1_verify_species_panel.py
    # Optional: if AnAge zip download is blocked, download anage_data.txt manually
    # from https://genomics.senescence.info/species/index.html and place it in the same folder.
"""

import csv
import io
import json
import os
import time
import urllib.parse
import urllib.request
import zipfile

# 20-species clade-paired mammalian panel (10 Long-Lived vs. 10 Short-Lived)
SPECIES_PANEL = [
    # Clade 1: Rodentia
    ("Rodentia", "Long-Lived", "Heterocephalus glaber", "Naked mole-rat"),
    ("Rodentia", "Long-Lived", "Sciurus carolinensis", "Eastern gray squirrel"),
    ("Rodentia", "Short-Lived", "Mus musculus", "House mouse"),
    ("Rodentia", "Short-Lived", "Rattus norvegicus", "Brown rat"),
    # Clade 2: Laurasiatheria (Chiroptera vs. Eulipotyphla)
    ("Chiroptera/Eulipotyphla", "Long-Lived", "Rhinolophus ferrumequinum", "Greater horseshoe bat"),
    ("Chiroptera/Eulipotyphla", "Long-Lived", "Myotis myotis", "Greater mouse-eared bat"),
    ("Chiroptera/Eulipotyphla", "Short-Lived", "Sorex araneus", "Eurasian shrew"),
    ("Chiroptera/Eulipotyphla", "Short-Lived", "Erinaceus europaeus", "European hedgehog"),
    # Clade 3: Primates
    ("Primates", "Long-Lived", "Homo sapiens", "Human"),
    ("Primates", "Long-Lived", "Pan troglodytes", "Chimpanzee"),
    ("Primates", "Short-Lived", "Microcebus murinus", "Gray mouse lemur"),
    ("Primates", "Short-Lived", "Callithrix jacchus", "Common marmoset"),
    # Clade 4: Cetartiodactyla
    ("Cetartiodactyla", "Long-Lived", "Balaenoptera musculus", "Blue whale"),
    ("Cetartiodactyla", "Long-Lived", "Tursiops truncatus", "Bottlenose dolphin"),
    ("Cetartiodactyla", "Short-Lived", "Sus scrofa", "Domestic pig"),
    ("Cetartiodactyla", "Short-Lived", "Ovis aries", "Sheep"),
    # Clade 5: Afrotheria & Carnivora
    ("Afrotheria/Carnivora", "Long-Lived", "Loxodonta africana", "African savanna elephant"),
    ("Afrotheria/Carnivora", "Long-Lived", "Ursus arctos", "Brown bear"),
    ("Afrotheria/Carnivora", "Short-Lived", "Mustela erminea", "Stoat"),
    ("Afrotheria/Carnivora", "Short-Lived", "Vulpes vulpes", "Red fox"),
]

NCBI_API_BASE = "https://api.ncbi.nlm.nih.gov/datasets/v2/genome/taxon"
ANAGE_ZIP_URL = "https://genomics.senescence.info/species/dataset.zip"
HEADERS = {"User-Agent": "MammalSyntenyLongevityStudy/1.0 (Academic Research)"}


def fetch_ncbi_chromosome_refseq(species_name):
    """Query NCBI Datasets v2 API for annotated chromosome-level RefSeq assembly."""
    taxon = urllib.parse.quote(species_name)
    url = (
        f"{NCBI_API_BASE}/{taxon}/dataset_report"
        "?filters.assembly_source=refseq"
        "&filters.has_annotation=true"
        "&filters.assembly_level=chromosome"
        "&filters.assembly_level=complete_genome"
        "&page_size=5"
    )
    req = urllib.request.Request(url, headers=HEADERS)
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"status": f"API_ERROR: {e}"}

    reports = data.get("reports", [])
    if not reports:
        return {"status": "NO_CHROMOSOME_REFSEQ_FOUND"}

    # Prefer the official reference assembly if flagged, otherwise take first
    chosen = reports[0]
    for r in reports:
        if r.get("assembly_info", {}).get("refseq_category") == "reference genome":
            chosen = r
            break

    ainfo = chosen.get("assembly_info", {})
    astats = chosen.get("assembly_stats", {})
    annot = chosen.get("annotation_info", {})
    gene_counts = annot.get("stats", {}).get("gene_counts", {})

    return {
        "status": "OK",
        "accession": chosen.get("accession", ""),
        "assembly_name": ainfo.get("assembly_name", ""),
        "assembly_level": ainfo.get("assembly_level", ""),
        "release_date": ainfo.get("release_date", ""),
        "scaffold_n50": astats.get("scaffold_n50", ""),
        "contig_n50": astats.get("contig_n50", ""),
        "protein_coding_genes": gene_counts.get("protein_coding", ""),
    }


def load_anage_traits(local_path="anage_data.txt"):
    """Load AnAge traits from local file or download official AnAge zip."""
    text = None
    if os.path.exists(local_path):
        with open(local_path, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    else:
        try:
            req = urllib.request.Request(ANAGE_ZIP_URL, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=30) as resp:
                zbytes = io.BytesIO(resp.read())
            with zipfile.ZipFile(zbytes) as zf:
                for name in zf.namelist():
                    if name.endswith(".txt"):
                        text = zf.read(name).decode("utf-8", errors="replace")
                        with open(local_path, "w", encoding="utf-8") as out:
                            out.write(text)
                        break
        except Exception as e:
            print(f"[Warning] Could not auto-download AnAge ({e}). "
                  f"Download anage_data.txt from HAGR and re-run to populate traits.")
            return {}

    if not text:
        return {}

    traits = {}
    reader = csv.DictReader(io.StringIO(text), delimiter="\t")
    for row in reader:
        genus = (row.get("Genus") or "").strip()
        sp = (row.get("Species") or "").strip()
        sci_name = f"{genus} {sp}".strip()
        if sci_name:
            traits[sci_name] = {
                "max_longevity_yrs": row.get("Maximum longevity (yrs)", "").strip(),
                "adult_weight_g": row.get("Adult weight (g)", "").strip(),
                "longevity_residual_pct": row.get("Maximum longevity residual (%)", "").strip(),
                "data_quality": row.get("Data quality", "").strip(),
            }
    return traits


def main():
    print("Loading AnAge lifespan traits...")
    anage = load_anage_traits()

    rows = []
    print(f"Querying NCBI Datasets v2 API for {len(SPECIES_PANEL)} mammals...\n")
    for clade, group, sci_name, common_name in SPECIES_PANEL:
        ncbi = fetch_ncbi_chromosome_refseq(sci_name)
        t = anage.get(sci_name, {})

        row = {
            "Clade": clade,
            "Group": group,
            "Species": sci_name,
            "Common_Name": common_name,
            "NCBI_Status": ncbi.get("status", ""),
            "RefSeq_Accession": ncbi.get("accession", ""),
            "Assembly_Name": ncbi.get("assembly_name", ""),
            "Assembly_Level": ncbi.get("assembly_level", ""),
            "Release_Date": ncbi.get("release_date", ""),
            "Scaffold_N50": ncbi.get("scaffold_n50", ""),
            "Contig_N50": ncbi.get("contig_n50", ""),
            "Protein_Coding_Genes": ncbi.get("protein_coding_genes", ""),
            "AnAge_Max_Longevity_Yrs": t.get("max_longevity_yrs", ""),
            "AnAge_Adult_Weight_g": t.get("adult_weight_g", ""),
            "AnAge_Longevity_Residual_Pct": t.get("longevity_residual_pct", ""),
            "AnAge_Data_Quality": t.get("data_quality", ""),
        }
        rows.append(row)
        print(f"  {sci_name:28s} | {row['NCBI_Status']:10s} | {row['RefSeq_Accession']:16s} | "
              f"Lifespan: {row['AnAge_Max_Longevity_Yrs'] or 'N/A'} yrs")
        time.sleep(0.35)  # Polite API rate limit

    out_file = "species_master_table.csv"
    with open(out_file, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    ok_count = sum(1 for r in rows if r["NCBI_Status"] == "OK")
    print(f"\nDone! Saved {out_file} ({ok_count}/{len(rows)} verified chromosome-level RefSeq genomes).")


if __name__ == "__main__":
    main()
