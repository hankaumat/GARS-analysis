#!/usr/bin/env python3

import pandas as pd
import numpy as np

OUT = "GARS_unified_master_table.tsv"

# -----------------------
# LOAD CORE METADATA
# -----------------------
meta = pd.read_excel("GARS_master_with_viral_TOP100_withGC.xlsx")

meta = meta.rename(columns={
    "Metagenome id": "metagenome_id",
    "Sample": "sample_name",
    "Depth": "depth_m",
    "Salinity": "salinity"
})

meta["metagenome_id"] = meta["metagenome_id"].astype(str)

# -----------------------
# LOAD KRAKEN STATS (WIDE TAXON TABLE)
# -----------------------
kr = pd.read_excel("GARS_kraken2_Hannah.xlsx")

# First column contains taxonomy labels
tax_col = kr.columns[0]
kr = kr.rename(columns={tax_col: "taxon"})

# Identify unclassified row
if "unclassified" not in kr["taxon"].values:
    raise ValueError("Could not find 'unclassified' row in Kraken table")

unclassified = (
    kr[kr["taxon"] == "unclassified"]
    .drop(columns="taxon")
    .iloc[0]
)

# Compute totals and percent classified per sample
total_reads = kr.drop(columns="taxon").sum()
percent_classified = 1 - (unclassified / total_reads)

kraken_summary = pd.DataFrame({
    "metagenome_id": percent_classified.index.astype(str),
    "percent_classified_kraken": percent_classified.values,
    "total_reads": total_reads.values
})

# Normalize Kraken IDs to match metadata (take prefix before dash)
kraken_summary["metagenome_id"] = (
    kraken_summary["metagenome_id"]
    .str.replace("_", "-", regex=False)
    .str.split("-")
    .str[0]
)

# -----------------------
# LOAD IMG/VR SIGNAL
# -----------------------
imgvr = pd.read_csv("merged_IMG_VR_abundance.tsv", sep="\t")
imgvr["metagenome_id"] = imgvr["sample"].str.split("_").str[0]

imgvr_sum = (
    imgvr.groupby("metagenome_id")
    .agg(
        imgvr_norm_total=("norm", "sum"),
        imgvr_raw_total=("raw_count", "sum")
    )
    .reset_index()
)

# -----------------------
# LOAD MARKER-BASED INDICES
# -----------------------
markers = pd.read_csv("sample_level_MAG_lysogeny.tsv", sep="\t")
markers["metagenome_id"] = markers["sample"].str.split("_").str[0]

markers = markers.rename(columns={
    "lysogeny_score": "lysogeny_marker_score",
    "lysis_score": "lysis_marker_score",
    "temperate_index": "temperate_index"
})

for c in ["lysogeny_marker_score", "lysis_marker_score"]:
    markers[f"{c}_present"] = (markers[c] > 0).astype(int)

markers = markers.groupby("metagenome_id").mean().reset_index()

# -----------------------
# LOAD MAG-LEVEL SUMMARY AND COLLAPSE TO SAMPLE
# -----------------------
mag_sample = pd.read_csv("sample_level_MAG_lysogeny.tsv", sep="\t")
mag_sample["metagenome_id"] = mag_sample["sample"].str.split("_").str[0]

mag_summary = (
    mag_sample.groupby("metagenome_id")
    .agg(
        n_MAGs_detected=("bin", "nunique"),
        n_MAGs_lysogenic=("lysogenic", "sum"),
        n_MAGs_TA=("TA", "sum"),
        n_MAGs_AMG=("AMG", "sum")
    )
    .reset_index()
)

for c in ["lysogenic", "TA", "AMG"]:
    if f"n_MAGs_{c}" in mag_summary.columns:
        mag_summary[f"fraction_MAGs_{c}"] = (
            mag_summary[f"n_MAGs_{c}"] / mag_summary["n_MAGs_detected"]
        )

# -----------------------
# MERGE EVERYTHING
# -----------------------
df = meta.copy()

for t in [kraken, imgvr_sum, markers, mag_summary]:
    df = df.merge(t, on="metagenome_id", how="left")

# -----------------------
# WRITE OUTPUT
# -----------------------
df.to_csv(OUT, sep="\t", index=False)

print("Unified master table written to:")
print(OUT)
print(f"Rows: {df.shape[0]}, Columns: {df.shape[1]}")
