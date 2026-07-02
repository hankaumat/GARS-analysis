#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
gars_salinity_cyano_lysogeny_continuous.py

Salinity vs:
 A) Cyanobacteria (Kraken, % of reads)
 B) Cyanophages (IMG-VR, relative abundance; log10)
 C) Lysogeny markers (broad COG+EC set; log10)

PLUS:
 D) Lysogeny markers (log10) vs salinity
 E) Lysis    markers (log10) vs salinity
 F) Temperate index (lys / (lys + lysis)) vs salinity

Key features
------------
* Uses mega_dictionary.json + IMG-VR tables (metadata + samples_x_contigs_relative).
* Broad cyanobacteria keyword list for Kraken.
* Cyanophages defined by cyanobacterial host_taxonomy.
* Lysogeny score = sum of abundances of curated lysogeny COG/EC markers
  divided by total COG+EC abundance.
* Lysis score     = sum of abundances of curated lysis    COG/EC markers
  divided by total COG+EC abundance.
* Temperate index = lys_score / (lys_score + lyt_score).
* ZEROS ARE REMOVED for plotting and correlations (panel-specific):
  - For cyano panel:     drop cy_kraken <= 0
  - For cyanophages:     drop cy_phage <= 0
  - For lysogeny panels: drop lys_score <= 0
  - For lysis panel:     drop lyt_score <= 0
* Spearman correlations (ρ, p) shown in panel titles.
* Additional ecological analyses (printed + TSV):
  - Spearman & Kendall correlations
  - Linear regression (slope, R²)
  - Simple one-breakpoint piecewise linear regression
  - Approximate partial Spearman correlations controlling for VMR
"""

import argparse
import json
from typing import Dict, Any, List, Tuple, Set

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from scipy.stats import spearmanr, kendalltau, linregress
from statsmodels.nonparametric.smoothers_lowess import lowess

sns.set(style="whitegrid", context="talk")

# --------------------------------------------------
# Cyanobacteria keyword list for Kraken
# --------------------------------------------------

CYANO_KRAKEN_KEYWORDS = [
    # broad "cyanobacteria" terms
    "cyanobacter", "cyanobacteria", "cyanobact", "cyanophyceae",
    # common genera / groups
    "synechoc", "prochloroc", "trichodesm", "crocosphaer",
    "atelocyanobacter", "gloeobacter", "cyanothece", "oscillatoria",
    "anabaena", "nostoc", "microcystis", "planktothrix",
    "pseudoanabaena", "merismopedia", "lyngbya",
    # families / orders
    "oscillatoriales", "nostocales", "chroococcales",
]

# host_taxonomy keywords to define cyanophages
CYANO_HOST_KEYWORDS = [
    "cyanobacter", "synechoc", "prochloroc", "cyanobium",
    "atelocyanobacter", "crocosphaer", "trichodesm",
]

# --------------------------------------------------
# Functional marker sets
# --------------------------------------------------
# ⚠️ VERY IMPORTANT:
# These ID sets are *frameworks* you should expand with your own curated lists.
# The comments are indicative only; please cross-check with your annotation source.

# STRICT lysogeny markers (very confident)
STRICT_LYSOGENY_COG_IDS: Set[str] = {
    "COG0582",  # Site-specific recombinase / phage integrase
    "COG1842",  # Phage shock protein A (PspA)
    "COG3311",  # Phage transcriptional regulator AlpA
    "COG4389",  # Site-specific recombinase, phage / plasmid
    "COG4974",  # Tyrosine recombinase (integrase family)
}

# BROAD extra lysogeny / prophage COGs (more permissive)
# These are example IDs; adjust and expand from your own curation!
BROAD_EXTRA_LYSOGENY_COG_IDS: Set[str] = {
    # recombinases / resolvases / excisionases / repressors
    "COG1961",  # XerC/D-like recombinase (placeholder)
    "COG4975",  # Serine recombinase, phage/plasmid (placeholder)
    "COG2932",  # Cro/C1-type transcriptional regulator (placeholder)
    "COG4674",  # Lambda CI-like repressor (placeholder)
    # Add all prophage-maintenance / repressors you trust here
}

# Optional EC markers for lysogeny (integrases / recombinases).
# I cannot reliably give exact EC numbers offline, so this set is left SMALL
# and should be extended with your curated EC list (e.g., from KEGG/IMG).
LYSOGENY_EC_IDS: Set[str] = {
    # Example only – please extend with your own list:
    # "2.7.7.xx",  # site-specific DNA recombinase / integrase (placeholder)
}

# Lytic markers (holins, endolysins, lysozymes, spanins etc.) – exploratory.
# Again: these IDs are examples; you should replace/extend with the COGs that
# actually correspond to holins/endolysins in your annotation system.
LYSIS_COG_IDS: Set[str] = {
    "COG0367",  # Phage lysozyme / peptidoglycan hydrolase (example)
    "COG4671",  # Holin-like protein (example)
    # Add all holins, endolysins, spanins, etc. you trust.
}

LYSIS_EC_IDS: Set[str] = {
    # These EC numbers are well-established lytic enzymes:
    "3.2.1.17",   # Lysozyme (muramidase)
    "3.5.1.28",   # N-acetylmuramoyl-L-alanine amidase
    # Add transglycosylases, peptidases, etc. if you want.
}

# --------------------------------------------------
# Helper functions
# --------------------------------------------------

def load_mega(path: str) -> Dict[str, Any]:
    with open(path, "r") as f:
        return json.load(f)


def compute_vmr(env: Dict[str, Any]) -> float:
    tv = env.get("Total Virus", np.nan)
    tb = env.get("Total Bacteria", np.nan)
    try:
        tv = float(tv)
        tb = float(tb)
    except Exception:
        return np.nan
    if tb <= 0 or tv <= 0:
        return np.nan
    return tv / tb


def get_salinity(env: Dict[str, Any]) -> float:
    """
    Try a few reasonable salinity keys; adjust if your mega_dictionary
    uses different field names.
    """
    for key in ["Salinity", "salinity", "SALINITY", "Salinity_PSU"]:
        if key in env:
            try:
                return float(str(env[key]).replace(",", "."))
            except Exception:
                return np.nan
    return np.nan


def compute_cyano_from_kraken(kraken: Dict[str, float]) -> float:
    """Fraction of Kraken reads assigned to cyanobacteria (broad keywords)."""
    if not kraken:
        return np.nan
    total = float(sum(kraken.values()))
    if total <= 0:
        return np.nan
    cy = 0.0
    for tax, val in kraken.items():
        t = str(tax).lower()
        if "phage" in t:
            continue  # don't count cyanophages as cyanobacteria
        if any(kw in t for kw in CYANO_KRAKEN_KEYWORDS):
            cy += float(val)
    return cy / total if total > 0 else np.nan


def parse_cog_id(k: str) -> str:
    return str(k).split()[0]


def compute_function_scores(
    cog_l3: Dict[str, float],
    ec_l3: Dict[str, float],
) -> Tuple[float, float, float]:
    """
    Compute:
      lys_score  = (lysogeny COG+EC abundance) / (total COG+EC abundance)
      lyt_score  = (lysis    COG+EC abundance) / (total COG+EC abundance)
      total_ab   = total COG+EC abundance (for sanity checks)

    Returns (lys_score, lyt_score, total_ab)
    """
    total_cog = float(sum(cog_l3.values())) if cog_l3 else 0.0
    total_ec = float(sum(ec_l3.values())) if ec_l3 else 0.0
    total_ab = total_cog + total_ec
    if total_ab <= 0:
        return np.nan, np.nan, 0.0

    lys_sum = 0.0
    lyt_sum = 0.0

    # COG-based markers
    for k, v in (cog_l3 or {}).items():
        cid = parse_cog_id(k)
        if cid in STRICT_LYSOGENY_COG_IDS or cid in BROAD_EXTRA_LYSOGENY_COG_IDS:
            lys_sum += float(v)
        if cid in LYSIS_COG_IDS:
            lyt_sum += float(v)

    # EC-based markers
    for ec, v in (ec_l3 or {}).items():
        ec_id = str(ec).split()[0]
        if ec_id in LYSOGENY_EC_IDS:
            lys_sum += float(v)
        if ec_id in LYSIS_EC_IDS:
            lyt_sum += float(v)

    lys_score = lys_sum / total_ab if lys_sum > 0 else 0.0
    lyt_score = lyt_sum / total_ab if lyt_sum > 0 else 0.0
    return lys_score, lyt_score, total_ab


def get_cyanophage_contigs(contig_meta: pd.DataFrame) -> List[str]:
    """Contigs whose host_taxonomy looks cyanobacterial."""
    if "host_taxonomy" not in contig_meta.columns:
        raise ValueError("contig_metadata.tsv must have 'host_taxonomy' column.")
    hosts = contig_meta["host_taxonomy"].astype(str).str.lower()
    mask = pd.Series(False, index=contig_meta.index)
    for kw in CYANO_HOST_KEYWORDS:
        mask |= hosts.str.contains(kw, na=False)
    return contig_meta.loc[mask, "contig_id"].astype(str).tolist()


def compute_cyanophage_rel(sx: pd.DataFrame, cyanophage_contigs: List[str]) -> pd.Series:
    """Per-sample relative abundance of cyanophage contigs."""
    if "SampleID" not in sx.columns:
        raise ValueError("samples_x_contigs_relative.tsv must have 'SampleID' column.")
    cols = [c for c in cyanophage_contigs if c in sx.columns]
    if not cols:
        raise RuntimeError("No cyanophage contigs found in samples_x_contigs_relative.tsv")
    rel = sx[cols].astype(float).sum(axis=1)
    rel.index = sx["SampleID"].astype(str)
    return rel


def lowess_curve(x: np.ndarray, y: np.ndarray, frac: float = 0.6) -> Tuple[np.ndarray, np.ndarray]:
    """Convenience wrapper around statsmodels.lowess."""
    good = np.isfinite(x) & np.isfinite(y)
    if good.sum() < 5:
        return np.array([]), np.array([])
    sm = lowess(y[good], x[good], frac=frac, return_sorted=True)
    return sm[:, 0], sm[:, 1]


# --------------------------------------------------
# Extra ecological analyses
# --------------------------------------------------

def piecewise_linear_break(x: np.ndarray, y: np.ndarray, grid_size: int = 30) -> Tuple[float, float, float]:
    """
    Very simple one-breakpoint piecewise linear fit.
    Returns (breakpoint, SSE_before, SSE_after).
    The breakpoint is chosen to minimize sum of squared residuals of the two
    separate linear fits. Purely exploratory.
    """
    good = np.isfinite(x) & np.isfinite(y)
    x = x[good]
    y = y[good]
    if x.size < 10:
        return np.nan, np.nan, np.nan

    x_sorted_idx = np.argsort(x)
    x = x[x_sorted_idx]
    y = y[x_sorted_idx]

    # candidate breakpoints between 20th and 80th percentiles
    xs = np.linspace(np.percentile(x, 20), np.percentile(x, 80), grid_size)
    best_sse = np.inf
    best_b = np.nan

    for b in xs:
        left = x <= b
        right = x > b
        if left.sum() < 3 or right.sum() < 3:
            continue
        sl1, inter1, _, _, _ = linregress(x[left], y[left])
        sl2, inter2, _, _, _ = linregress(x[right], y[right])
        y_pred = np.empty_like(y)
        y_pred[left] = sl1 * x[left] + inter1
        y_pred[right] = sl2 * x[right] + inter2
        sse = np.sum((y - y_pred) ** 2)
        if sse < best_sse:
            best_sse = sse
            best_b = b

    return best_b, best_sse, np.nan  # last value reserved if you want extra info


def partial_spearman(x: np.ndarray, y: np.ndarray, z: np.ndarray) -> float:
    """
    Approximate partial Spearman correlation between x and y controlling for z.
    We rank-transform, regress out z from each, then compute Spearman on residuals.
    """
    mask = np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
    if mask.sum() < 10:
        return np.nan
    xr = np.argsort(np.argsort(x[mask])).astype(float)
    yr = np.argsort(np.argsort(y[mask])).astype(float)
    zr = np.argsort(np.argsort(z[mask])).astype(float)

    # regress xr ~ zr; yr ~ zr
    slx, intx, _, _, _ = linregress(zr, xr)
    sly, inty, _, _, _ = linregress(zr, yr)
    rx = xr - (slx * zr + intx)
    ry = yr - (sly * zr + inty)
    rho, _ = spearmanr(rx, ry)
    return rho


def ecological_summary(df: pd.DataFrame, xcol: str, ycol: str, label: str, vmr_col: str = "VMR") -> Dict[str, float]:
    """
    Compute a bundle of ecological statistics for y vs x:
     - Spearman rho / p
     - Kendall tau / p
     - Linear regression slope / intercept / R² / p
     - Piecewise breakpoint
     - Partial Spearman rho controlling for VMR
    Returns a dict that can be written to TSV.
    """
    sub = df.replace([np.inf, -np.inf], np.nan).dropna(subset=[xcol, ycol])
    if sub.shape[0] < 5:
        return {"label": label, "n": sub.shape[0]}

    x = sub[xcol].values
    y = sub[ycol].values

    rho_s, p_s = spearmanr(x, y)
    tau_k, p_k = kendalltau(x, y)
    sl, inter, r_lin, p_lin, stderr = linregress(x, y)
    r2 = r_lin ** 2

    brk, sse, _ = piecewise_linear_break(x, y)

    # partial Spearman controlling for VMR if available
    if vmr_col in sub.columns:
        z = sub[vmr_col].values
        rho_partial = partial_spearman(x, y, z)
    else:
        rho_partial = np.nan

    return {
        "label": label,
        "n": float(sub.shape[0]),
        "spearman_rho": float(rho_s),
        "spearman_p": float(p_s),
        "kendall_tau": float(tau_k),
        "kendall_p": float(p_k),
        "lin_slope": float(sl),
        "lin_intercept": float(inter),
        "lin_r": float(r_lin),
        "lin_r2": float(r2),
        "lin_p": float(p_lin),
        "lin_stderr": float(stderr),
        "piecewise_break_salinity": float(brk),
        "piecewise_sse": float(sse),
        "partial_spearman_rho_vmr": float(rho_partial),
    }


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Salinity vs cyanobacteria / cyanophages / lysogeny (continuous)"
    )
    parser.add_argument("--mega", required=True, help="mega_dictionary.json")
    parser.add_argument("--contig-meta", required=True,
                        help="viral_contig_explore/contig_metadata.tsv")
    parser.add_argument("--contig-table", required=True,
                        help="viral_contig_explore/samples_x_contigs_relative.tsv")
    parser.add_argument("--outfig", required=True, help="Output PNG for main panel")
    parser.add_argument("--outtable", required=True, help="Output TSV with per-sample values")
    parser.add_argument("--ecology-tsv", default="salinity_ecology_stats.tsv",
                        help="TSV summarising ecological statistics")
    args = parser.parse_args()

    print("Loading mega_dictionary...")
    mega = load_mega(args.mega)

    print("Loading contig metadata...")
    contig_meta = pd.read_csv(args.contig_meta, sep="\t")

    print("Loading samples x contigs table...")
    sx = pd.read_csv(args.contig_table, sep="\t")

    print("Identifying cyanophage contigs...")
    cyanophage_contigs = get_cyanophage_contigs(contig_meta)
    print(f"  Found {len(cyanophage_contigs)} cyanophage contigs in metadata.")

    print("Computing cyanophage relative abundance per sample...")
    cyanophage_rel = compute_cyanophage_rel(sx, cyanophage_contigs)

    # Collect records
    records = []
    for sample_id, sample_obj in mega.items():
        sid = str(sample_id)
        env = sample_obj.get("environment", {})
        kraken = sample_obj.get("kraken", {})
        cog_l3 = sample_obj.get("cog_l3", {})
        ec_l3 = sample_obj.get("ec_l3", {})  # only used if present

        sal = get_salinity(env)
        if not np.isfinite(sal):
            continue

        vmr = compute_vmr(env)
        cy_kraken = compute_cyano_from_kraken(kraken)
        lys_score, lyt_score, total_fun = compute_function_scores(cog_l3, ec_l3)

        if sid in cyanophage_rel.index:
            cy_phage = float(cyanophage_rel.loc[sid])
        else:
            cy_phage = np.nan

        records.append(dict(
            sample=sid,
            Salinity=sal,
            VMR=vmr,
            cy_kraken=cy_kraken,
            cy_phage=cy_phage,
            lys_score=lys_score,
            lyt_score=lyt_score,
            fun_total=total_fun,
        ))

    df = pd.DataFrame.from_records(records)
    print(f"Total samples with salinity & annotations: {df.shape[0]}")

    # Derived columns
    eps = 1e-10
    df["cy_kraken_pct"] = df["cy_kraken"] * 100.0
    df["cy_phage_log"] = np.log10(df["cy_phage"] + eps)
    df["lys_log"] = np.log10(df["lys_score"] + eps)
    df["lyt_log"] = np.log10(df["lyt_score"] + eps)
    df["temperate_index"] = df["lys_score"] / (df["lys_score"] + df["lyt_score"] + eps)

    # Export table BEFORE zero removal (so you keep all info)
    df.to_csv(args.outtable, sep="\t", index=False)
    print(f"Wrote per-sample table to {args.outtable}")

    # --------------------------------------------------
    # MAIN FIGURE: Salinity vs cyano / cyanophages / lysogeny
    # --------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(18, 5), dpi=300)

    # ---------- Panel A: Cyanobacteria vs Salinity (zeros removed) ----------
    dfA = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Salinity", "cy_kraken"])
    dfA = dfA.loc[dfA["cy_kraken"] > 0]  # remove zeros
    xA = dfA["Salinity"].values
    yA = dfA["cy_kraken_pct"].values
    rhoA, pA = spearmanr(xA, yA) if len(dfA) >= 5 else (np.nan, np.nan)

    ax = axes[0]
    ax.scatter(xA, yA, s=20, alpha=0.8, color="black", edgecolor="none")
    lx, ly = lowess_curve(xA, yA, frac=0.6)
    if len(lx):
        ax.plot(lx, ly, color="black", linewidth=2)

    ax.set_xlabel("Salinity")
    ax.set_ylabel("Cyanobacteria (Kraken, %)")
    titleA = f"A) Cyanobacteria (Kraken, %)\nρ = {rhoA:.2f}; p = {pA:.3g}"
    ax.set_title(titleA, fontsize=14)

    # ---------- Panel B: Cyanophages vs Salinity (zeros removed) ----------
    dfB = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Salinity", "cy_phage"])
    dfB = dfB.loc[dfB["cy_phage"] > 0]  # remove zeros
    dfB["cy_phage_log"] = np.log10(dfB["cy_phage"] + eps)
    xB = dfB["Salinity"].values
    yB = dfB["cy_phage_log"].values
    rhoB, pB = spearmanr(xB, yB) if len(dfB) >= 5 else (np.nan, np.nan)

    ax = axes[1]
    ax.scatter(xB, yB, s=20, alpha=0.8, color="black", edgecolor="none")
    lx, ly = lowess_curve(xB, yB, frac=0.6)
    if len(lx):
        ax.plot(lx, ly, color="black", linewidth=2)

    ax.set_xlabel("Salinity")
    ax.set_ylabel("Cyanophages (log10)")
    titleB = f"B) Cyanophages (log10)\nρ = {rhoB:.2f}; p = {pB:.3g}"
    ax.set_title(titleB, fontsize=14)

    # ---------- Panel C: Lysogeny markers vs Salinity (zeros removed) ----------
    dfC = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Salinity", "lys_score"])
    dfC = dfC.loc[dfC["lys_score"] > 0]  # remove zeros
    dfC["lys_log"] = np.log10(dfC["lys_score"] + eps)
    xC = dfC["Salinity"].values
    yC = dfC["lys_log"].values
    rhoC, pC = spearmanr(xC, yC) if len(dfC) >= 5 else (np.nan, np.nan)

    ax = axes[2]
    ax.scatter(xC, yC, s=20, alpha=0.8, color="black", edgecolor="none")
    lx, ly = lowess_curve(xC, yC, frac=0.6)
    if len(lx):
        ax.plot(lx, ly, color="black", linewidth=2)

    ax.set_xlabel("Salinity")
    ax.set_ylabel("Lysogeny markers (log10)")
    titleC = f"C) Lysogeny markers (log10)\nρ = {rhoC:.2f}; p = {pC:.3g}"
    ax.set_title(titleC, fontsize=14)

    plt.tight_layout()
    plt.savefig(args.outfig, dpi=600, bbox_inches="tight")
    pdf_name = args.outfig.rsplit(".", 1)[0] + ".pdf"
    plt.savefig(pdf_name, dpi=600, bbox_inches="tight")
    print(f"Saved main figure to {args.outfig} and {pdf_name}")

    # --------------------------------------------------------------
    # SECOND FIGURE: Lysogeny vs Lysis vs Temperate index (continuous)
    # --------------------------------------------------------------
    fig2, axes2 = plt.subplots(1, 3, figsize=(18, 5), dpi=300)

    # ---------- Panel D: Lysogeny markers ----------
    dfD = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Salinity", "lys_score"])
    dfD = dfD.loc[dfD["lys_score"] > 0]
    dfD["lys_log"] = np.log10(dfD["lys_score"] + eps)

    xD = dfD["Salinity"].values
    yD = dfD["lys_log"].values
    rhoD, pD = spearmanr(xD, yD) if len(dfD) >= 5 else (np.nan, np.nan)

    ax = axes2[0]
    ax.scatter(xD, yD, s=20, alpha=0.8, color="black", edgecolor="none")
    lx, ly = lowess_curve(xD, yD, frac=0.6)
    if len(lx):
        ax.plot(lx, ly, color="black", linewidth=2)

    ax.set_xlabel("Salinity")
    ax.set_ylabel("Lysogeny markers (log10)")
    ax.set_title(f"D) Lysogeny markers (log10)\nρ = {rhoD:.2f}; p = {pD:.3g}", fontsize=14)

    # ---------- Panel E: Lysis markers ----------
    dfE = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Salinity", "lyt_score"])
    dfE = dfE.loc[dfE["lyt_score"] > 0]
    dfE["lyt_log"] = np.log10(dfE["lyt_score"] + eps)

    xE = dfE["Salinity"].values
    yE = dfE["lyt_log"].values
    rhoE, pE = spearmanr(xE, yE) if len(dfE) >= 5 else (np.nan, np.nan)

    ax = axes2[1]
    ax.scatter(xE, yE, s=20, alpha=0.8, color="black", edgecolor="none")
    lx, ly = lowess_curve(xE, yE, frac=0.6)
    if len(lx):
        ax.plot(lx, ly, color="black", linewidth=2)

    ax.set_xlabel("Salinity")
    ax.set_ylabel("Lysis markers (log10)")
    ax.set_title(f"E) Lysis markers (log10)\nρ = {rhoE:.2f}; p = {pE:.3g}", fontsize=14)

    # ---------- Panel F: Temperate Index ----------
    dfF = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Salinity", "temperate_index"])
    dfF = dfF.loc[dfF["temperate_index"] > 0]

    xF = dfF["Salinity"].values
    yF = dfF["temperate_index"].values
    rhoF, pF = spearmanr(xF, yF) if len(dfF) >= 5 else (np.nan, np.nan)

    ax = axes2[2]
    ax.scatter(xF, yF, s=25, alpha=0.8, color="black", edgecolor="none")
    lx, ly = lowess_curve(xF, yF, frac=0.6)
    if len(lx):
        ax.plot(lx, ly, color="black", linewidth=2)

    ax.set_xlabel("Salinity")
    ax.set_ylabel("Temperate index\n(lys / (lys + lysis))")
    ax.set_title(f"F) Temperate index\nρ = {rhoF:.2f}; p = {pF:.3g}", fontsize=14)

    fig2.tight_layout()
    fig2.savefig("salinity_lysogeny_lysis.png", dpi=600, bbox_inches="tight")
    fig2.savefig("salinity_lysogeny_lysis.pdf", dpi=600, bbox_inches="tight")
    print("Saved mechanisms figure: salinity_lysogeny_lysis.(png/pdf)")

    # --------------------------------------------------------------
    # ECOLOGICAL SUMMARY TABLE (for choosing best approach)
    # --------------------------------------------------------------
    print("Computing ecological summary statistics...")
    stats_rows: List[Dict[str, float]] = []

    stats_rows.append(ecological_summary(dfA, "Salinity", "cy_kraken_pct",
                                         "Cyanobacteria (Kraken, %)", vmr_col="VMR"))
    stats_rows.append(ecological_summary(dfB, "Salinity", "cy_phage_log",
                                         "Cyanophages (log10)", vmr_col="VMR"))
    stats_rows.append(ecological_summary(dfC, "Salinity", "lys_log",
                                         "Lysogeny markers (log10)", vmr_col="VMR"))
    stats_rows.append(ecological_summary(dfD, "Salinity", "lys_log",
                                         "Lysogeny markers (log10) [panel D]", vmr_col="VMR"))
    stats_rows.append(ecological_summary(dfE, "Salinity", "lyt_log",
                                         "Lysis markers (log10)", vmr_col="VMR"))
    stats_rows.append(ecological_summary(dfF, "Salinity", "temperate_index",
                                         "Temperate index", vmr_col="VMR"))

    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(args.ecology_tsv, sep="\t", index=False)
    print(f"Wrote ecological stats summary to {args.ecology_tsv}")


if __name__ == "__main__":
    main()
