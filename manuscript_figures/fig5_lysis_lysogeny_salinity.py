#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

import os
import re
import argparse
import warnings
from typing import Dict, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib as mpl
import seaborn as sns
import statsmodels.api as sm

from scipy.stats import spearmanr
from statsmodels.stats.multitest import multipletests


DEFAULT_MULTI_PROXY = "master_multi_proxy_table.tsv"
DEFAULT_OUTDIR = "pubfigs_final"

PLUME_MAX = 30.0
MIXING_MAX = 34.0
PNG_DPI = 600

FS_TITLE = 9
FS_LABEL = 8
FS_TICK = 7
FS_ANNOT = 6.5
FS_LEGEND = 7

LW_AX = 0.8
LW_LINE = 1.1


# -----------------------------
# Style
# -----------------------------
def set_pub_style():
    sns.set_theme(style="ticks")
    mpl.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
        "axes.edgecolor": "black",
        "axes.linewidth": LW_AX,
        "axes.labelsize": FS_LABEL,
        "axes.titlesize": FS_TITLE,
        "xtick.labelsize": FS_TICK,
        "ytick.labelsize": FS_TICK,
        "legend.fontsize": FS_LEGEND,
        "font.size": FS_LABEL,
        "font.family": "DejaVu Sans",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "lines.linewidth": LW_LINE,
        "xtick.major.width": LW_AX,
        "ytick.major.width": LW_AX,
        "xtick.major.size": 3,
        "ytick.major.size": 3,
    })


# -----------------------------
# Utilities
# -----------------------------
def ensure_outdir(path: str):
    os.makedirs(path, exist_ok=True)


def find_col(df: pd.DataFrame, candidates: List[str]) -> str | None:
    normalized = {re.sub(r"\s+", "", str(c)).lower(): c for c in df.columns}
    for cand in candidates:
        key = re.sub(r"\s+", "", cand).lower()
        if key in normalized:
            return normalized[key]
    return None


def to_numeric(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out


def zscore_df(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for c in out.columns:
        mu = out[c].mean(skipna=True)
        sd = out[c].std(skipna=True, ddof=0)
        if pd.isna(sd) or sd == 0:
            out[c] = np.nan
        else:
            out[c] = (out[c] - mu) / sd
    return out


def salinity_bin(s: float) -> str | None:
    if pd.isna(s):
        return None
    if s < PLUME_MAX:
        return "Plume"
    if s < MIXING_MAX:
        return "Mixing"
    return "Ocean"


def robust_ylim(y: pd.Series, p_low=2, p_high=98, pad=0.08):
    y = pd.to_numeric(y, errors="coerce").dropna()
    if y.empty:
        return (-1, 1)
    lo = np.nanpercentile(y, p_low)
    hi = np.nanpercentile(y, p_high)
    if np.isclose(lo, hi):
        lo -= 1
        hi += 1
    span = hi - lo
    return (lo - pad * span, hi + pad * span)


def spearman_table(df: pd.DataFrame, cols: List[str]) -> pd.DataFrame:
    rows = []
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            a, b = cols[i], cols[j]
            sub = df[[a, b]].dropna()
            n = sub.shape[0]
            if n < 5:
                rho, p = np.nan, np.nan
            else:
                rho, p = spearmanr(sub[a], sub[b])
            rows.append({"var1": a, "var2": b, "n": n, "rho": rho, "p": p})

    out = pd.DataFrame(rows)
    q = np.full(out.shape[0], np.nan, dtype=float)
    ok = np.isfinite(out["p"].values.astype(float))
    if ok.sum() > 0:
        q[ok] = multipletests(out.loc[ok, "p"].values.astype(float), method="fdr_bh")[1]
    out["q_fdr"] = q
    return out.sort_values(["q_fdr", "p"], na_position="last")


def standardized_betas(df: pd.DataFrame, y: str, X: List[str]) -> pd.DataFrame:
    sub = df[[y] + X].dropna().copy()
    if sub.shape[0] < 10:
        raise ValueError(f"Too few rows for {y}")

    for c in [y] + X:
        mu = sub[c].mean()
        sd = sub[c].std(ddof=0)
        if pd.isna(sd) or sd == 0:
            sub[c] = np.nan
        else:
            sub[c] = (sub[c] - mu) / sd

    sub = sub.dropna()
    if sub.shape[0] < 10:
        raise ValueError(f"Too few usable rows for {y}")

    Y = sub[y].values
    Xmat = sm.add_constant(sub[X].values)
    model = sm.OLS(Y, Xmat).fit()

    params = model.params[1:]
    conf = model.conf_int(alpha=0.05)[1:]
    pvals = model.pvalues[1:]

    return pd.DataFrame({
        "response": y,
        "predictor": X,
        "beta_std": params,
        "ci95_low": conf[:, 0],
        "ci95_high": conf[:, 1],
        "p": pvals,
        "n": sub.shape[0],
        "adj_r2": model.rsquared_adj,
    })


def save_png_pdf(fig, outbase: str):
    png = f"{outbase}.png"
    pdf = f"{outbase}.pdf"
    fig.savefig(png, dpi=PNG_DPI, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf


# -----------------------------
# Column detection
# -----------------------------
def detect_columns(df: pd.DataFrame) -> Dict[str, str]:
    mapping = {
        "sample": find_col(df, ["sample", "Sample", "sample_id", "Station"]),
        "Salinity_val": find_col(df, ["Salinity_val", "Salinity", "salinity"]),
        "Bacteria_cyt": find_col(df, ["Bacteria_cyt", "bacteria_cyt", "Total Bacteria"]),
        "Virus_cyt": find_col(df, ["Virus_cyt", "virus_cyt", "Total Virus"]),
        "lys_sum": find_col(df, ["lys_sum", "Lys_sum", "lys_score", "Lys_score"]),
        "lyt_sum": find_col(df, ["lyt_sum", "Lyt_sum", "lyt_score", "Lyt_score"]),
        "temperate_index": find_col(df, ["temperate_index", "Temperate_index"]),
        "VMR": find_col(df, ["VMR", "vmr"]),
        "virus_imgvr_total_hpm": find_col(df, ["virus_imgvr_total_hpm", "Virus_imgvr_total_hpm"]),
    }

    required = ["Salinity_val", "Bacteria_cyt", "Virus_cyt", "lys_sum", "lyt_sum", "temperate_index"]
    missing = [k for k in required if mapping.get(k) is None]
    if missing:
        raise ValueError(
            "Missing required columns: "
            + ", ".join(missing)
            + "\nDetected columns:\n- "
            + "\n- ".join(df.columns.astype(str))
        )

    return {k: v for k, v in mapping.items() if v is not None}


# -----------------------------
# Figure 1: coupling
# -----------------------------
def fig_coupling(df: pd.DataFrame, outdir: str):
    sub = df[["Bacteria_cyt", "Virus_cyt", "Salinity_val"]].dropna().copy()
    rho, p = spearmanr(sub["Bacteria_cyt"], sub["Virus_cyt"])

    sub["Bacteria_M"] = sub["Bacteria_cyt"] / 1e6
    sub["Virus_10M"] = sub["Virus_cyt"] / 1e7

    fig, ax = plt.subplots(figsize=(3.5, 3.1), constrained_layout=True)

    sc = ax.scatter(
        sub["Bacteria_M"], sub["Virus_10M"],
        c=sub["Salinity_val"],
        cmap="viridis",
        s=14,
        alpha=0.85,
        edgecolors="none",
        rasterized=True,
    )

    sns.regplot(
        data=sub,
        x="Bacteria_M",
        y="Virus_10M",
        scatter=False,
        ci=95,
        line_kws={"lw": 1.1},
        ax=ax,
    )

    ax.set_title(f"Virus–Bacteria coupling\nρ={rho:.2f}, p={p:.2e}", pad=4, fontsize=9)
    ax.set_xlabel("Bacteria (×10⁶ cells mL⁻¹)")
    ax.set_ylabel("Viruses (×10⁷ particles mL⁻¹)")

    cbar = fig.colorbar(sc, ax=ax, fraction=0.05, pad=0.03)
    cbar.set_label("Salinity (PSU)", fontsize=8)
    cbar.ax.tick_params(labelsize=7)

    sns.despine(fig=fig)
    return save_png_pdf(fig, os.path.join(outdir, "Fig_1_coupling_raw"))


# -----------------------------
# Figure 2: salinity scatter
# -----------------------------
def fig_salinity_scatter(df: pd.DataFrame, outdir: str):
    vars_ = ["lys_sum", "lyt_sum", "temperate_index", "VMR"]
    labels = {
        "lys_sum": "Lysogeny score",
        "lyt_sum": "Lysis score",
        "temperate_index": "Temperate index",
        "VMR": "VMR",
    }

    fig, axes = plt.subplots(2, 2, figsize=(5.2, 4.2), constrained_layout=True)
    axes = axes.ravel()

    for ax, v in zip(axes, vars_):
        sub = df[["Salinity_val", v]].dropna()

        if sub.shape[0] >= 5:
            rho, p = spearmanr(sub["Salinity_val"], sub[v])
            title = f"{labels[v]}\nρ={rho:.2f}, p={p:.2g}"
        else:
            title = f"{labels[v]}\nn<5"

        ax.scatter(
            sub["Salinity_val"], sub[v],
            s=10,
            color="black",      # dots are now black
            alpha=0.75,
            edgecolors="none",
            rasterized=True,
        )

        ax.set_title(title, pad=4, fontsize=9)
        ax.set_xlabel("Salinity (PSU)")
        ax.set_ylabel(labels[v])

        if v == "temperate_index":
            ax.set_ylim(-0.02, 1.02)
        else:
            ymin, ymax = robust_ylim(sub[v])
            ax.set_ylim(ymin, ymax)

    sns.despine(fig=fig)
    return save_png_pdf(fig, os.path.join(outdir, "Fig_2_scatter_salinity_raw"))

# -----------------------------
# Figure 3: boxplots
# -----------------------------
def fig_boxplots(df: pd.DataFrame, outdir: str):
    d = df.copy()
    d["sal_bin"] = d["Salinity_val"].apply(salinity_bin)

    order = ["Plume", "Mixing", "Ocean"]
    vars_ = ["lys_sum", "lyt_sum", "temperate_index", "VMR"]
    labels = {
        "lys_sum": "Lysogeny score",
        "lyt_sum": "Lysis score",
        "temperate_index": "Temperate index",
        "VMR": "VMR",
    }

    fig, axes = plt.subplots(2, 2, figsize=(5.4, 4.6), constrained_layout=True)
    axes = axes.ravel()

    for ax, v in zip(axes, vars_):
        groups = []
        ns = []
        for cat in order:
            y = d.loc[d["sal_bin"] == cat, v].dropna().astype(float)
            groups.append(y.values)
            ns.append(len(y))

        ax.boxplot(
            groups,
            tick_labels=order,
            showfliers=False,
            widths=0.5,
        )

        all_y = pd.concat([pd.Series(g) for g in groups], ignore_index=True)
        ymin, ymax = robust_ylim(all_y)

        for i, y in enumerate(groups, start=1):
            if len(y) == 0:
                continue
            x = np.random.normal(i, 0.04, size=len(y))
            ax.scatter(
                x, np.clip(y, ymin, ymax),
                s=6,
                alpha=0.5,
                edgecolors="none",
                rasterized=True,
            )

        sub = d[["Salinity_val", v]].dropna()
        if sub.shape[0] >= 5:
            rho, p = spearmanr(sub["Salinity_val"], sub[v])
            title = f"{labels[v]}\nρ={rho:.2f}, p={p:.2g}"
        else:
            title = f"{labels[v]}\nn<5"

        ax.set_title(title, pad=4, fontsize=9)
        ax.set_ylabel(labels[v])
        ax.set_ylim(ymin, ymax)
        ax.tick_params(axis="x", labelsize=7)
        ax.set_xlabel(f"n={ns[0]}/{ns[1]}/{ns[2]}", fontsize=7, labelpad=2)

    sns.despine(fig=fig)
    return save_png_pdf(fig, os.path.join(outdir, "Fig_3_boxplots_bins_raw"))


# -----------------------------
# Figure 4: models
# -----------------------------
def fig_models(models_df: pd.DataFrame, outdir: str):
    response_order = [r for r in ["temperate_index", "lyt_sum", "lys_sum"] if r in set(models_df["response"])]
    predictor_order = ["Salinity_val", "Bacteria_cyt", "Virus_cyt"]

    predictor_labels = {
        "Salinity_val": "Salinity",
        "Bacteria_cyt": "Bacteria",
        "Virus_cyt": "Virus",
    }
    response_labels = {
        "temperate_index": "Temperate index",
        "lyt_sum": "Lysis score",
        "lys_sum": "Lysogeny score",
    }

    fig, axes = plt.subplots(len(response_order), 1, figsize=(3.7, 4.5), sharex=True, constrained_layout=True)
    if len(response_order) == 1:
        axes = [axes]

    xmins, xmaxs = [], []
    for resp in response_order:
        sub = models_df[models_df["response"] == resp]
        xmins.append(sub["ci95_low"].min())
        xmaxs.append(sub["ci95_high"].max())
    xmin = min(xmins) - 0.04
    xmax = max(xmaxs) + 0.04

    for i, (ax, resp) in enumerate(zip(axes, response_order)):
        sub = models_df[models_df["response"] == resp].copy()
        sub = sub.set_index("predictor").reindex(predictor_order).reset_index()

        ypos = np.arange(len(sub))[::-1]
        x = sub["beta_std"].values
        xerr = np.vstack([x - sub["ci95_low"].values, sub["ci95_high"].values - x])

        ax.errorbar(
            x,
            ypos,
            xerr=xerr,
            fmt="o",
            markersize=4.2,
            capsize=2,
            lw=1.0,
        )
        ax.axvline(0, lw=0.8, color="black")
        ax.set_xlim(xmin, xmax)
        ax.set_yticks(ypos)
        ax.set_yticklabels([predictor_labels[p] for p in sub["predictor"]])

        n = int(sub["n"].iloc[0])
        r2 = sub["adj_r2"].iloc[0]
        ax.set_title(f"{response_labels.get(resp, resp)} (n={n}, adj.R²={r2:.2f})", pad=3, fontsize=9)

        if i == len(axes) - 1:
            ax.set_xlabel("Standardized effect (β) ± 95% CI")
        else:
            ax.set_xlabel("")

    sns.despine(fig=fig)
    return save_png_pdf(fig, os.path.join(outdir, "Fig_4_models_raw"))


# -----------------------------
# Supplement: correlation matrix
# -----------------------------
def fig_corr_heatmap(df: pd.DataFrame, outdir: str):
    cols = [
        "Salinity_val",
        "Bacteria_cyt",
        "Virus_cyt",
        "virus_imgvr_total_hpm",
        "lys_sum",
        "lyt_sum",
        "temperate_index",
        "VMR",
    ]
    cols = [c for c in cols if c in df.columns]

    label_map = {
        "Salinity_val": "Salinity",
        "Bacteria_cyt": "Bacteria",
        "Virus_cyt": "Viruses",
        "virus_imgvr_total_hpm": "IMGVR",
        "lys_sum": "Lysogeny",
        "lyt_sum": "Lysis",
        "temperate_index": "Temp. index",
        "VMR": "VMR",
    }

    sub = df[cols].dropna().copy()
    corr = sub.corr(method="spearman")
    corr.index = [label_map[c] for c in corr.index]
    corr.columns = [label_map[c] for c in corr.columns]

    mask = np.triu(np.ones_like(corr, dtype=bool), k=1)

    fig, ax = plt.subplots(figsize=(5.0, 4.2), constrained_layout=True)
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="coolwarm",
        center=0,
        square=True,
        linewidths=0.4,
        cbar_kws={"shrink": 0.82, "label": "Spearman ρ"},
        annot_kws={"size": 6.5},
        ax=ax,
    )

    ax.set_title("Correlation matrix", pad=4, fontsize=9)
    ax.tick_params(axis="x", labelrotation=35, labelsize=7)
    ax.tick_params(axis="y", rotation=0, labelsize=7)

    return save_png_pdf(fig, os.path.join(outdir, "Fig_S1_corr_heatmap_raw"))


# -----------------------------
# Supplement: clustermap
# -----------------------------
def fig_clustermap(df: pd.DataFrame, outdir: str):

    # variables that belong in the heatmap
    heatmap_cols = [
        "Virus_cyt",
        "Bacteria_cyt",
        "lyt_sum",
        "lys_sum",
        "temperate_index",
        "virus_imgvr_total_hpm",
        "VMR",
    ]

    heatmap_cols = [c for c in heatmap_cols if c in df.columns]

    # keep salinity separately ONLY for row annotation
    data = df[["Salinity_val"] + heatmap_cols].dropna().copy()

    # limit rows so figure is readable
    if len(data) > 50:
        data = data.sample(50, random_state=42)

    # build heatmap matrix WITHOUT salinity
    heat = data[heatmap_cols].copy()

    # z-score scaling
    heat = (heat - heat.mean()) / heat.std(ddof=0)

    # row annotation color from salinity
    sal = data.loc[heat.index, "Salinity_val"]
    sal_norm = (sal - sal.min()) / (sal.max() - sal.min() + 1e-12)
    row_colors = sal_norm.map(lambda v: plt.cm.viridis(v))

    # prettier column labels
    rename = {
        "Virus_cyt": "Viruses",
        "Bacteria_cyt": "Bacteria",
        "lyt_sum": "Lysis",
        "lys_sum": "Lysogeny",
        "temperate_index": "Temp. index",
        "virus_imgvr_total_hpm": "IMGVR proxy",
        "VMR": "VMR",
    }

    heat = heat.rename(columns=rename)

    g = sns.clustermap(
        heat,
        row_cluster=True,
        col_cluster=False,
        cmap="coolwarm",
        center=0,
        row_colors=row_colors,
        linewidths=0,
        figsize=(5.2,5.0),
        yticklabels=False,
        xticklabels=True,
        cbar_kws={"label": "z-score"},
        dendrogram_ratio=(0.15,0.08),
        colors_ratio=0.03
    )

    g.ax_heatmap.tick_params(axis="x", rotation=90, labelsize=7)
    g.ax_heatmap.set_xlabel("")
    g.ax_heatmap.set_ylabel("")
    g.ax_row_colors.set_title("Salinity", fontsize=8, pad=4)

    g.fig.suptitle("Clustered sample profiles", fontsize=9, y=1.02)

    png = os.path.join(outdir, "Fig_S2_clustermap_raw.png")
    pdf = os.path.join(outdir, "Fig_S2_clustermap_raw.pdf")

    g.savefig(png, dpi=600, bbox_inches="tight")
    g.savefig(pdf, bbox_inches="tight")

    plt.close(g.fig)

    return png, pdf

# -----------------------------
# Main
# -----------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--multi_proxy", default=DEFAULT_MULTI_PROXY)
    ap.add_argument("--outdir", default=DEFAULT_OUTDIR)
    args = ap.parse_args()

    set_pub_style()
    ensure_outdir(args.outdir)
    warnings.filterwarnings("ignore", category=UserWarning)

    df_raw = pd.read_csv(args.multi_proxy, sep="\t")
    colmap = detect_columns(df_raw)

    work = pd.DataFrame()
    for canon, actual in colmap.items():
        work[canon] = df_raw[actual]

    numeric_cols = [
        c for c in [
            "Salinity_val",
            "Bacteria_cyt",
            "Virus_cyt",
            "lys_sum",
            "lyt_sum",
            "temperate_index",
            "VMR",
            "virus_imgvr_total_hpm",
        ] if c in work.columns
    ]
    work = to_numeric(work, numeric_cols)

    if "VMR" not in work.columns:
        work["VMR"] = work["Virus_cyt"] / work["Bacteria_cyt"]

    corr_cols = [
        c for c in [
            "Salinity_val",
            "Bacteria_cyt",
            "Virus_cyt",
            "virus_imgvr_total_hpm",
            "lys_sum",
            "lyt_sum",
            "temperate_index",
            "VMR",
        ] if c in work.columns
    ]
    corr_raw = spearman_table(work, corr_cols)
    corr_raw.to_csv(
        os.path.join(args.outdir, "Table_M2_env_spearman_correlations_raw.tsv"),
        sep="\t",
        index=False,
    )

    predictors = ["Salinity_val", "Bacteria_cyt", "Virus_cyt"]
    responses = [c for c in ["temperate_index", "lyt_sum", "lys_sum"] if c in work.columns]

    model_rows = []
    for y in responses:
        try:
            model_rows.append(standardized_betas(work, y=y, X=predictors))
        except Exception as e:
            print(f"[WARN] Skipping model for {y}: {e}")

    if model_rows:
        models = pd.concat(model_rows, ignore_index=True)
        ok = np.isfinite(models["p"].values.astype(float))
        q = np.full(models.shape[0], np.nan, dtype=float)
        if ok.sum() > 0:
            q[ok] = multipletests(models.loc[ok, "p"].values.astype(float), method="fdr_bh")[1]
        models["q_fdr"] = q
        models.to_csv(
            os.path.join(args.outdir, "Table_M1_mechanistic_models_raw.tsv"),
            sep="\t",
            index=False,
        )
        fig_models(models, args.outdir)

    fig_coupling(work, args.outdir)
    fig_salinity_scatter(work, args.outdir)
    fig_boxplots(work, args.outdir)
    fig_corr_heatmap(work, args.outdir)
    fig_clustermap(work, args.outdir)

    print(f"[OK] Wrote publication-style figures to: {args.outdir}")


if __name__ == "__main__":
    main()