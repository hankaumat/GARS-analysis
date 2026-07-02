#!/usr/bin/env python
# -*- coding: utf-8 -*-

"""
Publication-ready gradient summary figures + per-block FULL+ZOOM panels.

Best-practice logic:
- KRAKEN, EC_L3: Bray–Curtis distances on relative abundance tables -> PCoA.
- IMGVR: scores-only mode unless feature matrix exists.
- Envfit-style vectors: Spearman correlations with permutation p-values + BH FDR.
- Composite Figure D: 3 ordinations + heatmap, with panel-specific display limits.
- FULL+ZOOM per block: zoomed axes are computed from central quantiles; colorbar is drawn
  in a dedicated axes so it doesn't resize/warp the zoom panel.

Run from inside gradient_outputs:
    python make_summary_figures_final_panel_limits.py
"""

import math
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.spatial.distance import pdist, squareform
from scipy.stats import spearmanr


# ----------------------------
# SETTINGS
# ----------------------------
BASE_DIR = Path(".")  # run from inside gradient_outputs
OUTDIR = BASE_DIR / "paper_figures_zoom"
FIG_DPI = 600
FIG_FORMATS = ["png"]  # add "pdf" if desired

ENV_FILE = BASE_DIR / "environment_numeric_all_samples.csv"  # must be the sample metadata table, NOT envfit_results.csv

FEATURE_FILES = {
    "KRAKEN": BASE_DIR / "kraken" / "KRAKEN_features.csv",
    "EC_L3":  BASE_DIR / "ec_level3" / "EC_L3_features.csv",
    # IMGVR features not available in your current pipeline output
}

SCORES_FILES = {
    "KRAKEN": BASE_DIR / "kraken" / "KRAKEN_PCA_scores.csv",     # used only if features missing
    "EC_L3":  BASE_DIR / "ec_level3" / "EC_L3_PCA_scores.csv",   # used only if features missing
    "IMGVR":  BASE_DIR / "imgvr" / "IMGVR_PCA_scores.csv",       # scores-only expected
}

BLOCKS = ["KRAKEN", "EC_L3", "IMGVR"]

ENV_VARS = [
    "Salinity", "DOC_uM_unified", "Water temperature", "Depth",
    "Total Virus", "Total Bacteria", "VMR", "Year"
]

COLOR_VAR = {
    "KRAKEN": "Salinity",
    "EC_L3":  "Salinity",
    "IMGVR":  "Salinity",
}

BEST_AXIS_PER_BLOCK = {"KRAKEN": "Axis1", "EC_L3": "Axis1", "IMGVR": "Axis1"}

ENVFIT_MIN_N = 30
ENVFIT_N_PERM = 999
ENVFIT_FDR_ALPHA = 0.05
ENVFIT_TOP_K = 4

# ZOOM SETTINGS
ZOOM_Q = 0.90         # central 90% of points; lower = stronger zoom
ZOOM_PAD = 0.05       # extra padding around quantile box
ZOOM_ADD_ORIGIN = True  # include (0,0) in zoom limits so axes cross is visible

# ----------------------------
# FINAL 4-PANEL DISPLAY CONTROL
# ----------------------------
# These settings affect only the displayed axis limits in FigureD_publication.
# They do NOT remove samples from:
# - ordination calculation
# - envfit calculation
# - Spearman correlations
# - heatmap calculations
#
# Reasoning for the current choices:
# - KRAKEN is already visually interpretable at full scale, so it is not zoomed.
# - EC_L3 has a few distant samples that create excess empty space, so the main panel
#   uses a restricted central window.
# - IMGVR has a strong positive-PC1 outlier, so the main panel uses a stronger
#   restricted central window to show the main sample cloud.
PANEL_VIEW_MODE = {
    "KRAKEN": "full",
    "EC_L3":  "manual",
    "IMGVR":  "manual",
}

# Manual axis limits for the final 4-panel figure only.
# Tweak these values if you want slightly more/less of each ordination space.
PANEL_AXIS_LIMITS = {
    "EC_L3": {
        "xlim": (-0.035, 0.040),
        "ylim": (-0.012, 0.022),
    },
    "IMGVR": {
        "xlim": (-0.75, 0.75),
        "ylim": (-0.55, 0.45),
    },
}

# Optional fallback if you set PANEL_VIEW_MODE[block] = "quantile".
PANEL_ZOOM_Q_BY_BLOCK = {
    "EC_L3": 0.90,
    "IMGVR": 0.80,
}

TITLE_MAP = {
    "KRAKEN": "KRAKEN ordination",
    "EC_L3":  "EC level 3 ordination",
    "IMGVR":  "IMGVR ordination",
}

ENV_LABEL_MAP = {
    "DOC_uM_unified": "DOC",
    "Water temperature": "Temp",
    "Salinity": "Salinity",
    "Depth": "Depth",
    "Total Virus": "Total virus",
    "Total Bacteria": "Total bacteria",
    "VMR": "VMR",
    "Year": "Year",
}

CONTINUOUS_CMAP = "cividis"

plt.rcParams.update({
    "font.family": "Arial",
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 11,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "axes.linewidth": 1.0,
    "figure.dpi": FIG_DPI,
    "savefig.dpi": FIG_DPI,
})


# ----------------------------
# Utilities
# ----------------------------
def safe_mkdir(path: Path):
    path.mkdir(parents=True, exist_ok=True)

def ensure_numeric(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce")

def normalize_sample_index(df: pd.DataFrame) -> pd.DataFrame:
    """Make sample IDs comparable across files.

    This avoids empty intersections caused by Windows/Excel/Pandas reading one
    index as numbers and another as strings, or by accidental leading/trailing
    spaces in sample IDs.
    """
    df = df.copy()
    df.index = df.index.astype(str).str.strip()
    df = df.loc[~df.index.duplicated(keep="first")]
    return df

def bray_curtis_distance(X: np.ndarray) -> np.ndarray:
    X = np.asarray(X, dtype=float)
    if X.ndim != 2 or X.shape[0] < 3:
        raise ValueError(f"Need at least 3 samples for Bray-Curtis PCoA; got shape {X.shape}.")
    if not np.isfinite(X).all():
        raise ValueError("Feature matrix contains non-finite values after numeric conversion.")
    if np.allclose(X, X[0, :]):
        raise ValueError("Feature matrix has no between-sample variation after normalization.")
    D = squareform(pdist(X, metric="braycurtis"))
    if not np.isfinite(D).all():
        raise ValueError("Bray-Curtis distance matrix contains non-finite values.")
    if np.nanmax(D) <= 0:
        raise ValueError("Bray-Curtis distance matrix is all zero; samples are identical after normalization.")
    return D

def pcoa_from_distance(D: np.ndarray, n_axes: int = 2):
    n = D.shape[0]
    D2 = D ** 2
    J = np.eye(n) - np.ones((n, n)) / n
    B = -0.5 * J @ D2 @ J

    vals, vecs = np.linalg.eigh(B)
    idx = np.argsort(vals)[::-1]
    vals = vals[idx]
    vecs = vecs[:, idx]

    pos = vals > 1e-12
    vals = vals[pos]
    vecs = vecs[:, pos]
    if len(vals) == 0:
        raise ValueError(
            "PCoA failed: no positive eigenvalues. This usually means the "
            "distance matrix has no usable between-sample variation, or too few "
            "samples matched between the feature table and environmental table."
        )

    if len(vals) < n_axes:
        # Keep the script running even if only one real axis exists.
        coords = vecs[:, :len(vals)] * np.sqrt(vals[:len(vals)])
        coords = np.column_stack([coords, np.zeros((coords.shape[0], n_axes - coords.shape[1]))])
        explained = np.concatenate([vals / vals.sum(), np.zeros(n_axes - len(vals))])[:n_axes]
    else:
        coords = vecs[:, :n_axes] * np.sqrt(vals[:n_axes])
        explained = vals[:n_axes] / vals.sum()
    return coords, explained

def bh_fdr(pvals: pd.Series) -> pd.Series:
    p = pvals.copy().astype(float)
    n = p.notna().sum()
    if n == 0:
        return p

    order = p.sort_values().index
    ranked = p.loc[order].values
    adj = np.empty_like(ranked)

    for i, pv in enumerate(ranked, start=1):
        adj[i - 1] = pv * n / i
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0, 1)

    out = p.copy()
    out.loc[order] = adj
    return out


# ----------------------------
# Envfit
# ----------------------------
def envfit(scores: pd.DataFrame, env: pd.DataFrame, vars_list, n_perm=999, min_n=30):
    rng = np.random.default_rng(42)
    out_rows = []

    common = scores.index.intersection(env.index)
    S = scores.loc[common, ["Axis1", "Axis2"]].copy()
    E = env.loc[common, :].copy()

    for v in vars_list:
        if v not in E.columns:
            continue

        y = ensure_numeric(E[v])
        xy = pd.concat([S["Axis1"], S["Axis2"], y], axis=1).dropna()
        n = xy.shape[0]
        if n < min_n:
            continue

        a1 = xy.iloc[:, 0].values
        a2 = xy.iloc[:, 1].values
        yy = xy.iloc[:, 2].values

        r1, _ = spearmanr(a1, yy)
        r2, _ = spearmanr(a2, yy)
        r1 = 0.0 if np.isnan(r1) else float(r1)
        r2 = 0.0 if np.isnan(r2) else float(r2)
        stat = float(np.sqrt(r1**2 + r2**2))

        perm_stats = np.empty(n_perm, dtype=float)
        for i in range(n_perm):
            yperm = rng.permutation(yy)
            pr1, _ = spearmanr(a1, yperm)
            pr2, _ = spearmanr(a2, yperm)
            pr1 = 0.0 if np.isnan(pr1) else float(pr1)
            pr2 = 0.0 if np.isnan(pr2) else float(pr2)
            perm_stats[i] = math.sqrt(pr1**2 + pr2**2)

        pval = (np.sum(perm_stats >= stat) + 1) / (n_perm + 1)
        out_rows.append({"env_var": v, "r_axis1": r1, "r_axis2": r2, "stat": stat, "p": pval, "n": n})

    df = pd.DataFrame(out_rows)
    if df.empty:
        return df
    df["q_bh"] = bh_fdr(df["p"])
    return df.sort_values(["q_bh", "stat"], ascending=[True, False])


# ----------------------------
# Plotting
# ----------------------------
def plot_ordination(
    ax,
    coords: pd.DataFrame,
    explained,
    color: pd.Series,
    title: str,
    axis_labels=("Axis1", "Axis2"),
    envfit_df: pd.DataFrame = None,
    norm=None,
    top_k=4,
    env_label_map=None,
):
    sc = ax.scatter(
        coords["Axis1"], coords["Axis2"],
        c=color.values,
        s=18, alpha=0.90,
        linewidths=0,
        cmap=CONTINUOUS_CMAP,
        norm=norm,
        rasterized=True
    )

    ax.axhline(0, lw=0.8, color="0.35")
    ax.axvline(0, lw=0.8, color="0.35")

    ax.set_title(title)

    if explained is not None and len(explained) >= 2:
        ax.set_xlabel(f"{axis_labels[0]} ({explained[0]*100:.1f}%)")
        ax.set_ylabel(f"{axis_labels[1]} ({explained[1]*100:.1f}%)")
    else:
        ax.set_xlabel(axis_labels[0])
        ax.set_ylabel(axis_labels[1])

    ax.tick_params(width=0.8, length=3)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)

    if envfit_df is not None and not envfit_df.empty:
        sig = envfit_df.loc[envfit_df["q_bh"] <= ENVFIT_FDR_ALPHA].copy()
        if not sig.empty:
            sig = sig.sort_values("stat", ascending=False).head(top_k)

            x0, x1 = ax.get_xlim()
            y0, y1 = ax.get_ylim()
            xr = x1 - x0
            yr = y1 - y0

            base = 0.16
            label_fs = 10
            arrow_lw = 1.2

            mags = np.sqrt(sig["r_axis1"]**2 + sig["r_axis2"]**2)
            max_mag = float(mags.max()) if float(mags.max()) > 0 else 1.0

            used = []
            for _, r in sig.iterrows():
                dx = float(r["r_axis1"])
                dy = float(r["r_axis2"])
                mag = math.sqrt(dx*dx + dy*dy)
                if mag == 0:
                    continue

                sx = (dx / max_mag) * base * xr
                sy = (dy / max_mag) * base * yr
                max_sx = 0.0
                max_sy = 0.0

                # keep arrow tip inside current axes (prevents "missing" vectors after zoom)
                pad = 0.02
                sx = np.clip(sx, x0 + pad * xr, x1 - pad * xr)
                sy = np.clip(sy, y0 + pad * yr, y1 - pad * yr)

                ax.annotate(
                    "",
                    xy=(sx, sy), xytext=(0, 0),
                    arrowprops=dict(
                        arrowstyle="-|>",
                        lw=arrow_lw,
                        color="black",
                        mutation_scale=12,
                        shrinkA=0,
                        shrinkB=0,
                    ),
                    zorder=20,       # <- above points/axes
                    clip_on=False    # <- don’t clip at axes boundary (helps zoom panels)
                )

                label = r["env_var"]
                if env_label_map and label in env_label_map:
                    label = env_label_map[label]

                tx, ty = sx * 1.08, sy * 1.08
                for (ux, uy) in used:
                    if abs(tx - ux) < 0.05 * xr and abs(ty - uy) < 0.05 * yr:
                        tx += 0.04 * xr * (1 if tx >= 0 else -1)
                        ty += 0.04 * yr * (1 if ty >= 0 else -1)
                used.append((tx, ty))

                ax.text(
                    tx, ty, label,
                    fontsize=label_fs,
                    ha="center", va="center",
                    color="black",
                    zorder=6,
                    bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.75)
                )

    return sc

def _zoom_limits_quantile(x, y, q=0.95, pad=0.06, add_origin=True):
    x = np.asarray(x); y = np.asarray(y)
    lo = (1 - q) / 2
    hi = 1 - lo
    xlo, xhi = np.quantile(x, [lo, hi])
    ylo, yhi = np.quantile(y, [lo, hi])

    if add_origin:
        xlo = min(xlo, 0.0); xhi = max(xhi, 0.0)
        ylo = min(ylo, 0.0); yhi = max(yhi, 0.0)

    dx = (xhi - xlo) * pad if xhi > xlo else 1.0 * pad
    dy = (yhi - ylo) * pad if yhi > ylo else 1.0 * pad
    return (xlo - dx, xhi + dx), (ylo - dy, yhi + dy)


def apply_main_panel_limits(ax, coords: pd.DataFrame, block: str):
    """
    Apply panel-specific display limits for the final 4-panel figure.

    Important:
    - This only changes the plotted window.
    - It does not remove samples from ordination, envfit, correlations, or heatmap calculations.
    - Limits must be applied before plot_ordination(), because envfit arrows are scaled
      using the current axis limits.
    """
    mode = PANEL_VIEW_MODE.get(block, "full")

    if mode == "full":
        return

    if mode == "manual":
        if block not in PANEL_AXIS_LIMITS:
            raise ValueError(
                f"{block} is set to manual mode, but no PANEL_AXIS_LIMITS entry was provided."
            )
        ax.set_xlim(*PANEL_AXIS_LIMITS[block]["xlim"])
        ax.set_ylim(*PANEL_AXIS_LIMITS[block]["ylim"])
        return

    if mode == "quantile":
        q = PANEL_ZOOM_Q_BY_BLOCK.get(block, ZOOM_Q)
        xlim, ylim = _zoom_limits_quantile(
            coords["Axis1"].values,
            coords["Axis2"].values,
            q=q,
            pad=ZOOM_PAD,
            add_origin=ZOOM_ADD_ORIGIN,
        )
        ax.set_xlim(*xlim)
        ax.set_ylim(*ylim)
        return

    raise ValueError(f"Unknown PANEL_VIEW_MODE for {block}: {mode}")


def plot_ordination_full_and_zoom(
    ax_full, ax_zoom,
    coords, explained, color,
    title, axis_labels,
    envfit_df=None,
    top_k=ENVFIT_TOP_K,
    env_label_map=ENV_LABEL_MAP,
    zoom_q=ZOOM_Q,
    zoom_pad=ZOOM_PAD
):
    # FULL
    sc_full = plot_ordination(
        ax=ax_full,
        coords=coords,
        explained=explained,
        color=color,
        title=title + " (full)",
        axis_labels=axis_labels,
        envfit_df=envfit_df,
        top_k=top_k,
        env_label_map=env_label_map,
    )

    # --- ZOOM: set limits FIRST ---
    xlim, ylim = _zoom_limits_quantile(
        coords["Axis1"].values,
        coords["Axis2"].values,
        q=zoom_q,
        pad=zoom_pad,
        add_origin=ZOOM_ADD_ORIGIN
    )
    ax_zoom.set_xlim(*xlim)
    ax_zoom.set_ylim(*ylim)

    # --- then draw ONCE (arrows scale/clamp uses zoom limits) ---
    sc_zoom = plot_ordination(
        ax=ax_zoom,
        coords=coords,
        explained=explained,
        color=color,
        title=title + " (zoom)",
        axis_labels=axis_labels,
        envfit_df=envfit_df,
        top_k=top_k,
        env_label_map=env_label_map,
    )

    return sc_full, sc_zoom


def plot_ordination_zoom_only(
    ax,
    coords,
    explained,
    color,
    title,
    axis_labels,
    envfit_df=None,
    top_k=ENVFIT_TOP_K,
    env_label_map=ENV_LABEL_MAP,
    zoom_q=ZOOM_Q,
    zoom_pad=ZOOM_PAD,
):
    """
    Draw a single zoomed ordination panel.

    Important: zoom limits are set before calling plot_ordination(), because
    the envfit arrows are scaled from the current axis limits.
    """
    xlim, ylim = _zoom_limits_quantile(
        coords["Axis1"].values,
        coords["Axis2"].values,
        q=zoom_q,
        pad=zoom_pad,
        add_origin=ZOOM_ADD_ORIGIN
    )
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)

    return plot_ordination(
        ax=ax,
        coords=coords,
        explained=explained,
        color=color,
        title=title + " (zoom)",
        axis_labels=axis_labels,
        envfit_df=envfit_df,
        top_k=top_k,
        env_label_map=env_label_map,
    )



def plot_heatmap(ax, blocks, env_vars, corr_mat, n_mat, title):
    im = ax.imshow(
        corr_mat,
        aspect="auto",
        interpolation="nearest",
        vmin=-1, vmax=1,
        cmap="RdBu_r"
    )

    ax.set_title(title)
    ax.set_yticks(range(len(blocks)))
    ax.set_yticklabels(blocks)

    ax.set_xticks(range(len(env_vars)))
    ax.set_xticklabels([ENV_LABEL_MAP.get(v, v) for v in env_vars], rotation=45, ha="right")

    ax.tick_params(width=0.8, length=3)
    for spine in ax.spines.values():
        spine.set_linewidth(0.9)

    for i in range(len(blocks)):
        for j in range(len(env_vars)):
            if not np.isnan(corr_mat[i, j]) and not np.isnan(n_mat[i, j]):
                ax.text(j, i, f"{int(n_mat[i, j])}", ha="center", va="center", fontsize=8, color="black")

    return im


# ----------------------------
# Data loading
# ----------------------------
def _index_preview(path: Path, n: int = 5):
    try:
        idx = pd.read_csv(path, index_col=0, nrows=n).index.astype(str).tolist()
        return idx
    except Exception:
        return []

def _count_index_overlap(csv_a: Path, csv_b: Path) -> int:
    try:
        a = pd.read_csv(csv_a, index_col=0, usecols=[0])
        b = pd.read_csv(csv_b, index_col=0, usecols=[0])
        a.index = a.index.astype(str).str.strip()
        b.index = b.index.astype(str).str.strip()
        return len(a.index.intersection(b.index))
    except Exception:
        return 0

def resolve_env_file() -> Path:
    """Find the real sample-level environment table and avoid envfit_results.csv.

    The ordination files are indexed by sample IDs such as B19/B20/RPA..., while
    envfit_results.csv is indexed by block names such as KRAKEN/EC_L3/IMGVR.
    Loading envfit_results.csv as the environmental table causes zero matched
    samples, which is the failure seen in the traceback.
    """
    candidates = []

    # First choice: the expected file in gradient_outputs.
    candidates.append(ENV_FILE)

    # Common recovery choices if the script is launched from a subfolder.
    candidates.append(BASE_DIR.parent / "environment_numeric_all_samples.csv")
    candidates.append(BASE_DIR / "gradient_outputs" / "environment_numeric_all_samples.csv")

    # Recursive fallback; exclude output folders and envfit result files.
    for root in [BASE_DIR, BASE_DIR.parent]:
        try:
            for p in root.rglob("environment_numeric_all_samples.csv"):
                candidates.append(p)
        except Exception:
            pass

    # De-duplicate while preserving order.
    seen = set()
    uniq = []
    for p in candidates:
        p = Path(p)
        key = str(p.resolve()) if p.exists() else str(p)
        if key not in seen:
            seen.add(key)
            uniq.append(p)

    # Use any available ordination/feature file to validate sample-ID overlap.
    validation_files = []
    for p in list(FEATURE_FILES.values()) + list(SCORES_FILES.values()):
        if p is not None and Path(p).exists():
            validation_files.append(Path(p))

    ranked = []
    for p in uniq:
        if not p.exists():
            continue
        if p.name.lower() == "envfit_results.csv" or "envfit_results" in p.name.lower():
            continue
        try:
            test = pd.read_csv(p, index_col=0, nrows=5)
        except Exception:
            continue
        # The real environment table should contain Salinity.
        if "Salinity" not in test.columns:
            continue
        overlap = 0
        for vf in validation_files:
            overlap = max(overlap, _count_index_overlap(p, vf))
        ranked.append((overlap, p))

    ranked.sort(key=lambda x: x[0], reverse=True)
    if ranked and ranked[0][0] >= 3:
        chosen = ranked[0][1]
        print(f"[INFO] Environment file: {chosen} (max sample-ID overlap = {ranked[0][0]})")
        return chosen

    available = []
    for p in uniq:
        if p.exists():
            available.append(f"- {p} | first index values: {_index_preview(p)}")
    raise FileNotFoundError(
        "Could not find a valid sample-level environment table. The script needs "
        "environment_numeric_all_samples.csv in gradient_outputs, indexed by sample IDs.\n"
        "Files checked:\n" + "\n".join(available)
    )

def load_env():
    env_path = resolve_env_file()
    env = pd.read_csv(env_path, index_col=0)
    env = normalize_sample_index(env)

    if "Salinity" not in env.columns:
        raise ValueError(
            f"The selected environment file is {env_path}, but it has no 'Salinity' column. "
            "This is not the correct sample-level metadata table."
        )

    # Convert only columns that can be numeric. Non-numeric metadata columns are not used downstream.
    for c in env.columns:
        converted = pd.to_numeric(env[c], errors="coerce")
        if converted.notna().sum() > 0:
            env[c] = converted

    print(f"[INFO] Environment rows: {env.shape[0]}; first sample IDs: {list(env.index[:5])}")
    return env

def load_feature_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df = normalize_sample_index(df)
    df = df.apply(pd.to_numeric, errors="coerce").fillna(0.0)

    # Drop feature columns that are completely empty after numeric conversion.
    df = df.loc[:, df.sum(axis=0) > 0]

    # Drop samples with no usable feature abundance.
    row_sums = df.sum(axis=1)
    df = df.loc[row_sums > 0]
    row_sums = df.sum(axis=1).replace(0, np.nan)

    df = df.div(row_sums, axis=0).fillna(0.0)
    return df

def load_scores_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, index_col=0)
    df = normalize_sample_index(df)
    if {"Axis1", "Axis2"}.issubset(df.columns):
        out = df[["Axis1", "Axis2"]].copy()
    elif {"PC1", "PC2"}.issubset(df.columns):
        out = df[["PC1", "PC2"]].rename(columns={"PC1": "Axis1", "PC2": "Axis2"})
    else:
        raise ValueError(f"{path} missing Axis1/Axis2 or PC1/PC2 columns.")
    out["Axis1"] = ensure_numeric(out["Axis1"])
    out["Axis2"] = ensure_numeric(out["Axis2"])
    return out.dropna(subset=["Axis1", "Axis2"])


# ----------------------------
# MAIN
# ----------------------------
def main():
    safe_mkdir(OUTDIR)
    env = load_env()

    ord_coords = {}
    ord_explained = {}
    ord_mode = {}          # "PCoA" or "scores"
    envfit_tables = {}

    def use_saved_scores(block, reason):
        """Fallback to saved PCA/scores files when Bray-Curtis PCoA is impossible."""
        s_path = SCORES_FILES.get(block)
        if s_path is None or not s_path.exists():
            raise FileNotFoundError(
                f"{block}: Bray-Curtis PCoA could not be computed ({reason}), "
                f"and no saved score file was found at {s_path}."
            )
        s = load_scores_table(s_path)
        common_s = s.index.intersection(env.index)
        if len(common_s) < 3:
            raise ValueError(
                f"{block}: saved score fallback has only {len(common_s)} samples matching the "
                "environment table. Check sample IDs in environment_numeric_all_samples.csv."
            )
        coords_df_s = s.loc[common_s]
        ord_coords[block] = coords_df_s
        ord_explained[block] = None
        ord_mode[block] = "scores"
        envfit_tables[block] = envfit(coords_df_s, env.loc[common_s], ENV_VARS, n_perm=ENVFIT_N_PERM, min_n=ENVFIT_MIN_N)
        print(f"[WARN] {block}: using saved scores from {s_path} because Bray-Curtis PCoA failed: {reason}")

    # --- Build ordinations + envfit tables ---
    for block in BLOCKS:
        feat_path = FEATURE_FILES.get(block)
        if feat_path is not None and feat_path.exists():
            try:
                X = load_feature_table(feat_path)
                common = X.index.intersection(env.index)
                if len(common) < 3:
                    raise ValueError(
                        f"only {len(common)} samples matched between {feat_path} and {ENV_FILE}. "
                        "This is usually a sample-ID/index mismatch."
                    )
                X = X.loc[common]
                E = env.loc[common]

                D = bray_curtis_distance(X.values)
                coords, explained = pcoa_from_distance(D, n_axes=2)
                coords_df = pd.DataFrame(coords, index=common, columns=["Axis1", "Axis2"])

                ord_coords[block] = coords_df
                ord_explained[block] = explained
                ord_mode[block] = "PCoA"
                envfit_tables[block] = envfit(coords_df, E, ENV_VARS, n_perm=ENVFIT_N_PERM, min_n=ENVFIT_MIN_N)
            except Exception as e:
                use_saved_scores(block, str(e))
        else:
            use_saved_scores(block, f"feature file not found at {feat_path}")

    # Save envfit results
    all_envfit = []
    for block, df in envfit_tables.items():
        if df is None or df.empty:
            continue
        tmp = df.copy()
        tmp.insert(0, "block", block)
        all_envfit.append(tmp)
    if all_envfit:
        pd.concat(all_envfit, ignore_index=True).to_csv(OUTDIR / "envfit_results.csv", index=False)

    # --- Composite Figure D (same style as before) ---
    fig, axs = plt.subplots(2, 2, figsize=(14.5, 11.0))
    ord_axes = [axs[0, 0], axs[0, 1], axs[1, 0]]
    heat_ax = axs[1, 1]

    scatters = {}
    for ax, block, panel_tag in zip(ord_axes, BLOCKS, ["D1", "D2", "D3"]):
        coords = ord_coords[block]
        common = coords.index.intersection(env.index)

        cvar = COLOR_VAR[block]
        color = ensure_numeric(env.loc[common, cvar])

        if ord_mode[block] == "PCoA":
            axis_labels = ("PCoA1", "PCoA2")
        else:
            axis_labels = ("PC1", "PC2")

        title = TITLE_MAP.get(block, block)
        if ord_mode[block] == "PCoA":
            title = f"{title} (Bray–Curtis PCoA)"
        else:
            title = f"{title} (scores)"

        # Final Figure D uses panel-specific display windows:
        # KRAKEN = full scale; EC_L3 and IMGVR = restricted display windows.
        # The ordination coordinates, envfit, and correlation calculations still use all matched samples.
        coords_panel = coords.loc[common]
        apply_main_panel_limits(ax, coords_panel, block)

        sc = plot_ordination(
            ax=ax,
            coords=coords_panel,
            explained=ord_explained.get(block),
            color=color,
            title=title,
            axis_labels=axis_labels,
            envfit_df=envfit_tables.get(block),
            top_k=ENVFIT_TOP_K,
            env_label_map=ENV_LABEL_MAP,
        )

        scatters[block] = (sc, cvar)
        ax.text(0.01, 0.99, panel_tag, transform=ax.transAxes, ha="left", va="top",
                fontsize=12, fontweight="bold")

    # Shared colorbar in dedicated axes (won't change subplot geometry)
    primary_cvar = COLOR_VAR["KRAKEN"]
    primary_label = ENV_LABEL_MAP.get(primary_cvar, primary_cvar)
    primary_blocks = [b for b in BLOCKS if COLOR_VAR[b] == primary_cvar]

    if primary_blocks:
        vmins, vmaxs = [], []
        for b in primary_blocks:
            common = ord_coords[b].index.intersection(env.index)
            vals = ensure_numeric(env.loc[common, primary_cvar]).dropna().values
            if len(vals):
                vmins.append(vals.min()); vmaxs.append(vals.max())
        vmin = float(min(vmins)) if vmins else None
        vmax = float(max(vmaxs)) if vmaxs else None
        norm = plt.Normalize(vmin=vmin, vmax=vmax) if (vmin is not None and vmax is not None) else None
        for b in primary_blocks:
            sc, _ = scatters[b]
            if norm is not None:
                sc.set_norm(norm)

        cax = fig.add_axes([0.92, 0.56, 0.018, 0.33])
        cb = fig.colorbar(scatters[primary_blocks[0]][0], cax=cax)
        cb.set_label(primary_label)
        cb.outline.set_linewidth(0.9)
        cb.ax.tick_params(width=0.8, length=3)

    # Heatmap
    env_vars = ENV_VARS
    corr_mat = np.full((len(BLOCKS), len(env_vars)), np.nan, dtype=float)
    n_mat = np.full((len(BLOCKS), len(env_vars)), np.nan, dtype=float)

    for bi, block in enumerate(BLOCKS):
        axis = BEST_AXIS_PER_BLOCK[block]
        coords = ord_coords[block]
        common = coords.index.intersection(env.index)

        x = ensure_numeric(coords.loc[common, axis])
        for vi, v in enumerate(env_vars):
            if v not in env.columns:
                continue
            y = ensure_numeric(env.loc[common, v])
            xy = pd.concat([x, y], axis=1).dropna()
            n = xy.shape[0]
            if n < ENVFIT_MIN_N:
                continue
            rho, _ = spearmanr(xy.iloc[:, 0], xy.iloc[:, 1])
            if not np.isnan(rho):
                corr_mat[bi, vi] = rho
                n_mat[bi, vi] = n

    im = plot_heatmap(
        heat_ax, BLOCKS, env_vars, corr_mat, n_mat,
        title="D4 Axis–environment correlations (Spearman ρ; numbers = N)"
    )
    heat_ax.text(0.01, 0.99, "D4", transform=heat_ax.transAxes,
                 ha="left", va="top", fontsize=12, fontweight="bold")

    cax_hm = fig.add_axes([0.92, 0.14, 0.018, 0.33])
    cb_hm = fig.colorbar(im, cax=cax_hm)
    cb_hm.set_label("Spearman ρ")
    cb_hm.outline.set_linewidth(0.9)
    cb_hm.ax.tick_params(width=0.8, length=3)

    fig.tight_layout(rect=[0.0, 0.0, 0.90, 1.0])
    for ext in FIG_FORMATS:
        fig.savefig(OUTDIR / f"FigureD_publication.{ext}", dpi=FIG_DPI)
    plt.close(fig)

    # --- Per-block FULL + ZOOM (IMPORTANT FIX: separate cbar axis) ---
    for block in BLOCKS:
        coords = ord_coords[block]
        common = coords.index.intersection(env.index)
        coords_use = coords.loc[common]

        cvar = COLOR_VAR[block]
        color = ensure_numeric(env.loc[common, cvar])

        if ord_mode[block] == "PCoA":
            axis_labels = ("PCoA1", "PCoA2")
            title = f"{TITLE_MAP.get(block, block)} (Bray–Curtis PCoA)"
        else:
            axis_labels = ("PC1", "PC2")
            title = f"{TITLE_MAP.get(block, block)} (scores)"

        # Create room on the right for the colorbar axis
        fig, (ax_full, ax_zoom) = plt.subplots(1, 2, figsize=(12.8, 5.5))
        fig.subplots_adjust(right=0.88, wspace=0.18)

        sc_full, sc_zoom = plot_ordination_full_and_zoom(
            ax_full=ax_full,
            ax_zoom=ax_zoom,
            coords=coords_use,
            explained=ord_explained.get(block),
            color=color,
            title=title,
            axis_labels=axis_labels,
            envfit_df=envfit_tables.get(block),
            zoom_q=ZOOM_Q,
            zoom_pad=ZOOM_PAD
        )

        # Dedicated colorbar axis so it doesn't warp subplot sizes
        cax = fig.add_axes([0.90, 0.15, 0.02, 0.70])
        cb = fig.colorbar(sc_full, cax=cax)
        cb.set_label(ENV_LABEL_MAP.get(cvar, cvar))
        cb.outline.set_linewidth(0.9)
        cb.ax.tick_params(width=0.8, length=3)

        for ext in FIG_FORMATS:
            fig.savefig(OUTDIR / f"Figure_{block}_full_zoom.{ext}", dpi=FIG_DPI)
        plt.close(fig)

    print(f"[DONE] Wrote figures to: {OUTDIR}")
    print(" - FigureD_publication.(png/pdf) [4-panel composite: KRAKEN full, EC_L3/IMGVR restricted display]")
    print(" - Figure_{block}_full_zoom.(png/pdf) per block")
    print(" - envfit_results.csv")


if __name__ == "__main__":
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        main()
