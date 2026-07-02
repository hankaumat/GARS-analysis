# gars_VMR_vs_salinity_continuous_FINAL4.py
# VMR contínuo vs Salinity e DOC — agora com SD nos DOIS painéis

import os, warnings, argparse
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from statsmodels.nonparametric.smoothers_lowess import lowess
from scipy.stats import spearmanr

warnings.filterwarnings("ignore")
sns.set(style="whitegrid", context="talk")

# ---------------- Helpers ----------------
def coerce_num(x: pd.Series) -> pd.Series:
    s = x.astype(str).str.replace("%", "", regex=False).str.strip()
    s = s.str.replace(".", "", regex=False).where(
        s.str.contains(",") & ~s.str.contains(r"\.\d"), s
    )
    s = s.str.replace(",", ".", regex=False)
    return pd.to_numeric(s, errors="coerce")

def first_existing(df, candidates):
    for c in candidates:
        if c in df.columns:
            return c
    return None

def mgL_to_uM_DOC(mgL):
    return mgL * (1000.0 / 12.011)

def binned_stats(x, y, nbins=12):
    bins = np.linspace(np.nanmin(x), np.nanmax(x), nbins + 1)
    centers, mean, sd = [], [], []
    for i in range(len(bins)-1):
        mask = (x >= bins[i]) & (x < bins[i+1])
        if np.sum(mask) >= 2:
            centers.append((bins[i] + bins[i+1]) / 2)
            mean.append(np.nanmean(y[mask]))
            sd.append(np.nanstd(y[mask]))
    return np.array(centers), np.array(mean), np.array(sd)

# ---------------- Main ----------------
p = argparse.ArgumentParser(description="VMR vs salinity & DOC with SD ribbons")
p.add_argument("--xlsx", required=True)
p.add_argument("--outdir", default="vmr_enhanced_outputs")
p.add_argument("--nbins", type=int, default=12)
args = p.parse_args()

os.makedirs(args.outdir, exist_ok=True)
df = pd.read_excel(args.xlsx)

# Column detection
sal_col   = first_existing(df, ["Salinity", "Salin", "Salinity (psu)"])
virus_col = first_existing(df, ["Total virus", "total virus", "Virus total", "Total Virus"])
bact_col  = first_existing(df, ["Total bacteria", "total bacteria", "Total Bacteria"])
doc_uM_col  = first_existing(df, ["DOC (µM)", "DOC (uM)", "DOC µM"])
doc_mgL_col = first_existing(df, ["DOC (mg/L)", "DOC mg/L", "DOC", "DOC (mg L-1)"])

if not all([sal_col, virus_col, bact_col]):
    raise SystemExit("❌ Missing required columns.")

sal    = coerce_num(df[sal_col])
virus  = coerce_num(df[virus_col])
bact   = coerce_num(df[bact_col])
doc_uM = pd.Series(np.nan, index=df.index)

if doc_uM_col:
    doc_uM = coerce_num(df[doc_uM_col])
if doc_mgL_col:
    doc_uM = doc_uM.fillna(mgL_to_uM_DOC(coerce_num(df[doc_mgL_col])))

VMR = virus / bact

tidy = (
    pd.DataFrame({
        "Sample": df.get("Metagenome id", df.index).astype(str),
        "Salinity": sal,
        "DOC_uM": doc_uM,
        "VMR": VMR
    })
    .replace([np.inf, -np.inf], np.nan)
    .dropna(subset=["Salinity", "VMR"])
)

# === Spearman correlations ===
rho, pval = spearmanr(tidy["Salinity"], tidy["VMR"], nan_policy="omit")
rho_doc, pval_doc = spearmanr(tidy["DOC_uM"], tidy["VMR"], nan_policy="omit")

# === Trend + SD (Salinity) ===
cx, mean, sd = binned_stats(tidy["Salinity"], tidy["VMR"], nbins=args.nbins)
sm = lowess(tidy["VMR"], tidy["Salinity"], frac=0.3)

# === Trend + SD (DOC) ===
cx_doc, mean_doc, sd_doc = binned_stats(
    tidy["DOC_uM"].values, tidy["VMR"].values, nbins=args.nbins
)
sm2 = lowess(tidy["VMR"], tidy["DOC_uM"], frac=0.3, return_sorted=True)

# ---------------- PLOTS ----------------
fig, axes = plt.subplots(1, 2, figsize=(15,6), sharey=True)

xmin = tidy["Salinity"].min()
xmax = tidy["Salinity"].max()
xpad = max(0.6, 0.03 * (xmax - xmin))
xleft = xmin - xpad
xright = xmax + xpad

river_max = 2
plume_max = 32

# === PANEL 1 ===
ax = axes[0]
sc = ax.scatter(
    tidy["Salinity"], tidy["VMR"],
    c=tidy["DOC_uM"], cmap="berlin",
    s=80, edgecolor="white", lw=0.4
)

# Salinity zones
ax.axvspan(xleft, river_max,  color="#ccebc5", alpha=0.35)
ax.axvspan(river_max, plume_max, color="#fbb4ae", alpha=0.25)
ax.axvspan(plume_max, xright, color="#b3cde3", alpha=0.25)

# SD ribbon (salinity)
if len(cx) > 0:
    ax.fill_between(cx, mean - sd, mean + sd, color="gray", alpha=0.18)

# LOWESS
ax.plot(sm[:,0], sm[:,1], color="black", lw=2)

ax.set_xlim(xleft, xright)
ax.set_xlabel("Salinity")
ax.set_ylabel("VMR")
ax.set_title("VMR vs Salinity")

# p-value (salinity)
ax.annotate(f"ρ={rho:.2f}, p={pval:.1e}",
            xy=(0,1.02), xycoords="axes fraction")

# DOC colorbar
cbar_ax = fig.add_axes([0.125, 0.12, 0.35, 0.02])
cbar = plt.colorbar(sc, cax=cbar_ax, orientation="horizontal")
cbar.set_label("DOC (µM)")

# === PANEL 2 ===
ax2 = axes[1]
sc2 = ax2.scatter(
    tidy["DOC_uM"], tidy["VMR"],
    c=tidy["Salinity"], cmap="berlin",
    s=80, edgecolor="white", lw=0.4
)

# SD ribbon (DOC)
if len(cx_doc) > 0:
    ax2.fill_between(cx_doc, mean_doc - sd_doc, mean_doc + sd_doc,
                     color="gray", alpha=0.18)

# LOWESS (DOC)
ax2.plot(sm2[:,0], sm2[:,1], color="black", lw=2)

ax2.set_xlabel("DOC (µM)")
ax2.set_title("VMR vs DOC")

# p-value (DOC)
ax2.annotate(f"ρ={rho_doc:.2f}, p={pval_doc:.1e}",
             xy=(0,1.02), xycoords="axes fraction")

# Salinity colorbar
cbar2_ax = fig.add_axes([0.55, 0.12, 0.35, 0.02])
cbar2 = plt.colorbar(sc2, cax=cbar2_ax, orientation="horizontal")
cbar2.set_label("Salinity (PSU)")

for a in axes:
    a.grid(True, alpha=0.25)

plt.tight_layout(rect=[0, 0.15, 1, 1])
outfile = os.path.join(args.outdir, "VMR_salinity_DOC_final4.png")
fig.savefig(outfile, dpi=300)
plt.close(fig)

tidy.to_csv(os.path.join(args.outdir, "VMR_per_sample.tsv"), sep="\t", index=False)
print(f"✅ Figure saved: {outfile}")
