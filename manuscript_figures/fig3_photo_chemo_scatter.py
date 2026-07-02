"""
GARS – Photosynthesis–Chemosynthesis Coupling Analysis
=======================================================
Addresses the question: Is there a coupling between photosynthesis and
chemosynthesis in GARS? Inspired by Lima-Mendez et al. 2015 (Science).

Three complementary analyses:
  1. Direct association: photo% vs chemo% scatter + Spearman rho
  2. Partial correlation: after removing salinity trend from both variables
     (reveals residual coupling beyond the shared salinity driver)
  3. Station-paired analysis: surface photo% vs sub-plume chemo% at the
     same station — the most direct test of a trophic DOC/POC export link
  4. Co-occurrence heatmap: Spearman rho between key photosynthetic and
     chemosynthetic genera across all samples (Lima-Mendez approach)

Outputs:
  gars_coupling_scatter.png      panels 1–3
  gars_coupling_cooccurrence.png panel 4
"""

import os, re, warnings
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from scipy import stats
from scipy.stats import spearmanr

warnings.filterwarnings('ignore')

# ── Config ─────────────────────────────────────────────────────────────────────
EXCLUDE = {'NB1-VIR','NB2-VIR','NB6-VIR','NB10-vir-p','NB10-raso-p'}

BASE    = os.path.dirname(os.path.abspath(__file__))
KRAKEN  = os.path.join(BASE, 'GARS_kraken2_Hannah_julho2025.xlsx - GARS_kraken2.csv')
ENV_CSV = os.path.join(BASE, 'gradient_outputs', 'environment_numeric_all_samples.csv')
SAL_TSV = os.path.join(BASE, 'sample_salinity.tsv')

# Manuscript color palette
CMAP       = 'cividis'
RIVER_COL  = '#ccebc5'
PLUME_COL  = '#fbb4ae'
OCEAN_COL  = '#b3cde3'
PHOTO_C    = '#1b9e77'   # Dark2 green
CHEMO_C    = '#d95f02'   # Dark2 orange
ZONE_ALPHA = 0.25

# ── Load data ─────────────────────────────────────────────────────────────────
kr = pd.read_csv(KRAKEN)
sample_cols = [c for c in kr.columns if c != 'Column1' and c not in EXCLUDE]

def get_exact(name):
    row = kr[kr['Column1'].str.strip() == name]
    return row.iloc[0] if len(row) > 0 else None

def sum_contains(kw_list):
    mask = kr['Column1'].apply(
        lambda x: any(k.lower() in str(x).lower() for k in kw_list))
    return kr[mask][sample_cols].sum(axis=0)

bact_row      = get_exact('Bacteria')
cyano_row     = get_exact('Cyanobacteriota')
chemo_sulfur  = sum_contains(['Sulfurimonas','Sulfurovum','Thiomicrospira',
                               'Thiobacillus','Beggiatoa','Achromatium'])
chemo_ammonia = sum_contains(['Nitrosopumilus','Nitrosomonas','Nitrosospira',
                               'Nitrospira','Nitrobacter','Nitrosoarchaeum'])
chemo_methane = sum_contains(['Methylococcus','Methyloversatilis','Methylocystis'])

sal = pd.read_csv(SAL_TSV, sep='\t')
env = pd.read_csv(ENV_CSV, index_col=0)
env['depth_num'] = pd.to_numeric(env['Depth'], errors='coerce')

# ── Build per-sample table ────────────────────────────────────────────────────
rows = []
for sid in sample_cols:
    sal_row  = sal[sal['Metagenome id'] == sid]
    salinity = sal_row['_Salinity_num'].values[0] if len(sal_row) > 0 else np.nan
    depth    = env.loc[sid, 'depth_num'] if sid in env.index else np.nan

    name_up      = sid.upper()
    is_surf_name = any(k in name_up for k in ['RASO','SUP'])
    is_deep_name = any(k in name_up for k in ['FUNDO','FUND'])
    is_surface   = is_surf_name or (not is_deep_name and not np.isnan(depth) and depth <= 3)
    is_deep      = is_deep_name or (not is_surf_name  and not np.isnan(depth) and depth >= 6)
    is_subplume  = is_deep and (not np.isnan(salinity) and salinity > 10)

    bact_n  = int(bact_row[sid])  if bact_row  is not None else 0
    cyano_n = int(cyano_row[sid]) if cyano_row is not None else 0
    chemo_n = int(chemo_sulfur[sid]) + int(chemo_ammonia[sid]) + int(chemo_methane[sid])
    denom   = bact_n if bact_n > 0 else 1

    # station ID for pairing
    station = None
    layer   = None
    m = re.match(r'(NB\d+)[-_]?(RASO|FUNDO|raso|fundo)', sid, re.IGNORECASE)
    if m:
        station = m.group(1).upper()
        layer   = 'surface' if 'raso' in m.group(2).lower() else 'deep'
    else:
        m2 = re.match(r'(RPA\d+)(SUP|FUN|Sup|Fund|fundo)', sid, re.IGNORECASE)
        if m2:
            station = m2.group(1).upper()
            layer   = 'surface' if re.match(r'sup', m2.group(2), re.IGNORECASE) else 'deep'

    rows.append(dict(
        sample     = sid,
        salinity   = salinity,
        depth      = depth,
        is_surface = is_surface,
        is_deep    = is_deep,
        is_subplume= is_subplume,
        station    = station,
        layer      = layer,
        photo_pct  = cyano_n / denom * 100,
        chemo_pct  = chemo_n / denom * 100,
        sulfur_pct = int(chemo_sulfur[sid]) / denom * 100,
        ammonia_pct= int(chemo_ammonia[sid]) / denom * 100,
    ))

df    = pd.DataFrame(rows)
df_sal = df.dropna(subset=['salinity']).copy()

# Flag anomalous samples: photo% > 100% indicates cyano reads exceed bacteria reads
# (artifact of very low sequencing depth — same issue as NB10-raso-p)
df_sal = df_sal[df_sal['photo_pct'] <= 100].copy()

print(f"Total samples with salinity (photo% ≤ 100%): {len(df_sal)}")

# ── Analysis 1 & 2: Direct + partial correlation ──────────────────────────────
# Only samples with both valid photo and chemo and salinity
valid = df_sal.dropna(subset=['photo_pct','chemo_pct','salinity'])
x_sal = valid['salinity'].values
x_ph  = valid['photo_pct'].values
x_ch  = valid['chemo_pct'].values

r_direct, p_direct = spearmanr(x_ph, x_ch)
sig_direct = '***' if p_direct < 0.001 else '**' if p_direct < 0.01 else '*' if p_direct < 0.05 else 'ns'
print(f"\nDirect Spearman (photo vs chemo): ρ={r_direct:+.3f}, p={p_direct:.4f} {sig_direct} (n={len(valid)})")

# Partial correlation: residuals after removing linear salinity trend
def detrend(y, x):
    mask = ~(np.isnan(y) | np.isnan(x))
    m, b = np.polyfit(x[mask], y[mask], 1)
    return y - (m * x + b)

ph_resid = detrend(x_ph, x_sal)
ch_resid = detrend(x_ch, x_sal)
r_partial, p_partial = spearmanr(ph_resid, ch_resid)
sig_partial = '***' if p_partial < 0.001 else '**' if p_partial < 0.01 else '*' if p_partial < 0.05 else 'ns'
print(f"Partial Spearman (residuals, salinity removed): ρ={r_partial:+.3f}, p={p_partial:.4f} {sig_partial}")

# ── Analysis 3: Paired station analysis ──────────────────────────────────────
# Use df_sal (photo% ≤ 100% filter already applied) for surface layer;
# deep/sub-plume samples can exceed 100% photo in edge cases too — filter them as well
paired = df[df['station'].notna() & (df['photo_pct'] <= 100)].copy()

# Average replicates within same station × layer
station_means = (paired
    .groupby(['station','layer'])[['photo_pct','chemo_pct','salinity']]
    .mean()
    .reset_index())

surf  = station_means[station_means['layer'] == 'surface'][['station','photo_pct','salinity']].rename(
        columns={'photo_pct':'surf_photo','salinity':'surf_sal'})
deep  = station_means[station_means['layer'] == 'deep'][['station','chemo_pct','salinity']].rename(
        columns={'chemo_pct':'deep_chemo','salinity':'deep_sal'})

station_pairs = pd.merge(surf, deep, on='station')
print(f"\nPaired stations (surface + deep): n={len(station_pairs)}")
print(station_pairs[['station','surf_sal','surf_photo','deep_sal','deep_chemo']].to_string(index=False))

if len(station_pairs) >= 4:
    r_pair, p_pair = spearmanr(station_pairs['surf_photo'], station_pairs['deep_chemo'])
    sig_pair = '***' if p_pair < 0.001 else '**' if p_pair < 0.01 else '*' if p_pair < 0.05 else 'ns'
    print(f"\nPaired Spearman (surface photo% vs deep chemo%): ρ={r_pair:+.3f}, p={p_pair:.4f} {sig_pair}")
else:
    r_pair, p_pair, sig_pair = np.nan, np.nan, 'n/a'

# ── Figure 1: 3-panel coupling figure ────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 5))
fig.suptitle('GARS – Photosynthesis–Chemosynthesis Coupling', fontsize=13, fontweight='bold')

# ── Panel A: Direct scatter ──────────────────────────────────────────────────
ax = axes[0]
sc = ax.scatter(x_ph, x_ch, c=x_sal, cmap=CMAP,
                s=50, alpha=0.8, edgecolors='none', zorder=3)
cb = plt.colorbar(sc, ax=ax, fraction=0.046, pad=0.04)
cb.set_label('Salinity', fontsize=9)

# Trend line
m, b = np.polyfit(x_ph, x_ch, 1)
xl = np.linspace(x_ph.min(), x_ph.max(), 200)
ax.plot(xl, m*xl + b, color='black', lw=1.6, ls='--', zorder=4)

ax.set_xlabel('Photosynthesis\n(Cyanobacteria % of bacterial reads)', fontsize=10)
ax.set_ylabel('Chemosynthesis\n(chemo-oxidizers % of bacterial reads)', fontsize=10)
ax.set_title('A  Direct association', fontweight='bold', fontsize=10)
stat_txt = f"Spearman ρ = {r_direct:+.3f}\np = {p_direct:.4f}  {sig_direct}\nn = {len(valid)}"
ax.text(0.97, 0.97, stat_txt, transform=ax.transAxes,
        ha='right', va='top', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.85))

# ── Panel B: Partial correlation (residuals) ──────────────────────────────────
ax = axes[1]
sc2 = ax.scatter(ph_resid, ch_resid, c=x_sal, cmap=CMAP,
                 s=50, alpha=0.8, edgecolors='none', zorder=3)
cb2 = plt.colorbar(sc2, ax=ax, fraction=0.046, pad=0.04)
cb2.set_label('Salinity', fontsize=9)

m2, b2 = np.polyfit(ph_resid, ch_resid, 1)
xl2 = np.linspace(ph_resid.min(), ph_resid.max(), 200)
ax.plot(xl2, m2*xl2 + b2, color='black', lw=1.6, ls='--', zorder=4)
ax.axhline(0, color='gray', lw=0.8, ls=':')
ax.axvline(0, color='gray', lw=0.8, ls=':')

ax.set_xlabel('Photo% residual', fontsize=10)
ax.set_ylabel('Chemo% residual', fontsize=10)
ax.set_title('B  Partial correlation', fontweight='bold', fontsize=10)
stat_txt2 = f"Spearman ρ = {r_partial:+.3f}\np = {p_partial:.4f}  {sig_partial}\nn = {len(valid)}"
ax.text(0.97, 0.97, stat_txt2, transform=ax.transAxes,
        ha='right', va='top', fontsize=9,
        bbox=dict(boxstyle='round,pad=0.4', fc='white', alpha=0.85))


plt.tight_layout()
out1 = os.path.join(BASE, 'gars_coupling_scatter.png')
plt.savefig(out1, dpi=180, bbox_inches='tight')
plt.close()
print(f"\nSaved: {out1}")

# ── Analysis 4: Co-occurrence heatmap (Lima-Mendez approach) ─────────────────
# Key taxa to include
TAXA = {
    # Photosynthetic
    'Cyanobacteriota':    ['Cyanobacteriota'],
    'Prochlorococcus':    ['Prochlorococcus'],
    'Synechococcus':      ['Synechococcus'],
    # Chemosynthetic – sulfur
    'Sulfurimonas':       ['Sulfurimonas'],
    'Sulfurovum':         ['Sulfurovum'],
    'Thiomicrospira':     ['Thiomicrospira'],
    # Chemosynthetic – ammonia/nitrite
    'Nitrosopumilus':     ['Nitrosopumilus'],
    'Nitrosomonas':       ['Nitrosomonas'],
    'Nitrospira':         ['Nitrospira'],
    'Nitrobacter':        ['Nitrobacter'],
    # Heterotrophic reference
    'SAR11 clade':        ['SAR11'],
    'Alteromonadales':    ['Alteromonadales'],
    'Flavobacteriales':   ['Flavobacteriales'],
}

def get_taxa_counts(kw_list):
    mask = kr['Column1'].apply(
        lambda x: any(k.lower() in str(x).lower() for k in kw_list))
    rows_found = kr[mask]
    if len(rows_found) == 0:
        return pd.Series(0, index=sample_cols)
    return rows_found[sample_cols].sum(axis=0)

# Build matrix: samples × taxa (% of bacteria)
bact_counts = bact_row[sample_cols].astype(float)
taxa_pct = {}
for label, kws in TAXA.items():
    counts = get_taxa_counts(kws)
    taxa_pct[label] = (counts / bact_counts.replace(0, 1) * 100).values

taxa_df = pd.DataFrame(taxa_pct, index=sample_cols)

# Only keep samples with salinity (filter out NaN-salinity rows)
sal_dict = sal.set_index('Metagenome id')['_Salinity_num'].to_dict()
keep = [s for s in sample_cols if s in sal_dict and not np.isnan(float(sal_dict[s]))
        and s not in EXCLUDE]
taxa_df = taxa_df.loc[keep]
print(f"\nCo-occurrence matrix: {taxa_df.shape[0]} samples × {taxa_df.shape[1]} taxa")

# Compute pairwise Spearman correlations + p-values
labels = list(TAXA.keys())
n = len(labels)
rho_mat = np.zeros((n, n))
p_mat   = np.ones((n, n))

for i in range(n):
    for j in range(n):
        xi = taxa_df[labels[i]].values
        xj = taxa_df[labels[j]].values
        r, p = spearmanr(xi, xj)
        rho_mat[i, j] = r
        p_mat[i, j]   = p

# ── Figure 2: Co-occurrence heatmap ──────────────────────────────────────────
fig2, ax = plt.subplots(figsize=(11, 9))
fig2.suptitle('GARS – Co-occurrence: Photosynthetic × Chemosynthetic Genera\n'
              '(Spearman ρ across all samples, inspired by Lima-Mendez et al. 2015)',
              fontsize=12, fontweight='bold')

im = ax.imshow(rho_mat, cmap='RdBu_r', vmin=-1, vmax=1, aspect='auto')
cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
cb.set_label("Spearman ρ", fontsize=10)

ax.set_xticks(range(n))
ax.set_yticks(range(n))
ax.set_xticklabels(labels, rotation=45, ha='right', fontsize=9)
ax.set_yticklabels(labels, fontsize=9)

# Annotate cells with rho value + significance stars
for i in range(n):
    for j in range(n):
        r = rho_mat[i, j]
        if np.isnan(r):
            ax.text(j, i, 'n/a', ha='center', va='center', fontsize=7, color='gray')
            continue
        p   = p_mat[i, j]
        sig = '***' if p < 0.001 else '**' if p < 0.01 else '*' if p < 0.05 else ''
        txt_color = 'white' if abs(r) > 0.55 else 'black'
        cell_text = f"{r:.2f}\n{sig}" if sig else f"{r:.2f}"
        ax.text(j, i, cell_text, ha='center', va='center',
                fontsize=7.5, color=txt_color, fontweight='bold' if sig else 'normal')

# Draw dividing lines separating photosynthetic / chemosynthetic / heterotrophic groups
dividers = [3, 6, 10]   # after Cyanobacteriota, Prochlorococcus, Synechococcus | after sulfur | after ammonia
for d in dividers:
    ax.axhline(d - 0.5, color='black', lw=1.5)
    ax.axvline(d - 0.5, color='black', lw=1.5)

# Group labels — use axes-coordinate transform so labels don't expand figure bounds
# axes y: top=1.0, bottom=0.0; data y: top=0, bottom=n-1
group_labels = [('Photosynthetic', 0, 2), ('Sulfur\noxidizers', 3, 5),
                ('Ammonia/nitrite\noxidizers', 6, 9), ('Heterotrophic\nreference', 10, 12)]
for gname, gstart, gend in group_labels:
    data_mid = (gstart + gend) / 2.0
    axes_y   = 1.0 - (data_mid + 0.5) / n   # convert data row to axes fraction
    ax.text(-0.18, axes_y, gname, ha='right', va='center', fontsize=8,
            fontweight='bold', transform=ax.transAxes)

ax.set_title(f"n = {len(keep)} samples with salinity data", fontsize=9, pad=4)

plt.subplots_adjust(left=0.18)
out2 = os.path.join(BASE, 'gars_coupling_cooccurrence.png')
plt.savefig(out2, dpi=180, bbox_inches='tight')
plt.close()
print(f"Saved: {out2}")

# ── Summary ───────────────────────────────────────────────────────────────────
print("\n" + "="*65)
print("COUPLING SUMMARY")
print("="*65)
print(f"  Direct photo–chemo Spearman:          ρ={r_direct:+.3f}  {sig_direct}")
print(f"  Partial (salinity-controlled):         ρ={r_partial:+.3f}  {sig_partial}")
if not np.isnan(r_pair):
    print(f"  Paired stations (surf→deep):           ρ={r_pair:+.3f}  {sig_pair}")
print("\nKey co-occurrence values (Spearman ρ):")
for ph in ['Cyanobacteriota','Prochlorococcus','Synechococcus']:
    for ch in ['Nitrosopumilus','Nitrosomonas','Nitrospira','Sulfurimonas']:
        if ph in labels and ch in labels:
            i, j = labels.index(ph), labels.index(ch)
            r_val = rho_mat[i, j]
            p_val = p_mat[i, j]
            if np.isnan(r_val):
                print(f"  {ph:20s} vs {ch:16s}: n/a (taxon absent)")
            else:
                sig = '***' if p_val < 0.001 else '**' if p_val < 0.01 else '*' if p_val < 0.05 else 'ns'
                print(f'  {ph:20s} vs {ch:16s}: rho={r_val:+.3f} {sig}')
print('=' * 65)
print('Done.')
