import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.stats import kruskal, mannwhitneyu
import sys, warnings, re
warnings.filterwarnings('ignore')
sys.path.insert(0, '/sessions/funny-epic-allen/mnt/outputs')
from classify_zones import load_zone_lookup
from style import ZONE_COLORS, ZONES, TITLE_FS, LABEL_FS, TICK_FS, ANNOT_FS

MASTER = '/sessions/funny-epic-allen/mnt/GARS/master_table/GARS_master_CLEANED.xlsx'
PROXY  = '/sessions/funny-epic-allen/mnt/GARS/salinity_multi_proxy_outputs/master_multi_proxy_table.tsv'

lookup = load_zone_lookup(MASTER, PROXY)
master = pd.read_excel(MASTER)
proxy  = pd.read_csv(PROXY, sep='\t')

def fix_sci(v):
    if isinstance(v, str):
        v = re.sub(r'(\d+\.\d+)\.E\+(\d+)', r'\1E+\2', v)
        try: return float(v)
        except: return np.nan
    try: return float(v)
    except: return np.nan

for col in ['Total Virus','V1','V2','V3','Vírus']:
    master[col] = master[col].apply(fix_sci)

master['zone'] = master['Metagenome id'].astype(str).str.strip().map(lookup)
proxy2 = proxy.rename(columns={'sample':'Metagenome id'})
merged = master.merge(proxy2[['Metagenome id']], on='Metagenome id', how='left')
merged = merged[merged['zone'].isin(ZONES)].drop_duplicates('Metagenome id')

merged['Total Bacteria num'] = merged['Total Bacteria'].apply(fix_sci)
merged['VMR_calc'] = merged['Total Virus'] / merged['Total Bacteria num']

# 5 panels — IMGVR removed
metrics = [
    ('Total Virus', 'Total Virus', 'Viruses mL⁻¹'),
    ('V1',          'V1',          'V1 mL⁻¹'),
    ('V2',          'V2',          'V2 mL⁻¹'),
    ('V3',          'V3',          'V3 mL⁻¹'),
    ('VMR',         'VMR_calc',    'Virus:Bacteria ratio'),
]

def sig_stars(p):
    if p < 0.001: return '***'
    if p < 0.01:  return '**'
    if p < 0.05:  return '*'
    return 'ns'

# 2-row layout: top row 3 panels, bottom row 2 panels centred
fig = plt.figure(figsize=(14, 9))
positions = [
    (0.05, 0.54, 0.27, 0.38),   # A
    (0.37, 0.54, 0.27, 0.38),   # B
    (0.69, 0.54, 0.27, 0.38),   # C
    (0.21, 0.06, 0.27, 0.38),   # D
    (0.53, 0.06, 0.27, 0.38),   # E
]

np.random.seed(42)
for idx, ((left, bottom, width, height), (title, col, ylabel)) in enumerate(zip(positions, metrics)):
    ax = fig.add_axes([left, bottom, width, height])
    data_by_zone = {z: pd.to_numeric(merged.loc[merged['zone']==z, col], errors='coerce').dropna().values for z in ZONES}
    vdata = [data_by_zone[z] for z in ZONES]

    valid = [d for d in vdata if len(d) >= 2]
    if not valid:
        ax.set_visible(False); continue

    parts = ax.violinplot(vdata, positions=range(len(ZONES)), showmedians=True, showextrema=True)
    for i, (pc, z) in enumerate(zip(parts['bodies'], ZONES)):
        pc.set_facecolor(ZONE_COLORS[z]); pc.set_alpha(0.6)
    for key in ['cmedians','cmaxes','cmins','cbars']:
        if key in parts:
            parts[key].set_color('black')
            parts[key].set_linewidth(1.5 if key=='cmedians' else 0.8)

    for i, z in enumerate(ZONES):
        d = data_by_zone[z]
        jit = np.random.uniform(-0.12, 0.12, len(d))
        ax.scatter(i + jit, d, color=ZONE_COLORS[z], alpha=0.5, s=18, zorder=3)

    kw_p = kruskal(*[d for d in vdata if len(d)>=2])[1]

    ymax = max(d.max() for d in vdata if len(d)>0)
    step = ymax * 0.15
    y_ann = ymax + step * 0.3
    for a, b in [('Plume','Subplume'), ('Plume','Ocean'), ('Subplume','Ocean')]:
        da, db = data_by_zone[a], data_by_zone[b]
        if len(da)<2 or len(db)<2: continue
        _, p = mannwhitneyu(da, db, alternative='two-sided')
        s = sig_stars(p)
        if s == 'ns': continue
        ia, ib = ZONES.index(a), ZONES.index(b)
        ax.plot([ia, ib], [y_ann, y_ann], 'k-', lw=1)
        ax.text((ia+ib)/2, y_ann+step*0.1, s, ha='center', va='bottom', fontsize=ANNOT_FS)
        y_ann += step * 0.5

    ax.set_xticks(range(len(ZONES)))
    ax.set_xticklabels([f"{z}\n(n={len(data_by_zone[z])})" for z in ZONES], fontsize=TICK_FS)
    ax.set_ylabel(ylabel, fontsize=LABEL_FS)
    p_str = f'{kw_p:.2e}' if kw_p < 0.001 else f'{kw_p:.3f}'
    ax.set_title(f"({'ABCDE'[idx]}) {title}  (KW p={p_str})", fontsize=TITLE_FS)
    ax.spines[['top','right']].set_visible(False)

fig.suptitle('Viral community gradients — Amazon River plume water column (GARS)',
             fontsize=14, fontweight='bold', y=0.98)
plt.savefig('/sessions/funny-epic-allen/mnt/GARS/Fig1_virus_gradient_zones.png',
            dpi=180, bbox_inches='tight')
print("Fig1 saved")
