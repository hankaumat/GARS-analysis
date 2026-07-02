import pandas as pd, numpy as np
import sys, warnings, re
warnings.filterwarnings('ignore')
sys.path.insert(0, '/sessions/funny-epic-allen/mnt/outputs')
from classify_zones import load_zone_lookup, classify_ec_col
from style import ZONES

MASTER = '/sessions/funny-epic-allen/mnt/GARS/master_table/GARS_master_CLEANED.xlsx'
PROXY  = '/sessions/funny-epic-allen/mnt/GARS/salinity_multi_proxy_outputs/master_multi_proxy_table.tsv'
EC_CSV = '/sessions/funny-epic-allen/mnt/GARS/master_table/Comparison-EC_level3_13_10_23.csv'

lookup = load_zone_lookup(MASTER, PROXY)
master = pd.read_excel(MASTER)
proxy  = pd.read_csv(PROXY, sep='\t')
ec     = pd.read_csv(EC_CSV)

def fix_sci(v):
    if isinstance(v, str):
        v = re.sub(r'(\d+\.\d+)\.E\+(\d+)', r'\1E+\2', v)
        try: return float(v)
        except: return np.nan
    try: return float(v)
    except: return np.nan

master['zone'] = master['Metagenome id'].astype(str).str.strip().map(lookup)
master['Total Virus'] = master['Total Virus'].apply(fix_sci)
master['VMR_calc'] = master['Total Virus'] / master['Total Bacteria'].apply(fix_sci)
proxy['zone'] = proxy['sample'].str.strip().map(lookup)

proxy_sal = dict(zip(proxy['sample'].str.strip(), proxy['Salinity_val']))
func_col = '#Datasets'
sample_cols = [c for c in ec.columns if c != func_col]
col_zones = {c: classify_ec_col(c, proxy_sal) for c in sample_cols}

# Chemo subcategories
CHEMO_CATS = {
    'Sulfur cycling (EC 1.8)': '1.8',
    'Nitrogen cycling (EC 1.7)': '1.7',
    'Ammonia oxidation (EC 1.4)': '1.4',
    'CO₂ fixation (EC 6.4+4.1.1)': ['6.4','4.1.1'],
    'H₂ oxidation (EC 1.12)': '1.12',
    'Photosynthesis (EC 1.10)': '1.10',
}

def get_mask(df, prefix):
    if isinstance(prefix, list):
        return df[func_col].astype(str).apply(lambda f: any(f.startswith(p) for p in prefix))
    return df[func_col].astype(str).str.startswith(prefix)

def zone_ec_mean(mask, z):
    cols = [c for c in sample_cols if col_zones[c] == z]
    if not cols: return np.nan
    vals = ec[mask][cols].apply(pd.to_numeric, errors='coerce').sum(axis=0).mean()
    return vals

def fmt(val, decimals=2):
    if pd.isna(val): return '—'
    return f"{val:.{decimals}f}"

rows = []
for z in ZONES:
    zm = master[master['zone']==z].drop_duplicates('Metagenome id')
    zp = proxy[proxy['zone']==z]
    n = len(zm)
    
    row = {'Zone': z, 'n': n}
    row['Salinity (PSU)'] = fmt(zm['Salinity'].apply(pd.to_numeric,errors='coerce').mean(), 1)
    row['Depth mean (m)'] = fmt(zm['Depth'].apply(pd.to_numeric,errors='coerce').mean(), 1)
    row['Chlorophyll (µg/L)'] = fmt(zm['Chlorophyll (µg/L)'].apply(pd.to_numeric,errors='coerce').mean(), 2)
    row['DOC (mg/L)'] = fmt(zm['DOC (mg.L)'].apply(pd.to_numeric,errors='coerce').mean(), 2)
    row['δ¹³C (‰)'] = fmt(zm['δ13C (‰)'].apply(pd.to_numeric,errors='coerce').mean(), 2)
    row['δ¹⁵N (‰)'] = fmt(zm['δ15N (‰)'].apply(pd.to_numeric,errors='coerce').mean(), 2)
    row['Total Virus (mL⁻¹)'] = fmt(zm['Total Virus'].mean(), 0)
    row['VMR'] = fmt(zm['VMR_calc'].mean(), 1)
    row['Lysogeny score'] = fmt(zp['lys_score'].dropna().mean(), 6)
    row['Lysis score'] = fmt(zp['lyt_score'].dropna().mean(), 6)
    row['Temperate index'] = fmt(zp['temperate_index'].dropna().mean(), 4)
    
    for cat, pref in CHEMO_CATS.items():
        mask = get_mask(ec, pref)
        row[cat] = fmt(zone_ec_mean(mask, z), 1)
    
    rows.append(row)

df_out = pd.DataFrame(rows).set_index('Zone')
print(df_out.to_string())

# Save
df_out.to_csv('/sessions/funny-epic-allen/mnt/GARS/Table1_zone_summary.csv')
print("\nTable1 CSV saved")

# Read skill for xlsx
