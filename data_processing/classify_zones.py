"""
Shared zone classification logic for GARS project.
Thresholds (confirmed 2026-06-02, revised 2026-06-02):
  Subplume : depth 20-500m AND sal < 35  (Amazon freshwater lens; >500m abyssal = Ocean)
  Ocean    : sal >= 30 (not subplume depth range)
  Plume    : sal < 30 (shallow) OR no salinity (B19-B44 shallow river mouth stations)

Manual overrides (2026-06-02, confirmed by Vanessa/Fabiano):
  Ocean : B21,B22,B24,B25,B30,B31,B34,B35,B37,B38,B43,B44
          (deep B19-B44 stations 90-420m, no salinity -> Ocean)
  Ocean : B49,B67,B75,B93 (sal=34.5, depth 1700-2250m -> abyssal)
  Ocean : NB1-FUNDO (sal~36.34 from co-located NB1 stations)
"""
import pandas as pd
import numpy as np

MANUAL_OVERRIDES = {
    'B21': 'Ocean', 'B22': 'Ocean', 'B24': 'Ocean', 'B25': 'Ocean',
    'B30': 'Ocean', 'B31': 'Ocean', 'B34': 'Ocean', 'B35': 'Ocean',
    'B37': 'Ocean', 'B38': 'Ocean', 'B43': 'Ocean', 'B44': 'Ocean',
    'B49': 'Ocean', 'B67': 'Ocean', 'B75': 'Ocean', 'B93': 'Ocean',
    'NB1-FUNDO': 'Ocean',
}

def load_zone_lookup(master_path, proxy_path):
    master = pd.read_excel(master_path)
    proxy  = pd.read_csv(proxy_path, sep='\t')
    master['sal_num']   = pd.to_numeric(master['Salinity'], errors='coerce')
    master['depth_num'] = pd.to_numeric(master['Depth'],    errors='coerce')
    proxy_sal = dict(zip(proxy['sample'].str.strip(), proxy['Salinity_val']))

    lookup = {}
    for _, row in master.iterrows():
        mid = str(row['Metagenome id']).strip()
        if mid in MANUAL_OVERRIDES:
            lookup[mid] = MANUAL_OVERRIDES[mid]
            continue
        sal   = row['sal_num']
        depth = row['depth_num']
        if pd.isna(sal):
            sal = proxy_sal.get(mid, np.nan)
        is_deep_name = any(k in mid.lower() for k in ['fund', 'fundo'])
        if pd.isna(depth) and is_deep_name:
            depth = 25.0
        lookup[mid] = classify_zone(sal, depth)

    # Always apply overrides for samples that may not be in master (e.g. NB1-FUNDO)
    for mid, zone in MANUAL_OVERRIDES.items():
        lookup[mid] = zone

    return lookup

def classify_zone(sal, depth):
    if pd.isna(sal):
        return 'Plume'
    sal   = float(sal)
    depth = float(depth) if not pd.isna(depth) else np.nan
    is_subplume_depth = (not pd.isna(depth)) and (20 < depth <= 500)
    if is_subplume_depth and sal < 35:
        return 'Subplume'
    if sal >= 30:
        return 'Ocean'
    return 'Plume'

def classify_ec_col(col, proxy_sal):
    c    = str(col).strip()
    base = c.split('_')[0].split('.')[0]
    if base in MANUAL_OVERRIDES:
        return MANUAL_OVERRIDES[base]
    is_deep_name = any(k in c.lower() for k in ['fund', 'fundo'])
    sal  = proxy_sal.get(base, proxy_sal.get(c, None))
    depth = 25.0 if is_deep_name else np.nan
    return classify_zone(sal, depth)

if __name__ == '__main__':
    from collections import Counter
    lookup = load_zone_lookup(
        '/sessions/funny-epic-allen/mnt/GARS/master_table/GARS_master_CLEANED.xlsx',
        '/sessions/funny-epic-allen/mnt/GARS/salinity_multi_proxy_outputs/master_multi_proxy_table.tsv'
    )
    print("Zone counts:", Counter(lookup.values()))
    for s in ['B21','B22','B49','B75','B93','B67','NB1-FUNDO','B46','B72','E8FUND1']:
        print("  %s: %s" % (s, lookup.get(s, 'NOT IN LOOKUP')))
