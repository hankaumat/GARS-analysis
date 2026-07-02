"""
Clean GARS master table — removes confirmed erroneous duplicate rows.

CONFIRMED ERRORS (removed):
  E7FUND3–32  : 23 rows — same station (GARS 2024, 0.262017/-44.402033) copy-pasted
                Keep: E7FUND1 (sal=20.823) and E7FUND2 (sal=20.823) as original 2 measurements
  E4FUND11–24 : 14 rows — same station (GARS 2024, 0.247833/-45.767583) copy-pasted
  E4FUND9     : 1 row  — duplicate of E3FUND1 (same station, same TV value)
                Keep: E3FUND1 + E4FUND10 as 2 unique measurements from that station
  Duplicate Metagenome IDs (second occurrence): NB10-fundo-p, E7FUND1*, E7FUND2*,
    E7SUP1, E7SUP2, E7SUP3, E8FUND1, E8FUND2, E9FUND1, E9FUND2, E9SUP2
    (*second occurrence at sal=34.011 — different from original sal=20.823)

KEPT (flagged for Fabiano):
  B45-B70 / B71-B96 pairs — same physical stations, different metagenome libraries.
  Flow cytometry analyses should use unique (Date, Lat, Long, Depth) for these.
"""
import pandas as pd

MASTER_IN  = '/sessions/funny-epic-allen/mnt/GARS/master_table/GARS_master_with_viral_TOP100_withGC.xlsx'
MASTER_OUT = '/sessions/funny-epic-allen/mnt/GARS/master_table/GARS_master_CLEANED.xlsx'

master = pd.read_excel(MASTER_IN)
n_before = len(master)
print(f"Rows before cleaning: {n_before}")

# ── Step 1: Remove rows by Metagenome id (definitive copy-paste errors) ─────
remove_ids = [
    # E7FUND copies (keep E7FUND1 sal=20.823 and E7FUND2 sal=20.823 only → first 2 rows)
    'E7FUND3','E7FUND4','E7FUND5','E7FUND6','E7FUND7','E7FUND8',
    'E7FUND10','E7FUND11','E7FUND12','E7FUND13','E7FUND14','E7FUND15',
    'E7FUND16','E7FUND17','E7FUND18','E7FUND19','E7FUND20','E7FUND21',
    'E7FUND22','E7FUND23','E7FUND24','E7FUND25','E7FUND26','E7FUND27',
    'E7FUND28','E7FUND29','E7FUND30','E7FUND31','E7FUND32',
    # E4FUND copies (keep E3FUND1 and E4FUND10 only)
    'E4FUND9','E4FUND11','E4FUND12','E4FUND13','E4FUND14','E4FUND15',
    'E4FUND16','E4FUND17','E4FUND18','E4FUND19','E4FUND20','E4FUND21',
    'E4FUND22','E4FUND23','E4FUND24',
]

master = master[~master['Metagenome id'].astype(str).isin(remove_ids)]

# ── Step 2: Remove duplicate Metagenome IDs (keep first occurrence) ──────────
master = master.drop_duplicates(subset=['Metagenome id'], keep='first')

n_after = len(master)
print(f"Rows after cleaning: {n_after}")
print(f"Removed: {n_before - n_after} rows")

# ── Zone check ───────────────────────────────────────────────────────────────
import sys
sys.path.insert(0, '/sessions/funny-epic-allen/mnt/outputs')
from classify_zones import load_zone_lookup
PROXY = '/sessions/funny-epic-allen/mnt/GARS/salinity_multi_proxy_outputs/master_multi_proxy_table.tsv'
lookup = load_zone_lookup(MASTER_IN, PROXY)
master['zone'] = master['Metagenome id'].astype(str).str.strip().map(lookup)
from collections import Counter
print(f"\nZone counts after cleaning: {Counter(master['zone'])}")
print(f"\nSubplume samples:")
print(master[master['zone']=='Subplume'][['Metagenome id','Salinity','Depth','Total Virus']].to_string(index=False))

# ── Save ─────────────────────────────────────────────────────────────────────
master.drop(columns=['zone']).to_excel(MASTER_OUT, index=False)
print(f"\nSaved: {MASTER_OUT}")
