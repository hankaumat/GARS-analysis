#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
check_imgvr_norm_sanity.py

Sanity-check a huge merged IMGVR TSV containing:
  - raw_count_<sample> columns
  - norm_<sample> columns

Reports:
  - min/max across all norm values
  - counts of NaN/inf/negative
  - detection of scientific-notation extremes
  - per-sample sum behavior (to infer normalization type)
  - consistency: norm==0 when raw_count==0 (spot-check)
"""

import argparse
import math
import re
from collections import defaultdict

import numpy as np
import pandas as pd


SCI_PAT = re.compile(r"^[+-]?\d*\.?\d+(e[+-]?\d+)?$", re.IGNORECASE)

def is_extreme_sci(x: str, exp_thresh: int = 50) -> bool:
    """
    True if looks like scientific notation with absurd exponent magnitude.
    """
    if x is None:
        return False
    s = str(x).strip()
    if "e" not in s.lower():
        return False
    m = re.search(r"e([+-]?\d+)", s.lower())
    if not m:
        return False
    try:
        e = int(m.group(1))
        return abs(e) >= exp_thresh
    except Exception:
        return False

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tsv", required=True, help="Merged IMGVR TSV (very large OK)")
    ap.add_argument("--chunksize", type=int, default=20000)
    ap.add_argument("--exp_thresh", type=int, default=50, help="Flag scientific notation with |exponent| >= this")
    ap.add_argument("--spotcheck_rows", type=int, default=200000, help="How many rows to use for raw vs norm consistency checks")
    args = ap.parse_args()

    # Read header only
    with open(args.tsv, "r") as f:
        header = f.readline().rstrip("\n").split("\t")

    norm_cols = [c for c in header if c.startswith("norm_")]
    raw_cols  = [c for c in header if c.startswith("raw_count_")]

    print(f"Detected columns: norm={len(norm_cols)} raw_count={len(raw_cols)} total={len(header)}")
    if not norm_cols:
        raise SystemExit("No norm_* columns found.")
    if not raw_cols:
        print("WARNING: No raw_count_* columns found. Some checks will be skipped.")

    # Track global stats for norm values
    global_min = math.inf
    global_max = -math.inf
    n_total = 0
    n_nan = 0
    n_inf = 0
    n_neg = 0
    n_zero = 0

    # Track extreme scientific notation occurrences (string-level)
    extreme_sci_hits = 0
    extreme_sci_examples = []

    # Per-sample sums (accumulate)
    sample_sum = defaultdict(float)
    sample_nonzero = defaultdict(int)

    # Optional: spot-check consistency of raw==0 -> norm==0
    do_consistency = bool(raw_cols)
    consistency_checked = 0
    consistency_violations = 0
    consistency_examples = []

    # Chunked scan
    usecols = norm_cols + (raw_cols if do_consistency else [])
    reader = pd.read_csv(
        args.tsv,
        sep="\t",
        usecols=usecols,
        chunksize=args.chunksize,
        low_memory=True,
        dtype=str  # start as str to catch weird sci strings; convert per chunk
    )

    for chunk_i, chunk in enumerate(reader, start=1):
        # detect extreme sci BEFORE numeric coercion (string-based)
        # (this is fast enough in chunks; still, keep it light)
        for c in norm_cols:
            col = chunk[c].astype(str)
            hit_mask = col.map(lambda x: is_extreme_sci(x, exp_thresh=args.exp_thresh))
            hits = int(hit_mask.sum())
            if hits:
                extreme_sci_hits += hits
                if len(extreme_sci_examples) < 10:
                    # store up to 10 examples
                    ex_vals = col[hit_mask].head(10 - len(extreme_sci_examples)).tolist()
                    extreme_sci_examples.extend([(c, v) for v in ex_vals])

        # numeric conversion for norms
        norm_num = chunk[norm_cols].apply(pd.to_numeric, errors="coerce")

        # global stats
        arr = norm_num.to_numpy(dtype=float, copy=False)
        n_total += arr.size

        n_nan += int(np.isnan(arr).sum())
        n_inf += int(np.isinf(arr).sum())
        n_neg += int((arr < 0).sum())
        n_zero += int((arr == 0).sum())

        # min/max excluding nan/inf
        finite = arr[np.isfinite(arr)]
        if finite.size:
            global_min = min(global_min, float(np.min(finite)))
            global_max = max(global_max, float(np.max(finite)))

        # per-sample sums
        col_sums = norm_num.sum(axis=0, skipna=True)
        for c, s in col_sums.items():
            sample_sum[c] += float(s)

        # per-sample nonzero count (rough)
        nz = (norm_num > 0).sum(axis=0, skipna=True)
        for c, k in nz.items():
            sample_nonzero[c] += int(k)

        # raw==0 -> norm==0 spot-check
        if do_consistency and consistency_checked < args.spotcheck_rows:
            # align by sample name suffix
            # raw_count_<S> corresponds to norm_<S>
            raw_map = {}
            for rc in raw_cols:
                suffix = rc.replace("raw_count_", "", 1)
                nc = "norm_" + suffix
                if nc in norm_cols:
                    raw_map[rc] = nc

            # choose subset for speed
            raw_map_items = list(raw_map.items())[:min(20, len(raw_map))]  # check up to 20 samples quickly

            raw_num = chunk[[rc for rc, _ in raw_map_items]].apply(pd.to_numeric, errors="coerce").fillna(0)
            norm_sub = norm_num[[nc for _, nc in raw_map_items]].fillna(0)

            for (rc, nc) in raw_map_items:
                r = raw_num[rc].to_numpy()
                n = norm_sub[nc].to_numpy()
                mask = (r == 0) & (n > 0)
                v = int(mask.sum())
                if v:
                    consistency_violations += v
                    if len(consistency_examples) < 10:
                        # store a few example norm values
                        idxs = np.where(mask)[0][: (10 - len(consistency_examples))]
                        for ii in idxs:
                            consistency_examples.append((rc, nc, float(n[ii])))

            consistency_checked += len(chunk)

        if chunk_i % 10 == 0:
            print(f"Processed {chunk_i} chunks...")

    # Report
    print("\n=== GLOBAL NORM SUMMARY ===")
    print(f"Total norm cells scanned: {n_total:,}")
    print(f"Finite min: {global_min}")
    print(f"Finite max: {global_max}")
    print(f"NaN count: {n_nan:,}")
    print(f"Inf count: {n_inf:,}")
    print(f"Negative count: {n_neg:,}")
    print(f"Zero count: {n_zero:,}")

    print("\n=== SCIENTIFIC NOTATION EXTREMES ===")
    print(f"Extreme sci hits (|exp|>={args.exp_thresh}): {extreme_sci_hits:,}")
    if extreme_sci_examples:
        print("Examples (column, value):")
        for c, v in extreme_sci_examples:
            print(f"  {c}\t{v}")

    print("\n=== PER-SAMPLE SUM BEHAVIOR (NORM) ===")
    # show a few summary stats
    sums = np.array(list(sample_sum.values()), dtype=float)
    print(f"Samples counted: {len(sums)}")
    print(f"Sum min/median/max: {np.min(sums):.6g} / {np.median(sums):.6g} / {np.max(sums):.6g}")

    # print top 10 highest sums
    top = sorted(sample_sum.items(), key=lambda x: x[1], reverse=True)[:10]
    print("\nTop 10 sample sums:")
    for c, s in top:
        print(f"  {c}\t{s:.6g}\t(nonzero rows ~{sample_nonzero[c]})")

    # normalization inference (heuristic)
    med = float(np.median(sums))
    if 0.8 <= med <= 1.2:
        print("\nInference: norm_* behaves like RELATIVE ABUNDANCE (sums ~ 1).")
    elif 8e5 <= med <= 1.2e6:
        print("\nInference: norm_* behaves like CPM/TPM-style (sums ~ 1e6).")
    else:
        print("\nInference: norm_* does NOT have a fixed-sum normalization (could be RPKM/length-normalized or other).")

    if do_consistency:
        print("\n=== RAW vs NORM CONSISTENCY (spot-check) ===")
        print(f"Rows spot-checked: {min(consistency_checked, args.spotcheck_rows):,}")
        print(f"Violations where raw==0 but norm>0: {consistency_violations:,}")
        if consistency_examples:
            print("Examples (raw_col, norm_col, norm_value):")
            for rc, nc, nv in consistency_examples:
                print(f"  {rc}\t{nc}\t{nv}")

    print("\nDONE.")

if __name__ == "__main__":
    main()
