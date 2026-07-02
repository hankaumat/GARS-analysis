#!/usr/bin/env python3
# GARS alpha/community/RAD/VMR + species–energy pipeline (robust)
# Save as: gars_alpha_beta_rad_vmr.py
import os, re, sys, argparse, warnings, logging
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist, squareform
from scipy.stats import mannwhitneyu, kruskal, linregress, spearmanr
warnings.filterwarnings("ignore")

# ---- optional deps ----
try:
    from skbio.stats.distance import permanova, DistanceMatrix
    SKBIO_OK = True
except Exception:
    SKBIO_OK = False

try:
    from sklearn.manifold import MDS
    from sklearn.linear_model import LinearRegression
    SKLEARN_OK = True
except Exception:
    SKLEARN_OK = False

# ---------------- logging ----------------
def setup_logging(outdir, verbose=False):
    os.makedirs(outdir, exist_ok=True)
    log_path = os.path.join(outdir, "run.log")
    root = logging.getLogger()
    root.handlers = []
    root.setLevel(logging.INFO)
    fh = logging.FileHandler(log_path, encoding="utf-8")
    ch = logging.StreamHandler(sys.stdout)
    fh.setLevel(logging.INFO); ch.setLevel(logging.INFO if verbose else logging.WARNING)
    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    fh.setFormatter(fmt); ch.setFormatter(fmt)
    root.addHandler(fh); root.addHandler(ch)
    logging.info("Logging to %s", log_path)

def head_report(name, df, n=5):
    logging.info("%s: shape=%s; head:\n%s", name, df.shape, df.head(n).to_string())

# ---------------- strata ----------------
def derive_stratum(meta, sal_col="Salinity", depth_col="Depth"):
    m = meta.copy()
    for c in (sal_col, depth_col):
        if c in m.columns: m[c] = pd.to_numeric(m[c], errors="coerce")
    def water_class(s):
        if pd.isna(s): return np.nan
        if s < 5: return "Freshwater"
        if s < 34: return "Plume"
        return "Oceanic"
    m["water_class"] = m[sal_col].apply(water_class) if sal_col in m.columns else np.nan
    m["is_shallow"] = m[depth_col].apply(lambda d: (pd.notna(d) and d <= 5)) if depth_col in m.columns else False
    def to_stratum(row):
        wc, sh = row.get("water_class"), row.get("is_shallow")
        if wc == "Oceanic" and sh is True: return "Oc_SS"
        if wc == "Oceanic" and sh is False: return "Oc_BS"
        if wc == "Plume" and sh is False: return "PL_BS"
        return "Other/NA"
    m["stratum"] = m.apply(to_stratum, axis=1)
    return m

# ---------------- alpha ----------------
def shannon(x):
    x = np.asarray(x, float); s = x.sum()
    if s <= 0: return 0.0
    p = x / s; p = p[p>0]
    return float(-(p*np.log(p)).sum())
def richness(x): return float((np.asarray(x)>0).sum())
def alpha_metrics(abund):
    return pd.DataFrame({"Shannon": abund.apply(shannon, axis=1),
                         "Richness": abund.apply(richness, axis=1)}, index=abund.index)
def group_tests(df_vals, meta, metric, group_col="stratum"):
    df = df_vals.join(meta.set_index("Metagenome id"), how="left")
    df = df[[metric, group_col]].dropna()
    out = []
    if df[group_col].nunique() >= 2:
        groups = [g[metric].values for _, g in df.groupby(group_col)]
        H, p = kruskal(*groups); out.append({"metric":metric,"test":"Kruskal(all)","H":H,"p":p})
        for a,b in [("Oc_SS","Oc_BS"),("Oc_SS","PL_BS"),("Oc_BS","PL_BS")]:
            A = df.loc[df[group_col]==a, metric].dropna()
            B = df.loc[df[group_col]==b, metric].dropna()
            if len(A)>2 and len(B)>2:
                U, p = mannwhitneyu(A,B, alternative="two-sided")
                out.append({"metric":metric,"test":f"MWU {a} vs {b}","U":U,"p":p,"nA":len(A),"nB":len(B)})
    return pd.DataFrame(out)

# ---------------- community ----------------
def bray_curtis(df): return squareform(pdist(df.values, metric="braycurtis"))

def run_nmds(dist_mat, samples, outdir):
    if not SKLEARN_OK:
        open(os.path.join(outdir,"nmds_note.txt"),"w",encoding="utf-8").write("scikit-learn not installed.\n")
        return None, None
    if dist_mat.size == 0 or np.isnan(dist_mat).any() or len(samples) < 3:
        open(os.path.join(outdir,"nmds_note.txt"),"w",encoding="utf-8").write("NMDS skipped: insufficient samples or NaNs.\n")
        return None, None
    mds = MDS(n_components=2, dissimilarity="precomputed", metric=False,
              random_state=42, max_iter=1000, n_init=8)
    coords = mds.fit_transform(dist_mat)
    if coords.shape[0] != len(samples):
        open(os.path.join(outdir,"nmds_note.txt"),"w",encoding="utf-8").write(
            f"NMDS skipped: coords rows {coords.shape[0]} != samples {len(samples)}.\n")
        return None, None
    return pd.DataFrame(coords, index=samples, columns=["NMDS1","NMDS2"]), mds.stress_

def run_permanova_labeled(bc_df, meta_df, outdir, perms=999):
    """Run PERMANOVA with safety checks for NaNs and asymmetry."""
    if not SKBIO_OK:
        open(os.path.join(outdir,"permanova_note.txt"),"w",encoding="utf-8").write("skbio not installed; skipped.\n")
        return None

    # drop any rows/cols that still have NaNs (defensive)
    bad = bc_df.index[bc_df.isna().any(axis=1)].tolist()
    if bad:
        logging.warning("PERMANOVA: dropping %d samples with NaNs in distance.", len(bad))
        bc_df = bc_df.drop(index=bad, columns=bad)

    # enforce symmetry & zero diagonal
    bc_df = (bc_df + bc_df.T) / 2.0
    np.fill_diagonal(bc_df.values, 0.0)

    ids = list(bc_df.index)
    if len(ids) < 3:
        open(os.path.join(outdir,"permanova_note.txt"),"w",encoding="utf-8").write("Too few samples after cleaning; skipped.\n")
        return None

    groups = meta_df.set_index("Metagenome id").loc[ids, "stratum"]
    if groups.isna().any() or groups.nunique() < 2:
        open(os.path.join(outdir,"permanova_note.txt"),"w",encoding="utf-8").write("Insufficient groups or NaNs; skipped.\n")
        return None

    # >>> KEY FIX: ensure C-contiguous float64 array for skbio <<<
    dist_array = np.ascontiguousarray(bc_df.to_numpy(dtype=np.float64))

    dm = DistanceMatrix(dist_array, ids=ids)
    res = permanova(dm, pd.DataFrame({"group": groups}, index=ids), column="group", permutations=perms)
    with open(os.path.join(outdir, "permanova.txt"), "w", encoding="utf-8") as f:
        f.write(str(res))
    return res

# ---------------- RAD ----------------
def rad_whittaker_slope(abund_row, top=100):
    x = np.sort(np.asarray(abund_row, float))[::-1]; x = x[x>0]
    if len(x) < 3: return np.nan
    x = x[:min(top, len(x))]
    ranks = np.arange(1, len(x)+1); y = np.log10(x)
    slope, *_ = linregress(ranks, y); return float(slope)
def rad_metrics(abund, top=100):
    return pd.DataFrame({"RAD_slope": abund.apply(rad_whittaker_slope, axis=1, top=top)}, index=abund.index)

# ---------------- taxa detection ----------------
def normalize_sid(series): return series.astype(str).str.strip()
def is_long_taxa(df):
    cols = set(c.lower() for c in df.columns)
    need_sid = any(k in cols for k in ["metagenome id","sample","sample_id","id"])
    has_tax = any(k in cols for k in ["taxon","family","genus","species"])
    has_val = any(k in cols for k in ["rel_abundance","norm_abundance","abundance","rel","norm","value"])
    return need_sid and has_tax and has_val

WIDE_TAXA_PATTERNS = [
    r"^ViralContig_top\d+_(norm|rel)$",
    r"^ViralHost_top\d+_(norm|rel)$",
    r".+(_abundance)$",
]
WIDE_TAXA_REGEX = re.compile("|".join(WIDE_TAXA_PATTERNS), re.I)

def build_abundance_from_long(df, prefer="rel"):
    cols = {c.lower(): c for c in df.columns}
    sid = cols.get("metagenome id") or cols.get("sample") or cols.get("sample_id") or cols.get("id") or list(df.columns)[0]
    tax = cols.get("taxon") or cols.get("family") or cols.get("genus") or cols.get("species")
    val = None
    if prefer.lower()=="rel":
        for k in ["rel_abundance","rel","relative_abundance","value"]:
            if k in cols: val = cols[k]; break
    if val is None:
        for k in ["norm_abundance","norm","abundance","value"]:
            if k in cols: val = cols[k]; break
    if tax is None or val is None: return pd.DataFrame()
    t = df[[sid, tax, val]].dropna()
    t[sid] = normalize_sid(t[sid])
    return t.pivot_table(index=sid, columns=tax, values=val, aggfunc="sum", fill_value=0.0)

def build_abundance_from_wide(df):
    sid = df.columns[0]
    t = df.copy(); t[sid] = normalize_sid(t[sid])
    keep = [c for c in t.columns if c != sid and WIDE_TAXA_REGEX.match(str(c))]
    if not keep:
        return pd.DataFrame()
    mat = t.set_index(sid)[keep].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    return mat.loc[:, (mat.sum(axis=0) > 0)]

def find_best_taxa_matrix(xlsx_path, prefer="rel"):
    xls = pd.ExcelFile(xlsx_path); logging.info("Scanning workbook for taxa sheets...")
    candidates = []
    for sheet in xls.sheet_names:
        df = pd.read_excel(xls, sheet_name=sheet)
        if len(df)==0: continue
        if is_long_taxa(df):
            mat = build_abundance_from_long(df, prefer=prefer)
            if mat.shape[0] > 0 and mat.shape[1] > 0:
                candidates.append(("long", sheet, mat))
        else:
            mat = build_abundance_from_wide(df)
            if mat.shape[0] > 0 and mat.shape[1] > 0:
                candidates.append(("wide", sheet, mat))
    if not candidates:
        logging.warning("No usable taxa sheet found.")
        return None, None, pd.DataFrame()
    best = max(candidates, key=lambda t: t[2].shape[0]*t[2].shape[1])
    kind, sheet, mat = best
    logging.info("Using taxa sheet '%s' detected as %s-format with shape=%s", sheet, kind, mat.shape)
    return kind, sheet, mat

# ---------------- IO ----------------
def read_metadata(xlsx_path):
    xls = pd.ExcelFile(xlsx_path)
    meta_sheet = "master_with_viral" if "master_with_viral" in xls.sheet_names else xls.sheet_names[0]
    meta = pd.read_excel(xls, sheet_name=meta_sheet)
    cm = {c.lower(): c for c in meta.columns}
    sid = cm.get("metagenome id") or cm.get("sample") or cm.get("sample_id") or cm.get("id") or meta.columns[0]
    meta = meta.rename(columns={sid: "Metagenome id"})
    meta["Metagenome id"] = normalize_sid(meta["Metagenome id"])
    logging.info("Using metadata sheet '%s' with %d rows.", meta_sheet, len(meta))
    return meta, meta_sheet

# ---------------- species–energy helpers ----------------
ENERGY_COLS_GUESSES = [
    "Chlorophyll (µg/L)", "Chlorophyll", "chl", "Chla",
    "Water temperature", "Temperature", "Temp",
    "DOC (mg.L)", "DOC", "Dissolved oxygen (mg/L)", "Dissolved oxygen"
]
def choose_energy_columns(meta):
    cols = []
    lower = {c.lower(): c for c in meta.columns}
    for g in ENERGY_COLS_GUESSES:
        if g.lower() in lower and lower[g.lower()] not in cols:
            cols.append(lower[g.lower()])
    return cols

def safe_spearman(x, y):
    m = x.notna() & y.notna()
    if m.sum() >= 10:
        r,p = spearmanr(x[m], y[m])
        return int(m.sum()), float(r), float(p)
    return int(m.sum()), np.nan, np.nan

# ---------------- main ----------------
def main():
    p = argparse.ArgumentParser("GARS alpha/community/RAD/VMR + species–energy (robust)")
    p.add_argument("--xlsx", required=True, help="Workbook path")
    p.add_argument("--out", default="gars_species_energy_results", help="Output directory")
    p.add_argument("--prefer", choices=["rel","norm"], default="rel")
    p.add_argument("--rad_top", type=int, default=100)
    p.add_argument("--permanova_perms", type=int, default=999)
    p.add_argument("--verbose", action="store_true")
    args = p.parse_args()

    setup_logging(args.out, args.verbose)
    meta, used_meta_sheet = read_metadata(args.xlsx)

    # De-duplicate metadata
    before = len(meta); meta = meta.drop_duplicates(subset=["Metagenome id"], keep="last").reset_index(drop=True)
    logging.info("Metadata deduped: %d -> %d rows.", before, len(meta))

    meta = derive_stratum(meta, sal_col="Salinity", depth_col="Depth")
    head_report("META+STRATUM", meta[["Metagenome id","Salinity","Depth","water_class","is_shallow","stratum"]])

    kind, taxa_sheet, abund_all = find_best_taxa_matrix(args.xlsx, prefer=args.prefer)
    if abund_all.empty:
        open(os.path.join(args.out,"SUMMARY.txt"),"w",encoding="utf-8").write(
            "No usable taxa table found. Provide a long-format sheet [Metagenome id, taxon, rel_abundance/norm_abundance]\n"
            "or ensure wide sheet columns match taxa regex (ViralContig_top#_{norm|rel}, ViralHost_top#_{norm|rel}, *_abundance).\n")
        logging.info("Done (no taxa).")
        return

    # Dedupe abundance (sum duplicates)
    if abund_all.index.has_duplicates:
        abund_all = abund_all.groupby(level=0).sum()

    # ALIGN
    common = sorted(set(abund_all.index).intersection(set(meta["Metagenome id"])))
    logging.info("Overlap: %d samples (abund=%d, meta=%d)", len(common), len(abund_all), meta['Metagenome id'].nunique())
    abund = abund_all.loc[common].copy()
    meta_use = meta.set_index("Metagenome id").loc[common].reset_index()

    # Drop all-zero taxa post-alignment
    abund = abund.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    nz_cols = abund.columns[(abund.sum(axis=0) > 0)]
    dropped = len(abund.columns) - len(nz_cols)
    if dropped: logging.info("Dropped %d all-zero taxa columns.", dropped)
    abund = abund[nz_cols]
    head_report("ABUND (aligned, filtered)", abund)

    # -------- Alpha --------
    alpha = alpha_metrics(abund); head_report("ALPHA", alpha)
    alpha_tests = pd.concat([
        group_tests(alpha, meta_use, "Shannon", group_col="stratum"),
        group_tests(alpha, meta_use, "Richness", group_col="stratum")
    ], ignore_index=True)
    alpha.to_csv(os.path.join(args.out, "alpha_metrics.csv"))
    alpha_tests.to_csv(os.path.join(args.out, "alpha_group_tests.csv"), index=False)

    # -------- Community (with zero-sum/NaN guards) --------
    rowsum = abund.sum(axis=1)
    if (rowsum == 0).any():
        dropped_samples = list(rowsum[rowsum == 0].index)
        logging.warning("Dropping %d zero-sum samples before Bray–Curtis: %s", len(dropped_samples), dropped_samples[:10])
    abund_nz = abund.loc[rowsum > 0].copy()
    abund_rel = abund_nz.div(abund_nz.sum(axis=1), axis=0)
    samples = list(abund_rel.index)

    if (abund_rel.shape[0] >= 3) and (abund_rel.shape[1] >= 2):
        bc = bray_curtis(abund_rel)
        bc_df = pd.DataFrame(bc, index=samples, columns=samples)
        # save labeled full matrix
        bc_df.to_csv(os.path.join(args.out, "braycurtis_matrix.tsv"), sep="\t", index=True, header=True)

        # subset to Oc_SS/Oc_BS/PL_BS
        keep = meta_use.loc[meta_use["stratum"].isin(["Oc_SS","Oc_BS","PL_BS"]), "Metagenome id"]
        keep = [s for s in samples if s in set(keep)]
        if len(keep) >= 3:
            bc_sub = bc_df.loc[keep, keep].copy()

            # drop any residual NaN rows/cols (defensive)
            nan_rows = bc_sub.index[bc_sub.isna().any(axis=1)]
            if len(nan_rows):
                logging.warning("Community: dropping %d samples with NaNs after subset.", len(nan_rows))
                bc_sub = bc_sub.drop(index=nan_rows, columns=nan_rows)

            # enforce symmetry & zero diagonal
            bc_sub = (bc_sub + bc_sub.T) / 2.0
            np.fill_diagonal(bc_sub.values, 0.0)

            # NMDS
            coords_df, stress = run_nmds(bc_sub.values, list(bc_sub.index), args.out)
            if coords_df is not None:
                coords_df = coords_df.reset_index().rename(columns={"index":"Metagenome id"})
                coords_df = coords_df.merge(meta_use, on="Metagenome id", how="left")
                coords_df.to_csv(os.path.join(args.out,"nmds_coords_with_meta.csv"), index=False)
                with open(os.path.join(args.out,"nmds_stress.txt"),"w",encoding="utf-8") as f:
                    f.write(f"stress\t{stress}\n")

            # PERMANOVA
            run_permanova_labeled(bc_sub, meta_use, args.out, perms=args.permanova_perms)
        else:
            open(os.path.join(args.out,"community_note.txt"),"w",encoding="utf-8").write(
                "Too few samples in Oc_SS/Oc_BS/PL_BS for NMDS/PERMANOVA.\n")
    else:
        open(os.path.join(args.out,"community_note.txt"),"w",encoding="utf-8").write(
            f"Community skipped (samples={abund_rel.shape[0]}, taxa={abund_rel.shape[1]} need ≥3 & ≥2).\n")

    # -------- RAD --------
    if abund_rel.shape[0] >= 3 and abund_rel.shape[1] >= 3:
        rad = rad_metrics(abund_rel, top=args.rad_top)
        rad.to_csv(os.path.join(args.out, "rad_metrics.csv"))
        df = rad.join(meta_use.set_index("Metagenome id"), how="left")[["RAD_slope","stratum"]].dropna()
        out=[]
        if df["stratum"].nunique() >= 2:
            groups = [g["RAD_slope"].values for _, g in df.groupby("stratum")]
            H, p = kruskal(*groups); out.append({"metric":"RAD_slope","test":"Kruskal(all)","H":H,"p":p})
            for a,b in [("Oc_SS","Oc_BS"),("Oc_SS","PL_BS"),("Oc_BS","PL_BS")]:
                A = df.loc[df["stratum"]==a, "RAD_slope"].dropna()
                B = df.loc[df["stratum"]==b, "RAD_slope"].dropna()
                if len(A)>2 and len(B)>2:
                    U, p = mannwhitneyu(A,B, alternative="two-sided")
                    out.append({"metric":"RAD_slope","test":f"MWU {a} vs {b}","U":U,"p":p,"nA":len(A),"nB":len(B)})
        pd.DataFrame(out).to_csv(os.path.join(args.out, "rad_group_tests.csv"), index=False)
    else:
        open(os.path.join(args.out,"rad_note.txt"),"w",encoding="utf-8").write(
            "RAD skipped (need ≥3 samples and ≥3 nonzero taxa).\n")

    # -------- VMR --------
    vm = meta_use.copy()
    if "Total Bacteria" in vm.columns and "Total Virus" in vm.columns:
        vm["Total Bacteria"] = pd.to_numeric(vm["Total Bacteria"], errors="coerce")
        vm["Total Virus"] = pd.to_numeric(vm["Total Virus"], errors="coerce")
        vm["VMR"] = vm["Total Virus"] / vm["Total Bacteria"]
        vm.to_csv(os.path.join(args.out, "vmr_by_sample.csv"), index=False)
        df = vm[["VMR","stratum"]].dropna(); out=[]
        if not df.empty and df["stratum"].nunique() >= 2:
            groups = [g["VMR"].values for _, g in df.groupby("stratum")]
            H, p = kruskal(*groups); out.append({"metric":"VMR","test":"Kruskal(all)","H":H,"p":p})
            for a,b in [("Oc_SS","Oc_BS"),("Oc_SS","PL_BS"),("Oc_BS","PL_BS")]:
                A = df.loc[df["stratum"]==a,"VMR"].dropna()
                B = df.loc[df["stratum"]==b,"VMR"].dropna()
                if len(A)>2 and len(B)>2:
                    U, p = mannwhitneyu(A,B, alternative="two-sided")
                    out.append({"metric":"VMR","test":f"MWU {a} vs {b}","U":U,"p":p,"nA":len(A),"nB":len(B)})
        pd.DataFrame(out).to_csv(os.path.join(args.out, "vmr_group_tests.csv"), index=False)
    else:
        open(os.path.join(args.out,"vmr_note.txt"),"w",encoding="utf-8").write(
            "No 'Total Bacteria'/'Total Virus' in metadata; VMR skipped.\n")

    # -------- Species–Energy correlations --------
    energy_cols = choose_energy_columns(meta_use)
    se_rows = []
    meta_all = meta_use.merge(alpha.reset_index().rename(columns={"index":"Metagenome id"}),
                              on="Metagenome id", how="left")
    # RAD may not exist if RAD skipped; handle gracefully
    rad_path = os.path.join(args.out, "rad_metrics.csv")
    if os.path.exists(rad_path):
        rad_df = pd.read_csv(rad_path)
        meta_all = meta_all.merge(rad_df.rename(columns={rad_df.columns[0]:"Metagenome id"}),
                                  on="Metagenome id", how="left")
    for metric in [c for c in ["Shannon","Richness","RAD_slope"] if c in meta_all.columns]:
        for e in energy_cols:
            n,r,p = safe_spearman(pd.to_numeric(meta_all[e], errors="coerce"),
                                  pd.to_numeric(meta_all[metric], errors="coerce"))
            se_rows.append({"metric":metric,"energy":e,"stratum":"ALL","n":n,"rho":r,"p":p})
            for s in ["Oc_SS","Oc_BS","PL_BS"]:
                sub = meta_all.loc[meta_all["stratum"]==s]
                n,r,p = safe_spearman(pd.to_numeric(sub[e], errors="coerce"),
                                      pd.to_numeric(sub[metric], errors="coerce"))
                se_rows.append({"metric":metric,"energy":e,"stratum":s,"n":n,"rho":r,"p":p})
    pd.DataFrame(se_rows).to_csv(os.path.join(args.out,"species_energy_correlations.csv"), index=False)

    # Envfit-like NMDS ~ energy (if NMDS ran)
    try:
        nmds_path = os.path.join(args.out, "nmds_coords_with_meta.csv")
        if os.path.exists(nmds_path) and SKLEARN_OK:
            coords_df = pd.read_csv(nmds_path)
            env_rows=[]
            if {"NMDS1","NMDS2"}.issubset(coords_df.columns):
                Y = coords_df[["NMDS1","NMDS2"]].values
                for col in energy_cols:
                    if col in coords_df.columns:
                        x = pd.to_numeric(coords_df[col], errors="coerce").values.reshape(-1,1)
                        m = ~np.isnan(x[:,0]) & ~np.isnan(Y).any(axis=1)
                        if m.sum() >= 10:
                            model = LinearRegression().fit(x[m], Y[m])
                            r2 = (model.score(x[m], Y[m][:,0]) + model.score(x[m], Y[m][:,1]))/2.0
                            env_rows.append({"energy":col, "n":int(m.sum()), "mean_R2":float(r2)})
            pd.DataFrame(env_rows).to_csv(os.path.join(args.out,"species_energy_envfit_like.csv"), index=False)
    except Exception as e:
        open(os.path.join(args.out,"species_energy_envfit_note.csv"),"w",encoding="utf-8").write(str(e)+"\n")

    # -------- Summary --------
    open(os.path.join(args.out, "SUMMARY.txt"), "w", encoding="utf-8").write(
        "Alpha: alpha_metrics.csv, alpha_group_tests.csv\n"
        "Community: braycurtis_matrix.tsv (labeled), nmds_coords_with_meta.csv (if available), permanova.txt (if available)\n"
        "RAD: rad_metrics.csv (if available), rad_group_tests.csv (if available)\n"
        "VMR: vmr_by_sample.csv (if available), vmr_group_tests.csv (if available)\n"
        "Species–Energy: species_energy_correlations.csv; species_energy_envfit_like.csv (if NMDS)\n"
        f"Metadata sheet used: {used_meta_sheet}\n"
        f"Taxa sheet used: {taxa_sheet if taxa_sheet else 'auto-detected'}\n")
    logging.info("Done. Outputs in: %s", Path(args.out).resolve())

if __name__ == "__main__":
    main()
