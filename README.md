# GARS Analysis Code

Analysis code for:

**"Insights into the chemosynthetic and viral modulation across the Great Amazon Reef System"**

Kaufmann H, et al. *Microbiome* (2026, under review)

---

## Repository Structure

```
GARS_analysis_code/
├── data_processing/          # Input data preparation and zone classification
│   ├── build_GARS_unified_master_table.py   # Merge all environmental + omics data
│   ├── classify_zones.py                    # Assign samples to River/Plume/Ocean zones
│   ├── clean_master.py                      # QC and normalization of master table
│   └── table1_v2.py                         # Generate Table 1 zone-summary statistics
│
├── manuscript_figures/       # Publication figure scripts (Figures 1–5)
│   ├── style.py                             # Shared color palette and typography
│   ├── fig1_v2.py                           # Fig 1 – Gradient zone overview
│   ├── fig2_pcoa_family_composition.py      # Fig 2 – PCoA + viral family composition
│   ├── fig3_photo_chemo_scatter.py          # Fig 3 – Photosynthesis–chemosynthesis coupling
│   ├── fig4_cyano_cyanophage_salinity.py    # Fig 4 – Cyanobacteria/cyanophage salinity gradient
│   ├── fig5_lysis_lysogeny_salinity.py      # Fig 5 – Lysis–lysogeny transition (VMR)
│   └── gars_alpha_beta_rad_vmr.py          # Alpha/beta diversity + RAD + VMR panels
│
├── statistical_analyses/     # Core statistical tests and machine learning
│   ├── GARS_stats.ipynb                    # Main statistics notebook (Spearman, Kruskal–Wallis,
│   │                                       #   PCA, PERMANOVA, post-hoc tests)
│   ├── gars_alpha_beta_rad_vmr.py          # Species–energy relationships, RAD fitting, VMR
│   ├── gars_VMR_vs_salinity_continuous_FINAL3.py  # VMR–salinity regression (n=187)
│   └── RF_gars.py                          # Random Forest models (salinity, bacteria, virus)
│
└── supplementary_analyses/   # Supporting analyses referenced in supplementary material
    └── check_imgvr_norm_sanity.py          # IMG/VR abundance normalization sanity checks
```

---

## Data Availability

Raw metagenomic reads and assemblies are deposited in NCBI SRA/GenBank under BioProject **[ACCESSION]**.
Viral contigs are available in IMG/VR under submission **[ACCESSION]**.
Environmental metadata (MixS format) is provided in Supplementary Table S1.

The master data table required to run these scripts will be available upon publication.

---

## Dependencies

Python ≥ 3.9

Install all dependencies with:

```bash
pip install -r requirements.txt
```

---

## Usage

Scripts generally expect a `data/` directory containing the master environmental + omics table
(see `data_processing/build_GARS_unified_master_table.py` for the input format).

Run figure scripts from the repository root:

```bash
python manuscript_figures/fig3_photo_chemo_scatter.py
```

The Jupyter notebook can be opened with:

```bash
jupyter notebook statistical_analyses/GARS_stats.ipynb
```

---



## Contact

Hannah Kaufmann - hankaumat@gmail.com
Cristiane C. Thompson — thompsoncristiane@gmail.com
