# GARS Analysis | Computational Microbial and Viral Ecology

Research software for integrating environmental measurements, metagenomic taxonomic and functional profiles, and viral sequence recruitment across an aquatic ecosystem gradient.

This repository brings together Python-based data engineering, ecological statistics, machine learning, and scientific visualization developed in the context of Great Amazon Reef System (GARS) research.

## Technical overview

| Area | Implementation |
| --- | --- |
| Data integration | Harmonization of sample identifiers, environmental metadata, taxonomic and functional abundance tables; quality control and zone classification |
| Multivariate statistics | Bray–Curtis dissimilarity, principal coordinates analysis (PCoA), environmental vector fitting, permutation tests and multiple-testing correction |
| Community ecology | Shannon diversity, richness, rank-abundance metrics, nonparametric group comparisons and virus-to-microbe ratios |
| Viral bioinformatics | Host-associated viral recruitment, cyanobacterial and cyanophage abundance aggregation, functional marker scoring and normalization diagnostics |
| Statistical modeling | Rank correlations, partial correlations, LOWESS, standardized regression coefficients and exploratory breakpoint fitting |
| Machine learning | Random forest regression and permutation-based feature importance |
| Visualization | Matplotlib and seaborn for multi-panel scientific figures and diagnostic plots |

The focus is on computational workflows that connect heterogeneous biological datasets while keeping the interpretation of sequence-based proxies distinct from direct ecological measurements.

## Explore the code

| Workflow | Source | What to look for |
| --- | --- | --- |
| Sample harmonization | [Data processing](data_processing/) | Metadata integration, cleaning, zone assignment and summary tables |
| Multivariate community analysis | [Ordination and environmental fitting](manuscript_figures/fig2_pcoa_family_composition.py) | Distance matrices, PCoA implementation, permutation-based vector fitting and FDR |
| Host–virus associations | [Cyanobacteria and cyanophages](manuscript_figures/fig4_cyano_cyanophage_salinity.py) | Command-line inputs, host keyword filtering, abundance aggregation and statistical summaries |
| Viral functional proxies | [Lifestyle-marker analysis](manuscript_figures/fig5_lysis_lysogeny_salinity.py) | Column detection, marker-derived indicators, standardized models and visualization |
| Diversity and abundance | [Alpha/beta diversity and rank-abundance analysis](statistical_analyses/gars_alpha_beta_rad_vmr.py) | Abundance matrix parsing, diversity metrics, dissimilarity and optional PERMANOVA |
| Predictive modeling | [Random forest analysis](statistical_analyses/RF_gars.py) | Regression and feature importance |
| Viral data quality | [IMG/VR normalization diagnostics](supplementary_analyses/check_imgvr_norm_sanity.py) | Numerical and normalization checks |

## Repository layout

```text
.
├── data_processing/          # Metadata integration and preprocessing
├── manuscript_figures/       # Figure-generation scripts and shared styling
├── statistical_analyses/     # Ecological statistics and exploratory ML
├── supplementary_analyses/   # Supporting data-quality diagnostics
├── requirements.txt         # Baseline Python dependencies
└── LICENSE                  # Existing software license
```

Some analyses appear in more than one folder; the alpha/beta diversity script is currently duplicated. The code is organized by its original research role rather than packaged as an installable library.

## Getting started

Use an isolated Python 3.10+ environment. Python 3.10 is suggested because some scripts use modern type-union syntax; the exact compatible dependency set has not yet been frozen.

```bash
git clone https://github.com/hankaumat/GARS-analysis.git
cd GARS-analysis
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

For scripts reading Excel input, install `openpyxl`. The diversity workflow also optionally uses `scikit-bio` for PERMANOVA.

Several entry points expose command-line interfaces. Inspect their documented arguments before providing inputs:

```bash
python manuscript_figures/fig4_cyano_cyanophage_salinity.py --help
python manuscript_figures/fig5_lysis_lysogeny_salinity.py --help
python statistical_analyses/gars_alpha_beta_rad_vmr.py --help
python supplementary_analyses/check_imgvr_norm_sanity.py --help
```

Other scripts use project-specific input paths or assume a particular working directory. These require local configuration before execution. The repository does not currently contain a complete public input dataset or a verified end-to-end demonstration.

## Scientific and software scope

- Taxonomic abundance estimates, genomic recruitment and functional marker scores are different measurement proxies.
- Predicted host associations and lifestyle-related markers do not directly measure infection, lysis or mortality.
- Exploratory models and visualizations are not substitutes for validation on independent data.
- Analysis settings and ecological group definitions may differ between legacy scripts; check the relevant method and configuration before reusing them.

## Reproducibility status

**Research code archive; portability and validation in progress.** Source files are available for inspection. End-to-end reproduction has not been verified against a public dataset in this release. Dependency locking, synthetic examples, automated tests, and migration of hard-coded paths are outstanding.

Research datasets, reference databases and unpublished results are not supplied as part of this software documentation. Data access and manuscript citations should follow the authorized publication record.

## Author and license

Hannah K. Mattsson (Kaufmann) — computational microbial ecology, metagenomics and bioinformatics.

This work was developed within a collaborative research project. See the existing [MIT license](LICENSE) for software licensing terms. Third-party data and reference databases are subject to their own terms.
