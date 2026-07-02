# How to Push This Folder to GitHub

All the code files are ready. Follow these steps to create the GitHub repository.

---

## Step 1 — Create the GitHub repository

1. Go to https://github.com/new
2. Set **Repository name** to `GARS-analysis`
3. Set it to **Public** (required for Microbiome data availability)
4. Leave "Initialize this repository" **unchecked** (we already have files)
5. Click **Create repository**
6. Copy the URL — it will look like: `https://github.com/YOUR_USERNAME/GARS-analysis.git`

---

## Step 2 — Open a terminal and run these commands

Open **Git Bash** (or PowerShell / Terminal on Mac) and run:

```bash
# Navigate to this folder (adjust path if needed)
cd "C:\Users\frohw\Downloads\GARS\GARS_analysis_code"

# Delete the broken .git folder created by the setup tool
rmdir /s /q .git

# Initialize a fresh git repository
git init -b main

# Set your identity
git config user.email "vsalcido4027@sdsu.edu"
git config user.name "Vanessa Salcido"

# Stage all files
git add .

# Make the first commit
git commit -m "Initial commit: GARS manuscript analysis code"

# Connect to your GitHub repository (paste YOUR actual URL here)
git remote add origin https://github.com/YOUR_USERNAME/GARS-analysis.git

# Push
git push -u origin main
```

GitHub will ask for your username + password (or a personal access token if you have 2FA enabled).

---

## Step 3 — After pushing: get the URL for the manuscript

Once the repo is live, your code availability URL will be:

```
https://github.com/YOUR_USERNAME/GARS-analysis
```

Add this to the **Code availability** statement in your manuscript.

---

## If you have 2FA on GitHub

GitHub no longer accepts your password for git push — you need a **Personal Access Token (PAT)**:

1. Go to https://github.com/settings/tokens
2. Click **Generate new token (classic)**
3. Set expiration to 90 days, check the `repo` scope
4. Copy the token and use it as your password when git push asks

---

## What's in this repository

```
GARS_analysis_code/
├── README.md                        ← Description, citation, usage
├── requirements.txt                 ← pip install -r requirements.txt
├── LICENSE                          ← MIT License
├── data_processing/                 ← Zone classification, data cleaning, Table 1
├── manuscript_figures/              ← Scripts that produce Figures 1–5
├── statistical_analyses/            ← GARS_stats.ipynb, RF, VMR–salinity models
└── supplementary_analyses/          ← IMG/VR normalization checks
```
