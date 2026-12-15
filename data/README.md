# Data Directory Guide

## Directory Structure

- `raw/` — Original, immutable source datasets.
- `processed/` — Cleaned, transformed, and feature-engineered outputs generated reproducibly by scripts or notebooks.

## Data Handling Rules

1. **Keep Raw Data Unchanged:** Never edit, overwrite, or resave files in `data/raw/` (including opening and saving in spreadsheet tools like Excel). All transformations must read from `data/raw/` and write outputs to `data/processed/`.
2. **Reproducible Processed Outputs:** Every file created in `data/processed/` should be reproducibly generated from `data/raw/` via version-controlled code or documented pipelines.
3. **Source & Attribution:** Document the dataset's origin, collection context, license, and known limitations before publishing or sharing results.
   - **Current Raw File:** `data/raw/Student Depression Dataset.csv` *(self-reported survey dataset; source URL, author/publisher, and license details to be recorded here once confirmed).*
4. **No Sensitive Data in Version Control:** Never commit personally identifiable information (PII), private credentials, or restricted/sensitive datasets to Git. Dataset tracking and versioning strategy (e.g., `.gitignore` rules, DVC, or external storage) will be decided separately as the project grows.
