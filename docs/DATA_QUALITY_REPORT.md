# Phase 1: Data Understanding & Quality Assessment Report

**Project:** WellScope – Lifestyle & Mental Well-Being Analytics  
**Source Notebook:** [01_data_understanding.ipynb](../notebooks/01_data_understanding.ipynb)  
**Target Dataset:** `data/raw/Student Depression Dataset.csv` *(read-only; unmodified)*

---

## 1. Dataset Overview & Integrity

| Property | Observed Value |
| :--- | :--- |
| **File Path** | `data/raw/Student Depression Dataset.csv` |
| **File Size** | `2,807,716` bytes |
| **SHA-256 Checksum** | `a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404` |
| **Dimensions** | `27,901` rows × `18` columns |
| **In-Memory Footprint** | `13.89 MB` (pandas `DataFrame`) |
| **Exact Duplicate Rows** | `0` |
| **Duplicate `id` Values** | `0` |
| **Feature+Target Duplicates (excluding `id`)** | `0` |
| **Feature-Only Duplicates (excluding `id`, `Depression`)** | `0` |

---

## 2. Data Dictionary & Schema Summary

| # | Column Name | Pandas Dtype | Semantic Type | Missing (`NaN`) | Unique (Non-Null) | Notes / Observed Range |
| :-: | :--- | :--- | :--- | :---: | :---: | :--- |
| 1 | `id` | `int64` | Identifier | 0 (0.00%) | 27,901 | `2` to `140,699` (non-contiguous) |
| 2 | `Gender` | `object` | Nominal (Binary) | 0 (0.00%) | 2 | `'Male'` (55.72%), `'Female'` (44.28%) |
| 3 | `Age` | `float64` | Discrete Numeric | 0 (0.00%) | 34 | `18.0` to `59.0` (whole numbers only) |
| 4 | `City` | `object` | Nominal (High-Card.) | 0 (0.00%) | 52 | 30 major cities + 22 rare/corrupted labels |
| 5 | `Profession` | `object` | Nominal | 0 (0.00%) | 14 | `'Student'` = 27,870 (99.89%); 31 others |
| 6 | `Academic Pressure` | `float64` | Ordinal / Discrete | 0 (0.00%) | 6 | `0.0` to `5.0` (whole numbers; 9 zeros) |
| 7 | `Work Pressure` | `float64` | Ordinal / Discrete | 0 (0.00%) | 3 | `0.0`, `2.0`, `5.0` (99.99% zeros) |
| 8 | `CGPA` | `float64` | Continuous Numeric | 0 (0.00%) | 332 | `0.00` to `10.00` (9 zeros) |
| 9 | `Study Satisfaction` | `float64` | Ordinal / Discrete | 0 (0.00%) | 6 | `0.0` to `5.0` (whole numbers; 10 zeros) |
| 10 | `Job Satisfaction` | `float64` | Ordinal / Discrete | 0 (0.00%) | 5 | `0.0` to `4.0` (whole numbers; 99.97% zeros) |
| 11 | `Sleep Duration` | `object` | Ordinal + `'Others'` | 0 (0.00%) | 5 | 4 duration brackets + `'Others'` (18) |
| 12 | `Dietary Habits` | `object` | Ordinal + `'Others'` | 0 (0.00%) | 4 | `'Unhealthy'`, `'Moderate'`, `'Healthy'` + `'Others'` (12) |
| 13 | `Degree` | `object` | Nominal / Academic Level | 0 (0.00%) | 28 | `'Class 12'` (21.79%), UG/PG/PhD, `'Others'` (35) |
| 14 | `Have you ever had suicidal thoughts ?` | `object` | Binary Categorical | 0 (0.00%) | 2 | `'Yes'` (63.28%), `'No'` (36.72%); space before `?` |
| 15 | `Work/Study Hours` | `float64` | Discrete Numeric | 0 (0.00%) | 13 | `0.0` to `12.0` (whole numbers; 1,700 zeros) |
| 16 | `Financial Stress` | `float64` | Ordinal / Discrete | **3 (0.0108%)** | 5 | `1.0` to `5.0` (whole numbers only) |
| 17 | `Family History of Mental Illness` | `object` | Binary Categorical | 0 (0.00%) | 2 | `'No'` (51.60%), `'Yes'` (48.40%) |
| 18 | `Depression` | `int64` | **Binary Target** | 0 (0.00%) | 2 | `1` (16,336 | 58.55%), `0` (11,565 | 41.45%) |

---

## 3. Numerical Descriptive Statistics

| Feature | Count | Mean | Std | Min | 25% | Median | 75% | Max | IQR | Skew | Zeros |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `id` | 27,901 | 70,442.15 | 40,641.18 | 2.0 | 35,039.0 | 70,684.0 | 105,818.0 | 140,699.0 | 70,779.0 | -0.005 | 0 |
| `Age` | 27,901 | 25.82 | 4.91 | 18.0 | 21.0 | 25.0 | 30.0 | 59.0 | 9.0 | 0.132 | 0 |
| `Academic Pressure` | 27,901 | 3.14 | 1.38 | 0.0 | 2.0 | 3.0 | 4.0 | 5.0 | 2.0 | -0.135 | 9 |
| `Work Pressure` | 27,901 | 0.00043 | 0.044 | 0.0 | 0.0 | 0.0 | 0.0 | 5.0 | 0.0 | 108.594 | 27,898 |
| `CGPA` | 27,901 | 7.66 | 1.47 | 0.0 | 6.29 | 7.77 | 8.92 | 10.0 | 2.63 | -0.113 | 9 |
| `Study Satisfaction` | 27,901 | 2.94 | 1.36 | 0.0 | 2.0 | 3.0 | 4.0 | 5.0 | 2.0 | 0.010 | 10 |
| `Job Satisfaction` | 27,901 | 0.00068 | 0.044 | 0.0 | 0.0 | 0.0 | 0.0 | 4.0 | 0.0 | 74.106 | 27,893 |
| `Work/Study Hours` | 27,901 | 7.16 | 3.71 | 0.0 | 4.0 | 8.0 | 10.0 | 12.0 | 6.0 | -0.455 | 1,700 |
| `Financial Stress` | 27,898 | 3.14 | 1.44 | 1.0 | 2.0 | 3.0 | 4.0 | 5.0 | 2.0 | -0.130 | 0 |
| `Depression` | 27,901 | 0.5855 | 0.4926 | 0.0 | 0.0 | 1.0 | 1.0 | 1.0 | 1.0 | -0.347 | 11,565 |

No negative values appear in any numeric column.

---

## 4. Target Variable Analysis

- **Target Column:** `Depression` (`0` = No, `1` = Yes)
- **Distribution:** `1` = `16,336` (`58.55%`), `0` = `11,565` (`41.45%`)
- **Imbalance Ratio:** `1.41 : 1` (mild imbalance; standard stratified splits and threshold/AUC metrics are appropriate without aggressive oversampling).
- **`id` Ordering Check:** Pearson correlation between `id` and `Depression` is `0.000923`, and target prevalence across `id` deciles (`D1`–`D10`) stays narrow (`57.31%` to `59.55%`), indicating no obvious batch/order target leakage in `id`.

---

## 5. Identified Data Quality Issues & Anomalies

### A. Explicit Missing Values
- **`Financial Stress`** has `3` `NaN` values (`0.0108%`, rows `4458`, `13596`, `19266`). No other column has explicit missing values.

### B. Near-Zero-Variance Columns
- **`Work Pressure`:** `27,898` zeros (`99.9892%`); only `3` non-zero values (`2.0`: 1 row, `5.0`: 2 rows).
- **`Job Satisfaction`:** `27,893` zeros (`99.9713%`); only `8` non-zero values (`1.0`–`4.0`).

### C. Zero-Value Sentinels in Academic Features
- **`14` rows total** contain `0.0` in `Academic Pressure` (`9` rows), `CGPA` (`9` rows), or `Study Satisfaction` (`10` rows).
- Notably, `6` of the `8` rows with `Work Pressure > 0` or `Job Satisfaction > 0` fall inside these `14` rows (suggesting `0.0` may act as a "not applicable / unanswered" placeholder rather than a true minimum rating, especially since `Financial Stress` starts at `1.0`).

### D. Corrupted / Rare `City` Labels
- `22` unique `City` values appear fewer than `10` times (`26` rows total).
- These include person names (`'Saanvi'`, `'Bhavna'`, `'Harsha'`, `'Kibara'`, `'Nandini'`, `'Nalini'`, `'Mihir'`, `'Rashi'`, `'Gaurav'`, `'Reyansh'`, `'Harsh'`, `'Vaanya'`, `'Mira'`), non-city tokens (`'City'`, `'3.0'`, `'M.Com'`, `'ME'`, `'M.Tech'`), shifted sleep/location text (`'Less than 5 Kalyan'`, `'Less Delhi'`), and apparent spelling variants (`'Khaziabad'`, `'Nalyan'`).
- No leading/trailing whitespace issues were detected in any string column.

### E. `Profession` Inconsistency
- `27,870` rows (`99.89%`) have `Profession == 'Student'`, while `31` rows (`0.11%`) list `13` non-student professions (`'Architect'`, `'Teacher'`, `'Digital Marketer'`, etc.).
- All `31` non-student rows still have `Work Pressure == 0.0` and `Job Satisfaction == 0.0` alongside non-zero `Academic Pressure` (mean `3.68`) and `Study Satisfaction` (mean `3.19`). Conversely, all `8` rows with `Work Pressure > 0` or `Job Satisfaction > 0` are labeled `Profession == 'Student'`.

### F. `'Others'` Categories in Ordinal Lifestyle Columns & `Degree`
- `Sleep Duration == 'Others'`: `18` rows (`0.0645%`).
- `Dietary Habits == 'Others'`: `12` rows (`0.0430%`).
- `Degree == 'Others'`: `35` rows (`0.1254%`).

### G. Age Extremes & `Class 12` Consistency
- `Age` ranges from `18.0` to `59.0`, with `49` rows `>= 35` and `19` rows `>= 40` (all labeled `Profession == 'Student'`).
- `Degree == 'Class 12'` accounts for `6,080` rows (`21.79%`): median age is `19.0` (IQR `18.0–20.0`), yet `Age` reaches `58.0`, and `6,073` of `6,080` rows carry a non-zero `CGPA`.

### H. Column Naming Quirks
- `'Have you ever had suicidal thoughts ?'` has a space before `?`.
- `'Work/Study Hours'` contains `/` and spaces; several other names contain spaces.

---

## 6. Data Leakage, Bias & Modeling Risks

1. **Conceptual / Symptom Overlap (`Have you ever had suicidal thoughts ?`):**
   - Overall `'Yes'` rate is `63.28%` (`17,656` rows).
   - Within `'Yes'`, `79.05%` (`13,957 / 17,656`) report `Depression == 1`; within `'No'`, `23.22%` (`2,379 / 10,245`) report `Depression == 1`.
   - Suicidal ideation is clinically/conceptually intertwined with depressive states rather than an upstream lifestyle cause. Including it uncritically in predictive models risks masking lifestyle and academic predictors behind symptom overlap.
2. **Identifier Exclusion (`id`):**
   - Although `id` is uncorrelated with `Depression` (`r = 0.000923`), it is an arbitrary record key (`2` to `140,699`) and must be excluded from modeling features. Note that `max(id) = 140,699` vs. `27,901` rows strongly suggests this dataset is a student-filtered subset of a larger ~140k survey (explaining the residual `Work Pressure` / `Job Satisfaction` columns and `31` non-student rows).
3. **Representativeness & Sampling Bias:**
   - The `58.55%` depression rate, `63.28%` suicidal-thought rate, and shifted `City` strings indicate self-selection, synthetic augmentation, or survey-collection artifacts. Results must **never** be framed as general population prevalence or clinical diagnostics.

---

## 7. Recommended Actions for Phase 2 & Phase 3

| Issue | Phase 2 (EDA & Stats) Action | Phase 3 (Preprocessing & Modeling) Action |
| :--- | :--- | :--- |
| **`id`** | Exclude from feature analysis. | Drop before modeling. |
| **`Financial Stress` (3 NaNs)** | Use pairwise complete cases (`n = 27,898`) and document sample size. | Impute inside CV pipeline (e.g., median) or evaluate dropping 3 rows. |
| **`Work Pressure` & `Job Satisfaction`** | Document as near-constant (`>99.97%` zero); omit from primary bivariate plots/tests. | Drop near-zero-variance columns in preprocessing. |
| **Zeros in `Academic Pressure`, `CGPA`, `Study Satisfaction` (14 rows)** | Keep visible in outlier/sentinel checks; test sensitivity with/without zeros if needed. | Decide whether `0.0` in `Academic Pressure`/`Study Satisfaction`/`CGPA` should be treated as missing + imputed or kept. |
| **Corrupted `City` labels (26 rows)** | Exclude corrupted singletons from city-level comparisons or group into `'Other'`. | Group rare/invalid `City` values (`< 10` or non-city strings) into `'Other'` or normalize verified typos; evaluate whether `City` adds signal. |
| **`Profession` (31 non-students)** | Keep aware when interpreting findings; check sensitivity if scoped to `'Student'`. | Group as `'Student'` vs `'Non-Student'` or filter explicitly to `'Student'` with documented justification. |
| **`'Others'` in `Sleep Duration` / `Dietary Habits`** | Separate `'Others'` from ordered categories during ordinal trend tests. | Encode carefully or treat `'Others'` as an explicit separate/unknown category. |
| **`Have you ever had suicidal thoughts ?`** | Analyze relationship transparently as a strong co-occurring indicator, not a causal driver. | Train and report models **both with and without** this feature (dual-track evaluation). |
| **Column names** | Use exact raw names when loading; label plots cleanly. | Normalize column names to `snake_case` inside `src/` preprocessing without modifying `data/raw/`. |
