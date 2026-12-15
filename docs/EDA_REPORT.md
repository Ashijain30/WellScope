# Phase 2: Exploratory Data Analysis & Statistical Analysis Report

**Project:** WellScope – Lifestyle & Mental Well-Being Analytics  
**Source Notebook:** [02_exploratory_data_analysis.ipynb](../notebooks/02_exploratory_data_analysis.ipynb)  
**Prior Phase:** [Phase 1 Data Quality Report](DATA_QUALITY_REPORT.md)  
**Raw Dataset:** `data/raw/Student Depression Dataset.csv` *(read-only; unmodified)*

> **Analytical Disclaimer:** All patterns and statistical tests below describe **cross-sectional associations** in self-reported survey data. No finding establishes causality, and no result should be used for clinical diagnosis or medical decision-making.

---

## 1. Executive Summary

Exploratory and statistical analysis across `27,901` student records (`58.55%` reporting `Depression = 1`) shows that perceived academic and financial stressors exhibit the strongest relationships with self-reported depression status:

- **`Academic Pressure`** ($r_{\text{rb}} = +0.541$, $p_{\text{BH}} < 10^{-300}$, large effect) and **`Financial Stress`** ($r_{\text{rb}} = +0.416$, $p_{\text{BH}} < 10^{-300}$, medium effect) show steep monotonic increases in depression prevalence (`19.41%` to `86.09%` across `Academic Pressure` levels `1–5`; `31.87%` to `81.28%` across `Financial Stress` levels `1–5`).
- **`Age`** ($r_{\text{rb}} = -0.264$), **`Work/Study Hours`** ($r_{\text{rb}} = +0.234$), **`Dietary Habits`** (Cramér's $V = 0.208$), **`Study Satisfaction`** ($r_{\text{rb}} = -0.193$), and **`Sleep Duration`** ($V = 0.100$) demonstrate statistically significant small-to-borderline associations after Benjamini–Hochberg FDR correction.
- **`Gender`** shows no statistically significant association ($\chi^2 = 0.08$, $p_{\text{BH}} = 0.7737$, $V = 0.002$), and **`CGPA`** shows a statistically significant but practically negligible difference ($r_{\text{rb}} = +0.026$, Cohen's $d = +0.045$).
- **`Have you ever had suicidal thoughts ?`** exhibits strong co-occurrence (`79.05%` vs. `23.22%`), reinforcing Phase 1's recommendation to evaluate future predictive models **both with and without** this feature.

---

## 2. Dataset Overview

- **Dimensions:** `27,901` rows × `18` columns (`0` duplicate rows).
- **Target Variable (`Depression`):** `16,336` positive (`58.55%`), `11,565` negative (`41.45%`), `1.41 : 1` ratio.
- **Data Integrity Check:** Raw file size (`2,807,716` bytes) and SHA-256 checksum (`a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404`) verified unchanged at both notebook start and completion.

---

## 3. EDA Methodology

Guided by [DATA_QUALITY_REPORT.md](DATA_QUALITY_REPORT.md), minimal in-memory preparation was applied without altering `data/raw/`:

1. **Identifier & Near-Zero-Variance Exclusion:** `id` was excluded from feature comparisons; `Work Pressure` (`99.99%` zeros) and `Job Satisfaction` (`99.97%` zeros) were excluded from primary bivariate plots and correlation heatmaps.
2. **Pairwise Missingness:** `Financial Stress` (`3` explicit `NaN`s, `0.0108%`) was handled via pairwise complete cases (`n = 27,898`) in stress-specific analyses.
3. **Ordered vs. `'Others'` Categories:** `'Others'` in `Sleep Duration` (`18` rows) and `Dietary Habits` (`12` rows) were displayed separately in descriptive charts and excluded from ordered bracket hypothesis tests (`n = 27,883` and `n = 27,889`).
4. **Visualization Grouping:** The `22` rare/corrupted `City` labels (`< 10` rows, `26` total rows) were grouped into `Other / Rare (<10)` for clean plotting only.
5. **Statistical Testing Rigor:** All `12` hypothesis tests used $\alpha = 0.05$, checked test assumptions (non-normality/bounded discrete scales, Levene variance equality, expected contingency counts $\ge 5$), reported effect sizes, and applied **Benjamini–Hochberg FDR correction** (`scipy.stats.false_discovery_control`).

---

## 4. Univariate Findings

*Reference: [02_exploratory_data_analysis.ipynb — Section 3](../notebooks/02_exploratory_data_analysis.ipynb)*

### Numerical & Discrete-Ordinal Summary

| Feature | $n$ | Mean | SD | Median | IQR | Min – Max | Skewness |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Age` | 27,901 | 25.822 | 4.906 | 25.00 | 9.00 | 18.0 – 59.0 | +0.132 |
| `CGPA` | 27,901 | 7.656 | 1.471 | 7.77 | 2.63 | 0.0 – 10.0 | -0.113 |
| `Work/Study Hours` | 27,901 | 7.157 | 3.708 | 8.00 | 6.00 | 0.0 – 12.0 | -0.455 |
| `Academic Pressure` | 27,901 | 3.141 | 1.381 | 3.00 | 2.00 | 0.0 – 5.0 | -0.135 |
| `Study Satisfaction` | 27,901 | 2.944 | 1.361 | 3.00 | 2.00 | 0.0 – 5.0 | +0.010 |
| `Financial Stress` | 27,898 | 3.140 | 1.437 | 3.00 | 2.00 | 1.0 – 5.0 | -0.130 |

### Categorical Distribution Highlights
- **`Gender`:** Male `55.72%` (`15,547`), Female `44.28%` (`12,354`).
- **`Sleep Duration`:** `'Less than 5 hours'` `29.78%` (`8,310`), `'7-8 hours'` `26.33%` (`7,346`), `'5-6 hours'` `22.16%` (`6,183`), `'More than 8 hours'` `21.66%` (`6,044`), `'Others'` `0.06%` (`18`).
- **`Dietary Habits`:** `'Unhealthy'` `36.98%` (`10,317`), `'Moderate'` `35.56%` (`9,921`), `'Healthy'` `27.42%` (`7,651`), `'Others'` `0.04%` (`12`).
- **`Have you ever had suicidal thoughts ?`:** `'Yes'` `63.28%` (`17,656`), `'No'` `36.72%` (`10,245`).
- **`Family History of Mental Illness`:** `'No'` `51.60%` (`14,398`), `'Yes'` `48.40%` (`13,503`).
- **`Degree` & `City`:** `Class 12` is the largest degree group (`21.79%`, `6,080` rows) across `28` degrees; `City` spans `30` major cities (`1.65%–5.63%` each) plus `26` rare/corrupted entries (`0.09%`).

---

## 5. Bivariate Findings (with `Depression`)

*Reference: [02_exploratory_data_analysis.ipynb — Section 4](../notebooks/02_exploratory_data_analysis.ipynb)*

### Depression Rate Across Key Lifestyle & Academic Groups

- **`Academic Pressure` (levels 1 → 5):** `19.41%` (`n=4,801`) → `37.48%` (`n=4,178`) → `60.16%` (`n=7,462`) → `76.14%` (`n=5,155`) → `86.09%` (`n=6,296`). *(Level `0`: `44.44%`, `n=9`.)*
- **`Financial Stress` (levels 1 → 5):** `31.87%` (`n=5,121`) → `42.98%` (`n=5,061`) → `58.94%` (`n=5,226`) → `69.09%` (`n=5,775`) → `81.28%` (`n=6,715`).
- **`Dietary Habits`:** `'Unhealthy'` `70.73%` (`n=10,317`) > `'Moderate'` `56.02%` (`n=9,921`) > `'Healthy'` `45.39%` (`n=7,651`). *(Rare `'Others'`: `66.67%`, `n=12`.)*
- **`Sleep Duration`:** `'Less than 5 hours'` `64.51%` (`n=8,310`), `'7-8 hours'` `59.50%` (`n=7,346`), `'5-6 hours'` `56.88%` (`n=6,183`), `'More than 8 hours'` `50.93%` (`n=6,044`). *(Rare `'Others'`: `50.00%`, `n=18`.)*
- **`Study Satisfaction` (levels 1 → 5):** `70.76%` (`n=5,451`) → `64.54%` (`n=5,838`) → `57.60%` (`n=5,821`) → `51.33%` (`n=6,359`) → `47.22%` (`n=4,422`). *(Level `0`: `60.00%`, `n=10`.)*
- **`Work/Study Hours`:** Rises from `35.53%` at `0` hours (`n=1,700`) to `70.36%` at `10` hours (`n=4,234`), `67.77%` at `11` hours (`n=2,892`), and `68.38%` at `12` hours (`n=3,172`).
- **`Gender`:** Male `58.63%` vs. Female `58.45%`.
- **`Family History of Mental Illness`:** `'Yes'` `61.27%` vs. `'No'` `56.00%`.
- **`Have you ever had suicidal thoughts ?` (Co-occurrence):** `'Yes'` `79.05%` vs. `'No'` `23.22%`.

### Grouped Numerical Comparison (`No (0)` vs. `Yes (1)`)

- **`Age`:** `No (0)` mean `27.142` (median `28.00`, IQR `8.00`) vs. `Yes (1)` mean `24.888` (median `24.00`, IQR `7.00`).
- **`Work/Study Hours`:** `No (0)` mean `6.238` (median `6.00`, IQR `7.00`) vs. `Yes (1)` mean `7.808` (median `9.00`, IQR `5.00`).
- **`Academic Pressure`:** `No (0)` mean `2.362` (median `2.00`, IQR `2.00`) vs. `Yes (1)` mean `3.693` (median `4.00`, IQR `2.00`).
- **`Financial Stress`:** `No (0)` mean `2.519` (median `2.00`, IQR `3.00`) vs. `Yes (1)` mean `3.580` (median `4.00`, IQR `2.00`).
- **`Study Satisfaction`:** `No (0)` mean `3.216` (median `3.00`, IQR `2.00`) vs. `Yes (1)` mean `2.751` (median `3.00`, IQR `2.00`).
- **`CGPA`:** `No (0)` mean `7.617` (median `7.64`, IQR `2.68`) vs. `Yes (1)` mean `7.684` (median `7.85`, IQR `2.54`).

---

## 6. Multivariate Findings

*Reference: [02_exploratory_data_analysis.ipynb — Section 5](../notebooks/02_exploratory_data_analysis.ipynb)*

### Correlations with `Depression`
| Feature | Pearson $r$ | Spearman $\rho$ |
| :--- | :---: | :---: |
| `Academic Pressure` | +0.4748 | +0.4724 |
| `Financial Stress` | +0.3636 | +0.3628 |
| `Age` | -0.2264 | -0.2253 |
| `Work/Study Hours` | +0.2086 | +0.2007 |
| `Study Satisfaction` | -0.1680 | -0.1682 |
| `CGPA` | +0.0222 | +0.0218 |

Inter-feature linear correlations among all 6 numeric predictors are low ($\max |r| = 0.1517$ between `Academic Pressure` and `Financial Stress`), indicating minimal multicollinearity.

### Joint Factor Patterns (2D Heatmaps)
- **`Academic Pressure × Financial Stress`:** Depression rates span from `7.2%` (`Academic Pressure = 1`, `Financial Stress = 1`) up to `95.4%` (`Academic Pressure = 5`, `Financial Stress = 5`), indicating strong additive risk.
- **`Dietary Habits × Sleep Duration`:** Ranges from `36.8%` (`Healthy` + `More than 8 hours`) to `76.0%` (`Unhealthy` + `Less than 5 hours`).
- **`Gender × Academic Pressure`:** Male and female trajectories track closely at every pressure level, showing no notable interaction.

---

## 7. Hypothesis Testing Results ($\alpha = 0.05$, Benjamini–Hochberg Adjusted)

*Reference: [02_exploratory_data_analysis.ipynb — Section 6](../notebooks/02_exploratory_data_analysis.ipynb)*

| ID | Research Question | Test | $n$ | Statistic | Raw $p$ | BH Adj. $p$ | Effect Size | Magnitude | Reject $H_0$? |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **H1** | `Academic Pressure` differs by `Depression` | Mann–Whitney $U$ | 27,901 | $U=145{,}556{,}846$ | `0.000e+00` | `0.000e+00` | $r=+0.541$ ($d=+1.095$) | Large | Yes |
| **H2** | `Financial Stress` differs by `Depression` | Mann–Whitney $U$ | 27,898 | $U=133{,}754{,}330$ | `0.000e+00` | `0.000e+00` | $r=+0.416$ ($d=+0.792$) | Medium | Yes |
| **H3** | `Work/Study Hours` differ by `Depression` | Mann–Whitney $U$ | 27,901 | $U=116{,}578{,}577$ | `2.553e-246` | `6.128e-246` | $r=+0.234$ ($d=+0.433$) | Small | Yes |
| **H4** | `Study Satisfaction` differs by `Depression` | Mann–Whitney $U$ | 27,901 | $U=76{,}236{,}987$ | `1.362e-173` | `2.724e-173` | $r=-0.193$ ($d=-0.346$) | Small | Yes |
| **H5** | `Age` differs by `Depression` | Mann–Whitney $U$ | 27,901 | $U=69{,}568{,}326$ | `5.819e-310` | `2.328e-309` | $r=-0.264$ ($d=-0.472$) | Small | Yes |
| **H6** | `CGPA` differs by `Depression` | Mann–Whitney $U$ | 27,901 | $U=96{,}874{,}546$ | `0.0003` | `0.0003` | $r=+0.026$ ($d=+0.045$) | Negligible | Yes |
| **H7** | `Sleep Duration` (4 brackets) vs. `Depression` | Chi-square ($\text{dof}=3$) | 27,883 | $\chi^2=276.32$ | `1.327e-59` | `2.275e-59` | $V=0.100$ | Borderline Small | Yes |
| **H8** | `Dietary Habits` (3 levels) vs. `Depression` | Chi-square ($\text{dof}=2$) | 27,889 | $\chi^2=1202.28$ | `8.465e-262` | `2.540e-261` | $V=0.208$ | Small | Yes |
| **H9** | `Family History` vs. `Depression` | Chi-square ($\text{dof}=1$) | 27,901 | $\chi^2=79.43$ | `4.985e-19` | `6.647e-19` | $V=0.053$ | Negligible | Yes |
| **H10** | `Gender` vs. `Depression` | Chi-square ($\text{dof}=1$) | 27,901 | $\chi^2=0.08$ | `0.7737` | `0.7737` | $V=0.002$ | Negligible | **No** |
| **H11** | `Academic Pressure` across `Sleep Duration` | Kruskal–Wallis $H$ | 27,883 | $H=60.37$ | `4.908e-13` | `5.890e-13` | $\varepsilon^2=0.0021$ | Negligible | Yes |
| **H12** | `Work/Study Hours` vs. `Academic Pressure` | Spearman $\rho$ | 27,901 | $\rho=+0.0912$ | `1.358e-52` | `2.036e-52` | $\rho=+0.091$ | Negligible | Yes |

- **Assumption Checks:** All Chi-square tests comfortably satisfied expected cell count $\ge 5$ ($\min E_{ij} = 2{,}504.9$ to $5{,}597.0$). Levene's test rejected equal variances across all 6 continuous/ordinal comparisons ($p \le 1.96 \times 10^{-3}$), confirming the appropriateness of Mann–Whitney $U$ and Welch's $t$-test sensitivity checks (which agreed completely in direction and magnitude).
- **Practical Significance Note:** Because $n \approx 27{,}901$, very small effects (`CGPA`, `Family History`, `H11`, `H12`) reach statistical significance without offering meaningful individual separation.

---

## 8. Outlier Analysis

*Reference: [02_exploratory_data_analysis.ipynb — Section 7](../notebooks/02_exploratory_data_analysis.ipynb)*

| Feature | $Q_1$ | $Q_3$ | IQR | Lower Fence | Upper Fence | Low Outliers | High Outliers | Total Outlier % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Age` | 21.00 | 30.00 | 9.00 | 7.50 | 43.50 | 0 | **12** | 0.0430% |
| `CGPA` | 6.29 | 8.92 | 2.63 | 2.35 | 12.87 | **9** | 0 | 0.0323% |
| `Work/Study Hours` | 4.00 | 10.00 | 6.00 | -5.00 | 19.00 | 0 | 0 | 0.0000% |
| `Academic Pressure` | 2.00 | 4.00 | 2.00 | -1.00 | 7.00 | 0 | 0 | 0.0000% |
| `Study Satisfaction` | 2.00 | 4.00 | 2.00 | -1.00 | 7.00 | 0 | 0 | 0.0000% |
| `Financial Stress` | 2.00 | 4.00 | 2.00 | -1.00 | 7.00 | 0 | 0 | 0.0000% |

- **Valid Extremes (`Age > 43.5`):** `12` rows (`mean age = 50.58`, `16.67%` depression rate) represent plausible mature/continuing-education students and are retained.
- **Sentinel Candidates (`CGPA == 0.0` and `0` in `Academic Pressure`/`Study Satisfaction`):** `14` rows total (`0.050%`). Sensitivity comparison shows removing these `14` rows shifts the overall depression rate from `58.550%` to `58.554%`, and removing the `31` non-student rows shifts it to `58.515%`. All rows were preserved in EDA.

---

## 9. Key Insights

1. **Perceived Stress Dominates:** `Academic Pressure` and `Financial Stress` show the largest single and joint associations with self-reported depression status (`7.2%` at lowest joint stress vs. `95.4%` at highest joint stress).
2. **Younger Respondents Report Higher Rates:** Depression prevalence is higher among younger students (`median 24` vs. `28`; $r_{\text{rb}} = -0.264$).
3. **Lifestyle Habits Show Consistent Small Effects:** Poor dietary habits (`70.73%` vs. `45.39%`), longer daily work/study hours (`r = +0.234`), lower study satisfaction (`r = -0.193`), and sleeping `< 5 hours` (`64.51%` vs. `50.93%` for `> 8 hours`) all correlate with elevated depression rates.
4. **Academic Performance (`CGPA`) & `Gender` Are Weak Predictors Alone:** Neither raw `CGPA` nor `Gender` separates depressed from non-depressed respondents meaningfully.

---

## 10. Limitations

- **Cross-Sectional & Self-Reported:** Directionality cannot be inferred (e.g., depressive symptoms may reduce sleep/appetite or amplify perceived academic pressure, rather than vice versa).
- **Sampling & Data-Generation Artifacts:** The `58.55%` positive depression rate and `63.28%` suicidal-thought rate are substantially above typical general student cohorts, and Phase 1 identified `26` corrupted `City` entries plus `Class 12` records containing `CGPA` values and adult ages.
- **Residual Survey Columns:** `Work Pressure` and `Job Satisfaction` are >99.97% zero, offering virtually no information in this student subset.

---

## 11. Implications for Future ML Modelling (Phase 3+)

1. **Dual-Track Modeling for Symptom Leakage:** Train and evaluate models **without** `Have you ever had suicidal thoughts ?` (to measure true predictive power of lifestyle/academic/demographic features) alongside a comparison run **with** it.
2. **Feature Selection & Preprocessing:**
   - Drop `id`, `Work Pressure`, and `Job Satisfaction`.
   - Impute `Financial Stress` (`3` NaNs) inside cross-validation pipelines.
   - Decide explicitly on sentinel `0.0` values (`14` rows) and `31` non-student rows; group or drop corrupted/high-cardinality `City` singletons.
   - Encode `Sleep Duration` and `Dietary Habits` ordinally while handling `'Others'` cleanly.
3. **Model & Metric Choice:** Low inter-feature multicollinearity (`|r| <= 0.152`) suits linear baselines (`LogisticRegression`) well, while non-monotonic patterns (e.g., `7–8` vs. `5–6` hours sleep; `10` vs. `11–12` hours work/study) favor tree-based models (`RandomForest`, `XGBoost`) explained with SHAP. With a `58.55% / 41.45%` split, use stratified CV and evaluate ROC-AUC, PR-AUC, F1, and probability calibration.
