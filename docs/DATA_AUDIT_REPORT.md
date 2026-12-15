# WellScope 2.0 — Phase 1: Comprehensive Data Audit Report

> [!IMPORTANT]
> **Scope & Preservation Notice:** This Phase 1 audit was produced strictly for inspection and experimental-governance readiness. No changes were made to `data/raw/Student Depression Dataset.csv`, v1 notebooks (`01`–`04`), `src/`, `artifacts/`, `dashboard/`, or `tests/`. All reproducible audit checks are implemented and executed with zero errors in [01_data_quality_audit.ipynb](../notebooks/01_data_quality_audit.ipynb).

---

## 1. Raw Dataset Integrity & Split Architecture

| Verification Check | Observed Value | Source |
|---|---|---|
| Raw file | `data/raw/Student Depression Dataset.csv` | [01_data_quality_audit.ipynb](../notebooks/01_data_quality_audit.ipynb) |
| Raw SHA-256 (before & after execution) | `a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404` | Verified unchanged |
| Dimensions | `27,901` rows × `18` columns (`17` candidate fields + `Depression`) | Cell 2 |
| Exact duplicate rows | `0` | Cell 4 |
| Feature-only duplicates (excl. `id`, `Depression`) | `0` | Cell 4 |
| Overall positive target rate (`Depression == 1`) | `58.55%` (`16,336` positive, `11,565` negative) | Cell 2 / Cell 4 |

### Deterministic Partition & Class Balance Verification (`make_stratified_splits`, `random_state=42`)

| Partition | Rows | Share of Total | `Depression == 1` Rate | WellScope 2.0 Governance Role |
|---|---:|---:|---:|---|
| Train (`X_train`) | `17,856` | `64.00%` | `58.55%` | Primary training folds inside CV / fitting |
| Validation (`X_val`) | `4,464` | `16.00%` | `58.56%` | Part of `22,320`-row Development Pool |
| **Development Pool (`Train + Val`)** | **`22,320`** | **`80.00%`** | **`58.55%`** | **Sole dataset for all WellScope 2.0 EDA, feature selection, tuning, calibration, and threshold choice** |
| Prior v1 Test Partition (`X_test`) | `5,581` | `20.00%` | `58.56%` | **Already evaluated in WellScope v1** — NOT untouched (see Section 2) |

Disjoint index checks confirm zero overlap: `train ∩ test = 0` and `val ∩ test = 0`.

---

## 2. Prior v1 Test-Set Exposure Disclosure

> [!WARNING]
> **The existing `5,581`-row test split (`20%`, `random_state=42`) is NOT an untouched holdout set.** It was already evaluated in WellScope v1 (`03_feature_engineering_and_modeling.ipynb`, `04_model_interpretation.ipynb`, and `docs/MODEL_DEVELOPMENT_REPORT.md` — where Track A `LogisticRegression(C=0.05)` reported `Test ROC-AUC = 0.8665`, `Recall = 0.8470`, `F1-score = 0.8278`, and Track B reported `Test ROC-AUC = 0.9187`).

**Binding Rule for WellScope 2.0 (Phases 2–6):**
1. Do **not** present the `5,581`-row partition as unseen or virgin out-of-sample data.
2. Perform **all** WellScope 2.0 exploratory hypothesis tests, feature-engineering/encoding ablations, feature selection, hyperparameter optimization, probability calibration, and threshold selection strictly inside the **`22,320`-row development pool** using cross-validation (e.g., `StratifiedKFold`) or nested cross-validation.
3. If the `5,581`-row partition is reported at final evaluation for v1-vs-v2 parity comparison, report **development cross-validation metrics alongside it** and explicitly disclose prior v1 exposure.

---

## 3. Full Schema Profile & Data Quality Findings

### 3.1 Column-by-Column Schema Audit (`27,901` rows)

| Column | Dtype | Whole Ints Only | Missing Count (%) | Unique | Zeros | Negatives | `'Others'` Tokens |
|---|---|---|---:|---:|---:|---:|---:|
| `id` | `int64` | `None` | `0` (`0.0000%`) | `27,901` | `0` | `0` | `0` |
| `Gender` | `object` | `None` | `0` (`0.0000%`) | `2` | `0` | `0` | `0` |
| `Age` | `float64` | `True` | `0` (`0.0000%`) | `34` | `0` | `0` | `0` |
| `City` | `object` | `None` | `0` (`0.0000%`) | `52` | `0` | `0` | `0` |
| `Profession` | `object` | `None` | `0` (`0.0000%`) | `14` | `0` | `0` | `0` |
| `Academic Pressure` | `float64` | `True` | `0` (`0.0000%`) | `6` | `9` | `0` | `0` |
| `Work Pressure` | `float64` | `True` | `0` (`0.0000%`) | `3` | `27,898` | `0` | `0` |
| `CGPA` | `float64` | `False` | `0` (`0.0000%`) | `332` | `9` | `0` | `0` |
| `Study Satisfaction` | `float64` | `True` | `0` (`0.0000%`) | `6` | `10` | `0` | `0` |
| `Job Satisfaction` | `float64` | `True` | `0` (`0.0000%`) | `5` | `27,893` | `0` | `0` |
| `Sleep Duration` | `object` | `None` | `0` (`0.0000%`) | `5` | `0` | `0` | `18` |
| `Dietary Habits` | `object` | `None` | `0` (`0.0000%`) | `4` | `0` | `0` | `12` |
| `Degree` | `object` | `None` | `0` (`0.0000%`) | `28` | `0` | `0` | `35` |
| `Have you ever had suicidal thoughts ?` | `object` | `None` | `0` (`0.0000%`) | `2` | `0` | `0` | `0` |
| `Work/Study Hours` | `float64` | `True` | `0` (`0.0000%`) | `13` | `1,700` | `0` | `0` |
| `Financial Stress` | `float64` | `True` | `3` (`0.0108%`) | `5` | `0` | `0` | `0` |
| `Family History of Mental Illness` | `object` | `None` | `0` (`0.0000%`) | `2` | `0` | `0` | `0` |
| `Depression` | `int64` | `None` | `0` (`0.0000%`) | `2` | `11,565` | `0` | `0` |

### 3.2 Quantified Anomalies & Quality Artifacts

| Anomaly | Affected Rows | Share of Dataset | Current Pipeline Treatment / Recommendation |
|---|---:|---:|---|
| Explicit `NaN` in `Financial Stress` | `3` | `0.0108%` | Median-imputed on training fold inside `ColumnTransformer`. |
| Zero sentinel (`0.0`) in `Academic Pressure` / `CGPA` / `Study Satisfaction` | `14` | `0.0502%` | Union across `Academic Pressure==0` (`9`), `CGPA==0` (`9`), `Study Satisfaction==0` (`10`); `WellScopeFeatureEngineer` replaces `0.0` with `NaN` prior to train-fold imputation. |
| Near-zero-variance `Work Pressure > 0` | `3` | `0.0108%` | Excluded via `EXCLUDED_COMMON_COLUMNS` (`27,898` zeros). |
| Near-zero-variance `Job Satisfaction > 0` | `8` | `0.0287%` | Excluded via `EXCLUDED_COMMON_COLUMNS` (`27,893` zeros). |
| Rare/corrupted `City` labels (`< 10` occurrences) | `26` | `0.0932%` | Collapsed into `OneHotEncoder(infrequent_if_exist, min_frequency=20)`. |
| Non-Student `Profession` rows | `31` | `0.1111%` | Excluded column; keep rows for population coverage, test sensitivity in Phase 5 error analysis. |
| `Sleep Duration == 'Others'` | `18` | `0.0645%` | Mapped to `NaN` in numeric features; keep explicit `'Others'` or missing indicator option for Phase 3 testing. |
| `Dietary Habits == 'Others'` | `12` | `0.0430%` | Mapped to `NaN` in `diet_quality_score`; median-imputed in `ColumnTransformer`. |
| `Degree == 'Others'` | `35` | `0.1254%` | Mapped to `NaN` in `degree_tier`; median-imputed in `ColumnTransformer`. |
| `Age >= 35` (mature students) | `49` | `0.1756%` | Valid but sparse tail; include in Phase 5 subgroup & error audit. |
| `Degree == 'Class 12'` with `Age >= 25` | `461` | `1.6523%` | Potential survey entry mismatch or highest-prior-completed degree wording ambiguity; flag for Phase 5 subgroup analysis (do not silently drop). |
| `Work/Study Hours == 0` | `1,700` | `6.0930%` | Legitimate possible zero-hour study day vs. non-response; inspect distribution in Phase 2 EDA (`02_advanced_eda.ipynb`). |

---

## 4. Feature Redundancy & Exact Collinearity Audit

`src/feature_engineering.py` currently creates two composite features:
- `combined_stress_index = Academic Pressure + Financial Stress`
- `pressure_satisfaction_gap = Academic Pressure - Study Satisfaction`

**Audit Verification on `X_train` (`17,856` rows):**
- Exact linear-identity residuals on all non-missing pairs:
  - `max |combined_stress_index - (Academic Pressure + Financial Stress)| = 0.000000000000`
  - `max |pressure_satisfaction_gap - (Academic Pressure - Study Satisfaction)| = 0.000000000000`
- **Rank Deficiency:** Across the `17,827` complete numeric training rows (`99.84%` of `17,856`), the `12`-column numeric design matrix has **numerical matrix rank = `10` (rank deficiency = `2`)**.
- **Independent Imputation Side Effect:** When median imputation runs independently per column afterward, the full `17,856`-row matrix appears to have numerical rank `12` **solely** because `29` partial-NaN training rows (`17,856 - 17,827`) break the exact algebraic equality (when one operand is `NaN`, the derived composite becomes `NaN` and is imputed to its own column median—`6.0` or `0.0`—independently of the non-missing operand).
- **Base Feature VIFs (after excluding both exact linear combinations):** Every base numeric feature has low collinearity except the two sleep-derived features:
  - `sleep_hours_approx`: `VIF = 3.0141` (`R² = 0.6682`)
  - `is_short_sleep`: `VIF = 3.0127` (`R² = 0.6681`, `r = -0.8172` with `sleep_hours_approx`)
  - All remaining `8` numeric/encoded features (`Academic Pressure`, `Financial Stress`, `Study Satisfaction`, `Work/Study Hours`, `diet_quality_score`, `Age`, `CGPA`, `family_history_flag`): **`VIF` between `1.0015` and `1.0557`**.

### Implications for Model Interpretation & Phase 3 Plan
- **Unidentifiable unregularized coefficients:** Without L2 shrinkage, linear/logistic coefficients on `{Academic Pressure, Financial Stress, Study Satisfaction, combined_stress_index, pressure_satisfaction_gap}` are mathematically non-unique (`infinite VIF`).
- **Interpretation dilution under L2 / trees / SHAP:** Ridge (`LogisticRegression`) splits linear effects arbitrarily across `Academic Pressure` and the two linear combinations, while tree models and permutation/SHAP importance dilute attribution across redundant correlated columns (`combined_stress_index` vs. constituents, and `sleep_hours_approx` vs. `is_short_sleep`).
- **Action:** Retained unchanged in Phase 1 per instructions. Run controlled cross-validated ablations in **Phase 3** comparing full features vs. base features without redundant exact linear sums (`combined_stress_index`, `pressure_satisfaction_gap`), checking both predictive performance and explainability stability.

---

## 5. Audit of `sleep_hours_approx` Linearity Assumption (Development Set)

`WellScopeFeatureEngineer` encodes `Sleep Duration` strings onto numeric midpoint approximations (`4.0`, `5.5`, `7.5`, `8.5`). On the `22,320` development records (excluding `'Others'`), empirical depression rates are **not strictly monotonic**:

| `Sleep Duration` | Mapped `hours_approx` | `n` (Dev) | `Depression == 1` | Depression Rate (%) | Empirical Log-Odds | Step Change vs. Prior Bin |
|---|---:|---:|---:|---:|---:|---:|
| `Less than 5 hours` | `4.0` | `6,646` | `4,277` | `64.35%` | `+0.5908` | — |
| `5-6 hours` | `5.5` | `4,963` | `2,819` | `56.80%` | `+0.2737` | `-7.55` pp |
| `7-8 hours` | `7.5` | `5,871` | `3,503` | `59.67%` | `+0.3916` | **`+2.87` pp (non-monotonic jump)** |
| `More than 8 hours` | `8.5` | `4,825` | `2,461` | `51.01%` | `+0.0402` | `-8.66` pp |

**Quantitative Evidence:**
- **Non-monotonicity:** Depression prevalence rises from `56.80%` (`5-6 hours`) to `59.67%` (`7-8 hours`) before dropping to `51.01%` (`More than 8 hours`), violating the linear-in-log-odds assumption of a single continuous slope on `sleep_hours_approx`.
- **Log-Loss Comparison (Development Set univariate fit):**
  - Linear `sleep_hours_approx`: `0.675313`
  - Saturated categorical dummy encoding of `Sleep Duration`: `0.673636` (`0.001677` lower log-loss)
- **Redundancy:** Coupled with `is_short_sleep` (`< 5 hours`, `r = -0.8172`), linear models already absorb partial non-linearity via the step at `< 5h`, yet `5-6h` vs. `7-8h` vs. `> 8h` still forces an ad-hoc slope across unequal/guessed spacing (`4.0 → 5.5 → 7.5 → 8.5`).

**Phase 3 Recommendation:** Evaluate replacing `sleep_hours_approx` (or testing alongside it in CV ablation on the `22,320` dev records) with **one-hot / categorical encoding of `Sleep Duration`** (retaining `'Others'` as an explicit category or missing flag), so models do not rely on an unjustified linear spacing assumption.

---

## 6. Phase 1 Audit Summary & Readiness for Phase 2

1. Dataset integrity (`27,901 × 18`, SHA-256 verified) and strict leakage-free `ColumnTransformer` preprocessing (`50` features, `0` NaNs on unseen categories) are confirmed.
2. Experimental governance is locked: **only the `22,320` development records** will be used in Phase 2 EDA/statistical testing, Phase 3 feature/encoding engineering, and Phase 4 model optimization/calibration/thresholding.
3. Three concrete modeling hypotheses are carried forward from Phase 1 into Phase 2 & Phase 3:
   - Whether `combined_stress_index` and `pressure_satisfaction_gap` help or merely dilute attribution.
   - Whether categorical `Sleep Duration` encoding outperforms `sleep_hours_approx` + `is_short_sleep` in cross-validated log-loss/Brier/ROC-AUC.
   - Whether non-student `Profession` (`31`), `Class 12` with `Age >= 25` (`461`), `Age >= 35` (`49`), and `Work/Study Hours == 0` (`1,700`) show distinct subgroup behaviors in error analysis.
