# WellScope 2.0 — Phase 1: Leakage & Validity Audit Report

> [!IMPORTANT]
> **Purpose:** Clearly classify every potential leakage, collinearity, evaluation-reuse, and causal-interpretation boundary in WellScope before running Phase 2 statistical EDA or Phase 3–4 modeling upgrades. All checks were executed strictly on the codebase and development partition (`22,320` rows) in [01_data_quality_audit.ipynb](../notebooks/01_data_quality_audit.ipynb).

---

## Summary Classification Matrix

| Issue / Artifact | Category | Severity | Present in Current Pipeline? | Phase 1 Status & Governance Decision |
|---|---|---|---|---|
| Row identifier `id` | **1. Actual Data Leakage** (if kept) | High if misused | **Mitigated** (dropped in `EXCLUDED_COMMON_COLUMNS`; dev `r = 0.003696`) | Keep excluded from all feature matrices. |
| Duplicate rows across splits | **1. Actual Data Leakage** | None | **Absent** (`0` exact duplicates; `0` feature-only duplicates) | Verified via full-dataset duplicate scan. |
| `Have you ever had suicidal thoughts ?` | **2. Potential Target-Related Information** | High (conceptual / co-occurrence) | **Separated by Track** (excluded in Track A; included only in Track B) | Keep Track A (`include_suicidal_thoughts=False`) as primary model; Track B remains an explicitly labeled secondary benchmark. |
| `combined_stress_index`, `pressure_satisfaction_gap`, `sleep_hours_approx` vs. `is_short_sleep` | **3. Feature Redundancy** | Moderate (interpretation & stability) | **Present** (`rank = 10` of `12` on complete rows; sleep `r = -0.8172`) | Documented; evaluate removal / categorical replacement via CV ablation in Phase 3. |
| `ColumnTransformer` scaling / imputation / rare-category thresholds | **4. Preprocessing Leakage** | Mitigated | **Leak-free in `src/preprocessing.py`** (verified `50` cols, unseen `City` safe) | Enforce sklearn `Pipeline` inside every CV fold in Phases 3–4. |
| Prior evaluation of `5,581`-row v1 test split | **4. Evaluation / Adaptive Reuse Leakage** | High if ignored | **Historical Fact** (v1 reported test metrics on those `5,581` rows) | Lock Phases 2–5 tuning/selection/calibration exclusively to the `22,320`-row dev pool via CV. |
| Concurrent self-report survey design | **5. Prediction-Objective Limitations** | Structural / Domain | **Inherent to dataset** | Never frame predictions as causal diagnoses or longitudinal incidence risk. |

---

## 1. Actual Data Leakage Audit

We evaluated whether any feature in `data/raw/Student Depression Dataset.csv` encodes post-outcome administrative labels, index ordering, or train/test overlap:

1. **Row ID (`id`):** On the `22,320`-row development pool, Pearson correlation between `id` and `Depression` is `r = 0.003696` (effectively zero), and `id` is strictly dropped by `prepare_track_inputs` via `EXCLUDED_COMMON_COLUMNS` alongside `Work Pressure`, `Job Satisfaction`, and `Profession`.
2. **Duplicate / Near-Duplicate Contamination:** Exact duplicate count across all `18` columns is `0`, and feature-only duplicate count (excluding `id` and `Depression`) is `0`. Therefore, identical respondent profiles cannot leak across train/val/test partitions.
3. **Near-Zero-Variance Administrative Columns:** `Work Pressure` (`27,898` zeros, `3` non-zeros) and `Job Satisfaction` (`27,893` zeros, `8` non-zeros) are dropped in `EXCLUDED_COMMON_COLUMNS`, preventing noisy artifacts on tiny counts of non-student/working respondents.
4. **Conclusion on Track A Predictors:** None of the `12` retained raw inputs (`Gender`, `Age`, `City`, `Academic Pressure`, `CGPA`, `Study Satisfaction`, `Sleep Duration`, `Dietary Habits`, `Degree`, `Work/Study Hours`, `Financial Stress`, `Family History of Mental Illness`) represent direct label/administrative leakage.

---

## 2. Potential Target-Related Information (`Have you ever had suicidal thoughts ?`)

On the `22,320`-row development pool, `Have you ever had suicidal thoughts ?` exhibits strong clinical co-occurrence with `Depression`:

- **Phi correlation (`φ`):** `0.5454`
- **Development-set Cross-Tabulation:**

| Suicidal Thoughts | `Depression = 0` | `Depression = 1` | Total (Dev) | `Depression = 1` Rate |
|---|---:|---:|---:|---:|
| `No` | `6,284` | `1,903` | `8,187` | **`23.24%`** |
| `Yes` | `2,968` | `11,165` | `14,133` | **`79.00%`** |
| **Total** | **`9,252`** | **`13,068`** | **`22,320`** | **`58.55%`** |

### Why This Is Target-Related Clinical Overlap Rather Than Ordinary Risk Prediction
- Suicidal ideation is itself a severe depressive symptom / DSM criterion rather than an upstream preventive risk factor.
- Including it inflates apparent discrimination (`v1 Track A ROC-AUC = 0.8665` vs. `v1 Track B ROC-AUC = 0.9187`) while masking modifiable lifestyle and academic factors (sleep, workload, academic pressure, financial stress), and creates poor clinical utility when a model is intended for **early student well-being screening**.
- **WellScope 2.0 Policy:** Track A (`include_suicidal_thoughts=False`) remains the **sole production and primary research model**. Track B may be retained strictly as a clearly labeled co-occurrence reference track, never conflated with early risk screening performance.

---

## 3. Feature Redundancy vs. Leakage

Feature redundancy is **not** data leakage (no target information is leaked), but it directly affects model stability and explainability:

1. **Exact Linear Combinations (`combined_stress_index`, `pressure_satisfaction_gap`):**
   - Verified `0.000000000000` max error against `Academic Pressure + Financial Stress` and `Academic Pressure - Study Satisfaction` on all complete training pairs.
   - `17,827 / 17,856` complete training rows (`99.84%`) have exact rank `10` across `12` columns (**rank deficiency = `2`**). Independent median imputation masks this numerically (`rank = 12`) solely on the `29` partial-NaN rows where one operand is missing.
2. **Sleep Encoding Overlap (`sleep_hours_approx`, `is_short_sleep`):**
   - Pearson correlation `r = -0.8172`, producing base-set `VIF = 3.0141` and `3.0127` respectively (compared to `VIF <= 1.0557` for all other `8` numeric features).
3. **Sleep Linearity Assumption:**
   - Non-monotonic jump from `5-6 hours` (`56.80%`) to `7-8 hours` (`59.67%`) causes numeric `sleep_hours_approx` to underfit relative to categorical dummy coding (`dev log-loss 0.675313` vs. `0.673636`).

All of these are **feature-representation issues**, not leakage, and will be tested via controlled CV ablation in Phase 3.

---

## 4. Preprocessing Leakage & Test-Set Exposure

### 4.1 Preprocessing Pipeline Verification
We audited `WellScopeFeatureEngineer` (`src/feature_engineering.py`) and `build_preprocessor` (`src/preprocessing.py`) directly in Cell 13 of [01_data_quality_audit.ipynb](../notebooks/01_data_quality_audit.ipynb):
- `WellScopeFeatureEngineer.fit()` learns zero data-dependent parameters; transforms depend strictly on deterministic constants (`ZERO_SENTINEL_COLUMNS`, ordinal dictionaries).
- `ColumnTransformer` fits medians (`SimpleImputer`), mean/std (`StandardScaler`), and category frequency thresholds (`OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20)`) exclusively inside `.fit(X_train)`.
- Probing `preprocessor.transform()` with an unseen `City` value produced `(1, 50)` outputs with `0` NaNs.
- **Requirement for Phases 3–4:** Wrap every feature transformer, scaler, imputer, feature selector, and calibrator inside scikit-learn `Pipeline` / `CalibratedClassifierCV` so transformations are re-fit inside every cross-validation fold.

### 4.2 Operational Evaluation Leakage: Prior v1 Test-Set Exposure
- **What happened in v1:** The `5,581`-row split (`20%`, `random_state=42`) was already evaluated to report final v1 metrics (`ROC-AUC = 0.8665`, `Recall = 0.8470`, `F1 = 0.8278`) and inspect errors/calibration in `03_feature_engineering_and_modeling.ipynb` and `04_model_interpretation.ipynb`.
- **Leakage risk:** Repeated model architecture changes, threshold tweaks, or feature selection guided by awareness of v1 test outcomes constitute **adaptive test-set reuse**.
- **Strict Mitigation:** WellScope 2.0 treats the **`22,320`-row development pool** as the complete workbench for Phases 2–5 (`StratifiedKFold` CV for feature selection, model comparison, hyperparameter tuning, calibration, and threshold optimization). The `5,581`-row partition will never guide design choices and will always be labeled as a previously exposed v1 benchmark split.

---

## 5. Limitations of the Dataset's Prediction Objective

1. **Cross-Sectional Survey (No Temporal Causality):** All predictors (`Sleep Duration`, `Dietary Habits`, `Academic Pressure`, `CGPA`, `Financial Stress`) were collected contemporaneously with `Depression`. Poor sleep or low study satisfaction may be **consequences or correlates** of current depression rather than antecedent causes.
2. **Self-Reported & Undocumented Construct Validity:** `Depression` (`0/1`) lacks an explicit clinical diagnostic standard (e.g., PHQ-9 threshold vs. self-reported item), and the dataset's high base rate (`58.55%` positive) indicates a non-representative or targeted survey sample rather than general university prevalence.
3. **Domain Anomalies & Survey Wordings:** `461` respondents (`1.65%`) report `Degree = Class 12` alongside `Age >= 25`, `49` respondents (`0.18%`) are `Age >= 35`, `31` respondents (`0.11%`) report non-student professions, and `1,700` (`6.09%`) report `Work/Study Hours = 0`.
4. **Operational Implication:** Model outputs from WellScope 2.0 must be framed strictly as **cross-sectional statistical well-being risk indicators for educational analytics**, **not** medical diagnoses, longitudinal onset forecasts, or causal intervention prescriptions.
