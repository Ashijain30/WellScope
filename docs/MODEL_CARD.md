# Model Card — WellScope Track A (`v2.0.0`)

## 1. Model Details
- **Model Identifier:** `LogisticRegression` (`feature_mode="v2"`, `model_version="2.0.0"`)
- **Algorithm:** L2-regularized Logistic Regression (`solver="liblinear"`, `C=0.03`, `penalty="l2"`)
- **Pipeline Artifact:** `artifacts/wellscope_track_a_model.joblib` (`54` preprocessed features: `7` median-imputed standardized numeric inputs + `5` frequency-pooled one-hot categorical features `min_frequency=20`)
- **Calibration:** Uncalibrated (`calibration_method="none"`; natural log-likelihood probabilities already well calibrated: `Val ECE = 0.01444`, `Brier = 0.14020`, `Cal Slope = 1.0453`)
- **Decision Threshold:** `0.40` (`predicted_label = 1` when `P(Depression=1) >= 0.40`)

---

## 2. Intended Use & Out-of-Scope Boundaries
- **Intended Use:** Educational Data Science demonstration and exploratory student wellness check-in analytics showing statistical similarity to patterns in historical self-reported survey data, accompanied by exact local log-odds explanations.
- **Out-of-Scope Uses (Strictly Prohibited):**
  - Clinical depression diagnosis or psychological assessment.
  - Automated triage, medical treatment planning, or crisis intervention.
  - Causal claims ("feature X caused depression") or longitudinal outcome forecasting.
  - Inferring university-wide or national student mental health prevalence from app history.

---

## 3. Training & Evaluation Summary

| Evaluation Partition | Sample Size | ROC-AUC | PR-AUC | Accuracy | Balanced Acc. | Precision | Recall | F1-Score | Log Loss | Brier |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **5-Fold Train CV (`X_train`, default 0.50)** | `17,856` | `0.8734 ±0.0054` | `0.8997` | `0.8006` | `0.7905` | `0.8171` | `0.8495` | `0.8330` | `0.4373` | `0.1404` |
| **Development Validation (`X_val`, thr=`0.40`)** | `4,464` | `0.8759` | `0.9055` | `0.7912` | `0.7680` | `0.7765` | **`0.9036`** | **`0.8352`** | `0.4334` | `0.1402` |
| **Previously Inspected v1 Holdout (`thr=0.40`)** | `5,581` | `0.8673` | `0.8949` | `0.7898` | `0.7677` | `0.7781` | `0.8969` | `0.8333` | `0.4476` | `0.1438` |
| *Historical v1 Baseline (`v1`, `thr=0.50`)* | *5,581* | *0.8665* | *0.8942* | *0.7936* | *—* | *0.8094* | *0.8470* | *0.8278* | *—* | *—* |

---

## 4. Model Selection & Subgroup Caveats
- **Why `LogisticRegression` beat tree ensembles in production suitability:** Tuned `XGBoost` gained only `+0.00052` validation ROC-AUC (`0.87646` vs. `0.87594`) while exhibiting a `9×` larger Train–CV gap (`0.01242` vs. `0.00137`). Linear log-odds decomposition reconstructs `decision_function(x)` within `8.882e-16` across all `4,464` validation cases.
- **Error Patterns:** `FP` errors (`15.23%` val) typically show elevated academic/financial stress without self-reported depression; `FN` errors (`5.65%` val) lack high academic stress, indicating unmeasured non-academic contributors.
- **Subgroup Stability:** Validation ROC-AUC stays stable across `Gender` (`0.8738` Male / `0.8782` Female) and `Age` (`0.8638–0.8692`), while threshold precision drops for older low-prevalence subgroups (`30-34`: precision `0.6809` at fixed `0.40`) and sparse anomalies (`Class 12 & Age >= 25`, `n=60`: accuracy `71.7%`).
