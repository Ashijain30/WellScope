# Phase 3: Model Development Report

**Project:** WellScope – Lifestyle & Mental Well-Being Analytics  
**Source Notebook:** [03_feature_engineering_and_modeling.ipynb](../notebooks/03_feature_engineering_and_modeling.ipynb)  
**Production Modules:** `src/` (`config.py`, `data_loader.py`, `feature_engineering.py`, `preprocessing.py`, `train.py`, `evaluate.py`, `predict.py`)  
**Saved Artifacts:** `artifacts/wellscope_track_a_model.joblib`, `artifacts/wellscope_track_b_benchmark.joblib`, `artifacts/model_metadata.json`

> **Ethical & Scope Disclaimer:** This predictive pipeline models statistical patterns in self-reported student survey responses for educational and analytical research only. It is **not** a clinical diagnostic system.

---

## 1. Problem Definition

Build a reproducible, leakage-free binary classification pipeline to predict whether a respondent reports `Depression = 1` from student lifestyle, academic pressure, financial stress, and demographic attributes. Because `Have you ever had suicidal thoughts ?` is a co-occurring mental-health symptom rather than an upstream lifestyle factor, we evaluate two controlled tracks on identical row splits:
- **Track A (Primary Model):** Excludes `Have you ever had suicidal thoughts ?` to study lifestyle, academic, and demographic predictive power.
- **Track B (Controlled Benchmark):** Includes `Have you ever had suicidal thoughts ?` strictly to quantify the predictive lift attributable to symptom co-occurrence.

---

## 2. Target Variable

- **Target Column:** `Depression` (`0` = No, `1` = Yes)
- **Full Dataset Balance (`n = 27,901`):** `1` = `16,336` (`58.55%`), `0` = `11,565` (`41.45%`), `1.41 : 1` ratio.
- **Primary Evaluation Priorities:** Because missing an at-risk student (**false negative**) is more consequential than a false positive in well-being analytics, models are evaluated primarily via **ROC-AUC**, **PR-AUC**, **Recall**, **F1-score**, and **train-vs-CV generalization gap** rather than accuracy alone.

---

## 3. Feature Selection Decisions

| Raw Column | Action | Rationale (Grounded in Phases 1 & 2) |
| :--- | :--- | :--- |
| `id` | **Excluded** | Arbitrary record key (`2–140,699`, `r = 0.0009` with target); prevents ID memorization. |
| `Work Pressure` | **Excluded** | Near-zero variance (`99.99%` zeros; only 3 non-zero rows). |
| `Job Satisfaction` | **Excluded** | Near-zero variance (`99.97%` zeros; only 8 non-zero rows). |
| `Profession` | **Excluded** | `99.89%` `'Student'`; remaining 31 rows spread across 13 sparse labels. All `27,901` rows are retained rather than deleting rows blindly. |
| `Have you ever had suicidal thoughts ?` | **Excluded in Track A / Included in Track B** | `79.05%` vs. `23.22%` depression rate indicates strong symptom/conceptual overlap rather than an upstream lifestyle cause. |
| `Age`, `Work/Study Hours`, `Academic Pressure`, `Study Satisfaction`, `Financial Stress` | **Retained** | Core numeric/ordinal predictors with significant Phase 2 associations. |
| `CGPA` | **Retained** | Retained despite weak linear correlation ($r = +0.022$) to allow non-linear/tree models to test interactions. |
| `Sleep Duration`, `Dietary Habits`, `Gender`, `Family History of Mental Illness`, `Degree`, `City` | **Retained (Transformed)** | Lifestyle, demographic, and context variables processed via ordered mapping, tier grouping, and rare-category pooling. |

---

## 4. Feature Engineering

Implemented inside the stateless Scikit-learn transformer `WellScopeFeatureEngineer` (`src/feature_engineering.py`):

1. **Zero-Sentinel Normalization:** Converted `0.0` in `Academic Pressure`, `Study Satisfaction`, and `CGPA` to `NaN` so training-fitted median imputation handles likely "N/A / unanswered" sentinels consistently alongside `Financial Stress` (`3` NaNs).
2. **Ordered Lifestyle Mapping:**
   - `Sleep Duration` → `sleep_hours_approx` (`<5h`: `4.0`, `5-6h`: `5.5`, `7-8h`: `7.5`, `>8h`: `8.5`, `'Others'`: `NaN`) and `is_short_sleep` (`1.0` if `< 5 hours`, `0.0` otherwise, `NaN` if `'Others'`).
   - `Dietary Habits` → `diet_quality_score` (`Unhealthy`: `0.0`, `Moderate`: `1.0`, `Healthy`: `2.0`, `'Others'`: `NaN`).
3. **Academic Tier Grouping:** Mapped `28` raw `Degree` strings into `degree_tier` (`Class 12`, `Undergraduate`, `Postgraduate`, `Doctorate`, `Other`) to reduce sparsity while keeping educational stage intact.
4. **Domain-Justified Interactions (Phase 2):**
   - `combined_stress_index = Academic Pressure + Financial Stress` (captures the additive escalation from `7.2%` to `95.4%` observed in Phase 2).
   - `pressure_satisfaction_gap = Academic Pressure - Study Satisfaction` (captures net academic strain without division-by-zero).
5. **Binary Flags:** Mapped `Family History of Mental Illness` (`family_history_flag`: `0/1`) and, in Track B only, `Have you ever had suicidal thoughts ?` (`suicidal_thoughts_flag`: `0/1`).

---

## 5. Preprocessing Methodology

Implemented inside `ColumnTransformer` (`src/preprocessing.py`), fitted **exclusively on training folds / training data**:
- **Numeric & Engineered Features (`12` in Track A, `13` in Track B):** `SimpleImputer(strategy="median")`, followed by `StandardScaler()` for `LogisticRegression` (not applied for tree/boosting models so natural split thresholds are preserved).
- **Nominal Categorical Features (`Gender`, `City`, `degree_tier`):** `SimpleImputer(strategy="most_frequent")` followed by `OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=20, sparse_output=False)`. Fitting `min_frequency=20` inside training folds automatically pools the `26` corrupted/singleton `City` entries into an infrequent bucket without test leakage (`50` total preprocessed features in Track A).

---

## 6. Dataset Splitting Strategy

Deterministic row-index stratified split (`random_state=42`) shared identically across Track A and Track B:
- **Train Split (`64%`):** `17,856` rows (`58.55%` positive) — used for 5-fold `StratifiedKFold` CV (`random_state=42`) and tuning.
- **Validation Split (`16%`):** `4,464` rows (`58.56%` positive) — used for cross-model comparison and final model selection.
- **Untouched Test Split (`20%`):** `5,581` rows (`58.56%` positive) — locked until final one-time evaluation.

---

## 7. Models Evaluated

Five model families were evaluated using identical splits and 5-fold CV:
1. **Logistic Regression** (interpretable L2-regularized linear baseline; `max_iter=1000`).
2. **Decision Tree Classifier** (depth-constrained tree baseline: `max_depth=6`, `min_samples_leaf=20`).
3. **Random Forest Classifier** (bagged ensemble baseline).
4. **HistGradientBoosting Classifier** (Scikit-learn histogram gradient boosting).
5. **XGBoost Classifier** (`xgboost 3.4.1`, regularized gradient-boosted trees).

---

## 8. Hyperparameter Tuning

Controlled `RandomizedSearchCV` (`n_iter=6` or full `C` grid size, `3-fold` inner `StratifiedKFold`, scoring=`roc_auc`, `random_state=42`) was executed strictly on the `17,856`-row training split for `LogisticRegression`, `RandomForest`, `HistGradientBoosting`, and `XGBoost`, followed by 5-fold CV scoring on the best estimators.

- **Track A Winning Hyperparameters (`LogisticRegression`):** `{'classifier__C': 0.05}`
- **Track B Winning Hyperparameters (`LogisticRegression`):** `{'classifier__C': 0.01}`

---

## 9. Evaluation Results

### Track A Baselines (5-Fold CV on Train + Validation Split)

| Model | Category | CV ROC-AUC | Train ROC-AUC | Val ROC-AUC | Val PR-AUC | Val Accuracy | Val Precision | Val Recall | Val F1 | Fit Time (s) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `LogisticRegression` | Baseline (Linear) | 0.8725 | 0.8743 | 0.8757 | 0.9045 | 0.7975 | 0.8132 | 0.8493 | 0.8308 | 0.5985 |
| `XGBoost` | Advanced (Boosting) | 0.8738 | 0.8905 | 0.8757 | 0.9045 | 0.7975 | 0.8087 | 0.8569 | 0.8321 | 2.7809 |
| `HistGradientBoosting` | Advanced (Boosting) | 0.8715 | 0.9001 | 0.8736 | 0.9026 | 0.7975 | 0.8091 | 0.8562 | 0.8320 | 4.0752 |
| `RandomForest` | Baseline (Ensemble) | 0.8683 | 0.9036 | 0.8725 | 0.9031 | 0.7961 | 0.8034 | 0.8630 | 0.8322 | 5.8730 |
| `DecisionTree` | Baseline (Tree) | 0.8473 | 0.8619 | 0.8502 | 0.8762 | 0.7778 | 0.7826 | 0.8592 | 0.8191 | 0.7638 |

### Track A Tuned Comparison (5-Fold CV + Validation)

| Model | CV ROC-AUC | Train ROC-AUC | Overfit Gap | Val ROC-AUC | Val PR-AUC | Val Accuracy | Val Precision | Val Recall | Val F1 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `XGBoost (Tuned)` | 0.8746 | 0.8834 | 0.0088 | **0.8770** | **0.9058** | **0.8002** | 0.8111 | 0.8588 | **0.8343** |
| **`LogisticRegression (Tuned)`** | 0.8727 | 0.8742 | **0.0015** | 0.8761 | 0.9049 | 0.7982 | **0.8136** | 0.8500 | 0.8314 |
| `HistGradientBoosting (Tuned)` | 0.8729 | 0.8847 | 0.0118 | 0.8750 | 0.9038 | 0.7948 | 0.8065 | 0.8546 | 0.8299 |
| `RandomForest (Tuned)` | 0.8684 | 0.9378 | 0.0694 | 0.8725 | 0.9034 | 0.7946 | 0.8023 | **0.8615** | 0.8308 |

### Untouched Test Set Results (`n = 5,581`): Track A vs. Track B

| Track & Selected Model | Accuracy | Precision | Recall | F1-score | ROC-AUC | PR-AUC | TN | FP | FN | TP |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Track A (`LogisticRegression`, `C=0.05`)** | **0.7936** | **0.8094** | **0.8470** | **0.8278** | **0.8665** | **0.8942** | 1,661 | 652 | 500 | 2,768 |
| **Track B (`LogisticRegression`, `C=0.01`)** | 0.8455 | 0.8570 | 0.8837 | 0.8701 | 0.9187 | 0.9373 | 1,831 | 482 | 380 | 2,888 |

---

## 10. Final Model Selection

**Selected Primary Model:** **Track A Tuned `LogisticRegression` (`C=0.05`)**, saved as a complete end-to-end Scikit-learn `Pipeline` in `artifacts/wellscope_track_a_model.joblib`.

**Why `LogisticRegression` was selected over `XGBoost` and `RandomForest`:**
1. **Virtually identical discrimination (`0.8761` vs. `0.8770` Val ROC-AUC):** Because Phase 2 found low inter-feature multicollinearity (`|r| <= 0.152`) and largely monotonic risk gradients across pressure, stress, sleep, diet, and age, tree ensembles add only `0.0009` validation ROC-AUC over regularized logistic regression.
2. **Smallest overfitting gap (`0.0015`):** `RandomForest (Tuned)` shows a large `0.0694` train-vs-CV gap (`0.9378` vs. `0.8684`), and `HistGradientBoosting` / `XGBoost` show `0.0088–0.0118` gaps, whereas `LogisticRegression` generalizes almost identically across Train (`0.8742`), CV (`0.8727`), Validation (`0.8761`), and Test (`0.8665`).
3. **Interpretability & Simplicity:** Direct log-odds coefficients make Phase 4 interpretation transparent without post-hoc black-box complexity, while keeping inference fast and lightweight (`7.2 KB` serialized pipeline).

*(Note: `XGBoost (Tuned)` remains a strong close runner-up with slightly higher validation recall `0.8588` vs. `0.8500` and could be revisited if threshold calibration or non-linear interactions become higher priority.)*

---

## 11. Limitations

- **Self-Reported Cross-Sectional Data:** Predictions reflect survey correlations (`58.55%` positive base rate), not clinical prevalence or causal risk.
- **False Negatives (`500` on Test):** At the default `0.50` probability threshold, Track A achieves `84.70%` recall (`500` false negatives out of `3,268` positives) and `80.94%` precision (`652` false positives).
- **Threshold Fixed at `0.50`:** Decision threshold tuning on the Validation set was deferred; lowering the threshold would reduce false negatives at the expense of more false positives.

---

## 12. Future Improvements

1. **Phase 4 Model Interpretation:** Inspect standardized coefficients, odds ratios, and concrete test-set prediction examples (`notebooks/04_model_interpretation.ipynb`).
2. **Threshold & Probability Calibration Analysis:** Evaluate calibration curves (Brier score, reliability diagram) and cost-sensitive decision thresholds on Validation.
3. **Engineering & Deployment (Later Phases):** Expose `src/predict.py` via FastAPI, add MLflow experiment logging, containerize with Docker, and automate `pytest` via GitHub Actions.
