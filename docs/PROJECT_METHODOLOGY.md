# WellScope 2.0 — End-to-End Project Methodology

**Project:** WellScope — Explainable Student Well-Being Analytics (`v2.0.0`)  
**Dataset:** `data/raw/Student Depression Dataset.csv` (`27,901 × 18`, immutable, SHA-256 verified: `a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404`)

---

## 1. Scientific Governance & Evaluation Hygiene

| Partition | Rows | Share | Purpose in WellScope 2.0 |
|---|---:|---:|---|
| **Training (`X_train`)** | `17,856` | `64.0%` | `5-fold StratifiedKFold` CV (`feature_mode="v2"`, `RandomizedSearchCV`, calibration CV fitting) |
| **Development Validation (`X_val`)** | `4,464` | `16.0%` | Model selection confirmation, calibration comparison, threshold selection (`0.40`), error & subgroup evaluation, permutation importance |
| **Development Pool (`Train + Val`)** | **`22,320`** | **`80.0%`** | Sole dataset used for all WellScope 2.0 statistical testing, feature engineering, and modeling decisions |
| **Previously Inspected v1 Holdout (`X_test`)** | `5,581` | `20.0%` | Evaluated in WellScope v1 (`ROC-AUC 0.8665`). Strictly excluded from all WellScope 2.0 choices; queried once post-lock as a parity check (`ROC-AUC 0.8673`, `F1 0.8333` at `thr=0.40`) |

### Dual-Track Leakage Control
- `Have you ever had suicidal thoughts ?` exhibits strong symptom co-occurrence with `Depression` (`φ = 0.5454`, `79.00%` vs. `23.24%` on `Dev`).
- **Track A (`include_suicidal_thoughts=False`)** excludes suicidal ideation completely and serves as the sole production screening model, evaluating upstream lifestyle, academic pressure, financial stress, sleep, diet, and demographic patterns.
- **Track B (`include_suicidal_thoughts=True`)** was benchmarked only as a historical co-occurrence reference (`v1`).

---

## 2. Reproducible 10-Phase Workflow

1. **Phase 1 — Audit ([01_data_quality_audit.ipynb](../notebooks/01_data_quality_audit.ipynb)):** Verified SHA-256, `0` duplicate rows, `3` explicit `NaN`s, `14` zero-sentinel academic rows, rank-2 collinearity in v1 composites (`combined_stress_index`, `pressure_satisfaction_gap`), and `sleep_hours_approx` non-monotonicity.
2. **Phase 2 — Statistical Analysis ([02_advanced_eda.ipynb](../notebooks/02_advanced_eda.ipynb)):** Executed `14` BH-adjusted tests (`A1`–`A14`) on `22,320` dev rows, demonstrating Age confounding (`Degree_Tier` Simpson's reversal), non-linearity LRTs for `Sleep Duration` (`p_BH = 1.60e-16`) and `Work/Study Hours` (`p_BH = 3.22e-8`), and why interaction terms yield statistical significance (`A11 p_BH = 7.48e-7`) without practical CV lift (`delta_AUC = +0.00024`).
3. **Phase 3 — Feature Engineering & Selection ([03_feature_engineering.ipynb](../notebooks/03_feature_engineering.ipynb)):** Benchmarked `5` feature representations and `6` selection strategies inside CV pipelines; validated `feature_mode="v2"` (`54` full-rank columns, zero collinearity).
4. **Phase 4 — Model Benchmarking ([04_model_benchmarking.ipynb](../notebooks/04_model_benchmarking.ipynb)):** Evaluated `DummyClassifier`, `LogisticRegression`, `LinearSVM_Calibrated`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`, and `XGBoost` across 10 metrics; retained `LogisticRegression (L2, C=0.03)`.
5. **Phase 5 — Reliability & Subgroup Audit ([05_model_reliability.ipynb](../notebooks/05_model_reliability.ipynb)):** Compared Uncalibrated, Sigmoid, and Isotonic calibration; selected uncalibrated L2 (`ECE = 0.0144`, `Brier = 0.14020`); selected `decision_threshold = 0.40` (`Val F1 = 0.8352`, `Recall = 0.9036`); profiled `FP/FN` boundaries and subgroup Wilson CIs.
6. **Phase 6 — Explainability ([06_model_interpretability.ipynb](../notebooks/06_model_interpretability.ipynb)):** Derived regularized Wald 95% CIs, 20-repeat validation permutation importance, and verified `< 1e-15` exact closed-form log-odds local reconstruction across all `4,464` validation rows.
7. **Phase 7 — MLflow Tracking ([src/experiment_tracking.py](../src/experiment_tracking.py)):** Logged all 7 tuned models and the production candidate cleanly to local SQLite `mlruns/mlflow.db`.
8. **Phase 8 — Production Serving ([src/api.py](../src/api.py), `dashboard/`):** Served single-load v2 inference (`0.40` threshold, latency ms, `POST /explain`), unchanged PostgreSQL `prediction_history` persistence, and live + offline Plotly diagnostics.
9. **Phase 9 — Automated Verification (`tests/`):** Verified via `python -m pytest -v`, live PostgreSQL check, and live HTTP API/Streamlit probes.
10. **Phase 10 — Documentation & Governance:** Completed transparent model/data cards and reproducible user documentation.
