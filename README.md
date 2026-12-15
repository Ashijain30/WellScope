# WellScope — Explainable Student Well-Being Analytics (`v2.0.0`)

> **Responsible-Use Disclaimer:** WellScope is an educational Data Science & Machine Learning application exploring statistical associations and evaluating machine-learning models using cross-sectional, self-reported student survey data. It does **not** establish causality, predict future clinical outcomes, or provide medical diagnosis or treatment recommendations.

---

## 1. Project Overview

**WellScope 2.0** upgrades an end-to-end ML & Data Science platform that analyzes how student lifestyle, academic stress, financial strain, and demographic attributes associate with self-reported depression status (`27,901` survey records). Rather than serving an unvalidated black-box classifier, WellScope 2.0 enforces strict development-only data hygiene (`22,320` rows), eliminates feature collinearity and sleep-linearity artifacts discovered via hypothesis testing, benchmarks `7` model families, verifies probability calibration and decision thresholds, decomposes every prediction into **closed-form log-odds contributions (`< 1e-15` reconstruction error)**, logs experiments in local **MLflow**, and serves live inference via **FastAPI**, **PostgreSQL**, and **Streamlit**.

---

## 2. Problem Statement

1. Which lifestyle, academic, financial, and demographic indicators carry meaningful statistical and practical associations with self-reported depression **without relying on symptom-overlap leakage** (`Have you ever had suicidal thoughts ?`, $\phi = 0.5454$, excluded in Track A)?
2. Does replacing heuristic numeric encodings (`sleep_hours_approx`) and collinear composites with full-rank categorical encodings improve probabilistic calibration and coefficient interpretability?
3. Do gradient-boosted ensembles outperform regularized linear models enough to justify sacrificing exact closed-form explainability?

---

## 3. Dataset, Source & Audit Governance

- **Source:** Student Depression Survey Dataset (`data/raw/Student Depression Dataset.csv`, excluded from Git via `.gitignore`; `SHA-256: a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404`).
- **Dimensions & Class Balance:** `27,901` records × `18` columns (`0` duplicates), `58.55%` positive (`Depression = 1`, `16,336` vs. `11,565`).
- **Prior Test-Set Exposure Governance ([DATA_AUDIT_REPORT.md](docs/DATA_AUDIT_REPORT.md), [LEAKAGE_AUDIT_REPORT.md](docs/LEAKAGE_AUDIT_REPORT.md)):** Because the `5,581`-row (`20%`) test split was inspected in WellScope v1 (`ROC-AUC 0.8665`), **all WellScope 2.0 EDA, feature selection, tuning, calibration, and threshold choices were locked strictly inside the `22,320`-row development pool** (`17,856` Train CV + `4,464` Validation).

---

## 4. System & ML Architecture

```mermaid
flowchart LR
    A["Raw Survey CSV<br/>(27,901 × 18, Immutable)"] --> B["Stratified Dev Pool<br/>(17,856 Train / 4,464 Val)"]
    B --> C["Leakage-Free Pipeline<br/>WellScopeFeatureEngineer(v2)<br/>+ ColumnTransformer (54 cols)"]
    C --> D["Phase 4-6 Model Selection<br/>LogisticRegression (L2, C=0.03)<br/>thr=0.40, Uncalibrated"]
    D -.-> M["Local MLflow Tracking<br/>(mlruns/mlflow.db)"]
    D --> E["Frozen Production Artifact<br/>wellscope_track_a_model.joblib"]
    U["Student Client<br/>(Streamlit Dashboard)"] <-->|"HTTP JSON (/health, /predict, /explain, /predictions)"| F["FastAPI Service (v2.0.0)<br/>Single Startup Load + Log-Odds Explainer"]
    F --> E
    F <-->|"SQLAlchemy 2.0"| G["PostgreSQL Database<br/>(prediction_history)"]
```

---

## 5. Data Audit & Quality Highlights

Notebook: [01_data_quality_audit.ipynb](notebooks/01_data_quality_audit.ipynb) | Reports: [DATA_AUDIT_REPORT.md](docs/DATA_AUDIT_REPORT.md), [LEAKAGE_AUDIT_REPORT.md](docs/LEAKAGE_AUDIT_REPORT.md), [DATA_CARD.md](docs/DATA_CARD.md)

- **Missingness & Sentinels:** `3` explicit `NaN`s in `Financial Stress` (`0.0108%`); `14` zero-sentinel rows across `Academic Pressure`/`CGPA`/`Study Satisfaction` converted to `NaN` inside CV folds.
- **Collinearity Audit:** Verified v1 `combined_stress_index` and `pressure_satisfaction_gap` are exact linear combinations (`max residual = 0.0`), causing rank deficiency `2` (`rank = 10` across `12` columns on `17,827` complete training rows).
- **Sleep Linearity Audit:** Observed a non-monotonic jump from `5-6 hours` (`56.80%`) to `7-8 hours` (`59.67%`), causing continuous `sleep_hours_approx` to underfit (`dev log-loss 0.675313` vs. categorical `0.673636`).

---

## 6. Statistical Analysis (`Dev Pool, n = 22,320`)

Notebook: [02_advanced_eda.ipynb](notebooks/02_advanced_eda.ipynb) | Reports: [STATISTICAL_ANALYSIS_REPORT.md](docs/STATISTICAL_ANALYSIS_REPORT.md) *(building on [EDA_REPORT.md](docs/EDA_REPORT.md))*

- **14 Confirmatory Hypothesis Tests (`A1`–`A14`, Benjamini–Hochberg FDR corrected):**
  - Nested LRTs rejected linear encodings for `Sleep Duration` (`A6`: `LR = 74.81`, $p_{\text{BH}} = 1.60 \times 10^{-16}$) and `Work/Study Hours` (`A8`: `LR = 58.40`, $p_{\text{BH}} = 3.22 \times 10^{-8}$, $\Delta\text{AUC} = +0.00360$).
  - **Age Confounding & Degree Reversal:** Crude `Class 12` prevalence (`70.84%`, 95% CI `[69.54%, 72.11%]`) exceeds `Postgraduate` (`53.59%`) due to age confounding (`Age` adjusted `OR = 0.558` per `+5` yrs); conditioning on `Age` flips university degrees positive (`OR = 1.234–1.328` vs. `Class 12`).
  - **Statistical vs. Practical Significance:** Interaction `Academic Pressure × Study Satisfaction` (`A11`) achieved $p_{\text{BH}} = 7.48 \times 10^{-7}$ at `n = 22,253`, yet adding all 5 interaction terms changed 5-fold dev CV ROC-AUC by only **`+0.00024`** (`0.87341 → 0.87365`), proving the underlying log-odds structure is overwhelmingly additive.

---

## 7. Feature Engineering & Feature Selection

Notebook: [03_feature_engineering.ipynb](notebooks/03_feature_engineering.ipynb) | Report: [FEATURE_ENGINEERING_REPORT.md](docs/FEATURE_ENGINEERING_REPORT.md)

- Tested `5` representations (`F1`–`F5`) and `6` selection strategies (v1 baseline, Correlation/VIF filter, `SelectKBest` ANOVA/Mutual Info, `SelectFromModel` L1, `RFE`, Permutation raw-feature pruning) inside `5-fold` Train CV pipelines.
- **Adopted `feature_mode="v2"` (`54` full-rank columns):** Removes collinear linear sums (restoring exact numeric matrix rank `7/7`), represents `Sleep Duration` and `Dietary Habits` via one-hot encoding, normalizes zero sentinels, and raises linear 5-fold CV ROC-AUC (`0.87266 → 0.87335`) and lowers CV Log Loss (`0.43846 → 0.43737`). *(Dropping `City` via permutation pruning reduces dimensions `54 → 23` at `0.87276` CV / `0.87612` Val ROC-AUC.)*

---

## 8. Model Benchmarking & Selection (`feature_mode="v2"`)

Notebook: [04_model_benchmarking.ipynb](notebooks/04_model_benchmarking.ipynb) | Report: [MODEL_COMPARISON_REPORT.md](docs/MODEL_COMPARISON_REPORT.md)

| Tuned Model (`Dev Pool`) | 5-Fold CV ROC-AUC (± SD) | Overfit Gap | Val ROC-AUC (`4,464`) | Val PR-AUC | Val Log Loss | Val Brier | Fit Time |
|---|---:|---:|---:|---:|---:|---:|---:|
| `XGBoost` | `0.87469 ±0.00599` | `0.01242` | `0.87646` | `0.90564` | `0.43294` | `0.13979` | `1.15s` |
| `HistGradientBoosting` | `0.87356 ±0.00605` | `0.01233` | `0.87622` | `0.90540` | `0.43318` | `0.13979` | `1.13s` |
| **`LogisticRegression` (Selected, L2, C=0.03)** | **`0.87343 ±0.00540`** | **`0.00137`** | **`0.87594`** | **`0.90546`** | **`0.43337`** | **`0.14020`** | **`0.37s`** |
| `LinearSVM_Calibrated` *(RBF SVC >180s/fit)* | `0.87343 ±0.00538` | `0.00139` | `0.87580` | `0.90528` | `0.43341` | `0.14024` | `0.49s` |
| `RandomForest` | `0.86816 ±0.00447` | `0.05165` | `0.87287` | `0.90410` | `0.44211` | `0.14256` | `6.00s` |
| `DecisionTree` | `0.84535 ±0.00458` | `0.01781` | `0.85005` | `0.87642` | `0.47218` | `0.15327` | `0.29s` |
| `DummyClassifier` | `0.50000 ±0.00000` | `0.00000` | `0.50000` | `0.58557` | `0.67843` | `0.24268` | `0.22s` |

**Why Logistic Regression was retained:** Tuned `XGBoost` beats `LogisticRegression_v2` by only `+0.00052` validation ROC-AUC (`< 0.1` fold SD), whereas `LogisticRegression_v2` has a **`9×` smaller Train–CV gap**, fastest training (`0.37s`), and exact closed-form log-odds interpretability.

---

## 9. Evaluation Methodology, Calibration & Thresholding

Notebook: [05_model_reliability.ipynb](notebooks/05_model_reliability.ipynb) | Report: [MODEL_EVALUATION_REPORT.md](docs/MODEL_EVALUATION_REPORT.md) | Model Card: [MODEL_CARD.md](docs/MODEL_CARD.md)

- **Calibration Comparison (`X_val`):** Uncalibrated `LogisticRegression_v2` achieves **`ECE = 0.01444`**, **`Brier = 0.14020`**, `Log Loss = 0.43337`, `Slope = 1.0453` (`Sigmoid` Platt scaling differs by only `-0.00026` Log Loss; `Isotonic` slightly worsens tails to `0.43407`). Uncalibrated L2 probabilities were retained.
- **Decision Threshold (`0.40`):** Selected strictly on development/validation data (`0.30`–`0.70` sweep). Maximizes `Val F1 = 0.8352` (vs. `0.8299` at `0.50`) and lifts Recall from `85.04%` (`FN = 391`) to **`90.36%` (`FN = 252`)** with `Precision = 77.65%` and `Accuracy = 79.12%`.
- **Transparent Benchmark Parity:** One-time post-lock evaluation on the previously inspected `5,581`-row holdout split scored `ROC-AUC = 0.8673`, `PR-AUC = 0.8949`, `Recall = 0.8969`, `F1 = 0.8333` (`thr = 0.40`) — compared alongside the archived historical v1 baseline (`ROC-AUC = 0.8665`, `F1 = 0.8278` at `thr = 0.50` in `artifacts/v1_baseline/`).

---

## 10. Explainability (`Exact Closed-Form Log-Odds + Permutation`)

Notebook: [06_model_interpretability.ipynb](notebooks/06_model_interpretability.ipynb) | Module: [src/explainability.py](src/explainability.py) | Report: [EXPLAINABILITY_REPORT.md](docs/EXPLAINABILITY_REPORT.md)

- **Validation Permutation Importance (`20` repeats, `X_val`):** `Academic Pressure` (`0.1578` ROC-AUC drop), `Financial Stress` (`0.0723`), `Age` (`0.0310`), `Work/Study Hours` (`0.0183`), `Dietary Habits` (`0.0176`), `Study Satisfaction` (`0.0102`), `Sleep Duration` (`0.0033`).
- **Local Verification:** Across all `4,464` validation rows, `explain_local_predictions()` reconstructs `pipeline.decision_function(x)` within **`8.882 × 10⁻¹⁶`** and `predict_proba(x)` within **`2.220 × 10⁻¹⁶`** — with zero SHAP runtime dependency.

---

## 11. MLflow Experiment Tracking

Module: [src/experiment_tracking.py](src/experiment_tracking.py) | Guide: [MLFLOW_GUIDE.md](docs/MLFLOW_GUIDE.md)

- Local SQLite tracking under `mlruns/mlflow.db` (excluded from Git via `.gitignore`) logs both `wellscope-v2-model-benchmark` (`7` runs) and `wellscope-v2-production-candidate`, tracking hyperparameters, seeds, 10 metrics, pipelines, and all `17` figures under `reports/figures/`. Completely decoupled from FastAPI serving.

---

## 12. FastAPI, PostgreSQL & Streamlit Dashboard

Guide: [PRODUCTION_ML_GUIDE.md](docs/PRODUCTION_ML_GUIDE.md)

- **FastAPI (`src/api.py`, `v2.0.0`):** Loads `wellscope_track_a_model.joblib` once at `lifespan` startup; exposes `GET /health` (version, threshold, calibration), `POST /predict` (inference latency ms, thresholded label, top 6 log-odds contributors + PostgreSQL `prediction_history` persistence), `POST /explain` (read-only 12-factor decomposition), and `GET /predictions?limit=10..100`.
- **PostgreSQL (`src/database.py`):** Preserves existing `prediction_history` schema via `SQLAlchemy 2.0` `URL.create()` safe credential handling (`DATABASE_URL` or `POSTGRES_*`).
- **Streamlit UI (`dashboard/`):** Clean light wellness theme separating live saved predictions (`PostgreSQL`) from offline WellScope 2.0 validation science (`Model Comparison`, `ROC/PR`, `Confusion Matrix`, `Calibration`, `Threshold Analysis`, `Global Importance`).

| Overview (`v2.0.0`) | Make a Prediction & Local Explanation |
| :---: | :---: |
| ![Overview](docs/screenshots/01_overview.png) | ![Prediction & Explanations](docs/screenshots/02_prediction.png) |
| **Prediction History (PostgreSQL)** | **Analytics: Offline Evaluation & Live History** |
| ![History](docs/screenshots/03_history.png) | ![Analytics](docs/screenshots/04_analytics.png) |

---

## 13. Installation, Execution & Testing

### Installation & Configuration
```bash
git clone https://github.com/Ashijain30/WellScope.git
cd "WellScope project"
pip install -r requirements.txt        # App runtime (FastAPI + Streamlit)
# pip install -r requirements-dev.txt  # Optional: notebooks, MLflow, XGBoost & pytest
cp .env.example .env                   # Configure POSTGRES_* or DATABASE_URL; set WELLSCOPE_API_URL for Streamlit
```
Place `Student Depression Dataset.csv` in `data/raw/` (see [data/README.md](data/README.md)). For cloud deployment (Render + Managed PostgreSQL + Streamlit Community Cloud), see [DEPLOYMENT_GUIDE.md](docs/DEPLOYMENT_GUIDE.md).

### Run ML Tracking & Application Locally
```bash
# Optional: log benchmark experiments to local mlruns/mlflow.db
python -m src.experiment_tracking

# Terminal 1: FastAPI backend
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit dashboard
python -m streamlit run dashboard/app.py --server.port 8501
```

### Run Automated Test Suite
```bash
# Full SQLite-backed unit, API, pipeline, explainability & Streamlit AppTest suite
python -m pytest -v

# Include live PostgreSQL connectivity test (requires local PostgreSQL configured in .env)
WELLSCOPE_RUN_LIVE_PG_TESTS=1 python -m pytest tests/test_database.py -v
```

---

## 14. Documentation Index & Limitations

- **Reports & Cards:** [PROJECT_METHODOLOGY.md](docs/PROJECT_METHODOLOGY.md) · [DATA_AUDIT_REPORT.md](docs/DATA_AUDIT_REPORT.md) · [LEAKAGE_AUDIT_REPORT.md](docs/LEAKAGE_AUDIT_REPORT.md) · [STATISTICAL_ANALYSIS_REPORT.md](docs/STATISTICAL_ANALYSIS_REPORT.md) · [FEATURE_ENGINEERING_REPORT.md](docs/FEATURE_ENGINEERING_REPORT.md) · [MODEL_COMPARISON_REPORT.md](docs/MODEL_COMPARISON_REPORT.md) · [MODEL_EVALUATION_REPORT.md](docs/MODEL_EVALUATION_REPORT.md) · [EXPLAINABILITY_REPORT.md](docs/EXPLAINABILITY_REPORT.md) · [MODEL_CARD.md](docs/MODEL_CARD.md) · [DATA_CARD.md](docs/DATA_CARD.md) · [MLFLOW_GUIDE.md](docs/MLFLOW_GUIDE.md) · [PRODUCTION_ML_GUIDE.md](docs/PRODUCTION_ML_GUIDE.md)
- **Key Limitations:** Cross-sectional self-reported sample (`58.55%` positive base rate, not representative prevalence); cannot infer causality (`Depression` may worsen sleep/diet rather than vice versa); prior `5,581`-row split was exposed in v1; not a diagnostic or clinical risk instrument.
