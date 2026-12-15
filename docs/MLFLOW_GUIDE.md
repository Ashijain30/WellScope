# WellScope 2.0 — Phase 7: Local MLflow Experiment Tracking Guide

**Tracking Module:** [src/experiment_tracking.py](../src/experiment_tracking.py)  
**Local Tracking Store:** `mlruns/mlflow.db` & `mlruns/artifacts/` *(excluded from Git via `.gitignore`)*

---

## 1. Design Principles

1. **Zero Inference Coupling:** `src/predict.py` and `src/api.py` do **not** import `mlflow`. Production FastAPI prediction requests load the validated serialized pipeline once at startup with zero tracking overhead or external dependency risk.
2. **Local-First Reproducibility:** Experiments log cleanly into local file-backed storage (`mlruns/`) without external cloud servers, API keys, credentials, or raw student data uploads.
3. **Clear Evaluation Boundaries:** Runs tag `eval_scope` (`dev_17856_cv5_and_val_4464`) separately from `prior_holdout_*` metrics on the previously inspected `5,581`-row split.

---

## 2. Logged Experiments & Schema

| Experiment Name | Purpose | Logged Contents |
|---|---|---|
| `wellscope-v2-model-benchmark` | Compare all `7` Phase 4 tuned model families (`DummyClassifier`, `LogisticRegression`, `LinearSVM_Calibrated`, `DecisionTree`, `RandomForest`, `HistGradientBoosting`, `XGBoost`) | Hyperparameters, `feature_mode="v2"`, `random_seed=42`, `dataset_sha256`, `5-fold CV` & `Validation (4,464)` metrics (10 metrics incl. Log Loss & Brier), training/tuning time, fitted pipeline artifact (`.joblib`) |
| `wellscope-v2-production-candidate` | Track locked v2 model (`LogisticRegression_v2`, `C=0.03`, `L2`, `threshold=0.40`, uncalibrated) | Chosen decision threshold (`0.40`), thresholded validation F1/Recall/Precision, prior holdout parity metrics, JSON benchmark summaries, candidate `.joblib` artifact, and all `17` evaluation PNG figures (`reports/figures/`) |

---

## 3. Reproducible Commands

Log all Phase 4–5 runs locally into `mlruns/`:

```bash
python -m src.experiment_tracking
```

Launch the local MLflow Tracking UI to compare ROC-AUC, Log Loss, Brier Score, overfitting gap, training time, and saved figures:

```bash
mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db --port 5000
```

Then open `http://127.0.0.1:5000` in your browser.
