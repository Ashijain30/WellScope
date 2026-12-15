# WellScope 2.0 — Phase 8: Production ML Integration Guide

**Serving Layer:** [src/api.py](../src/api.py) (`FastAPI v2.0.0`), [src/predict.py](../src/predict.py), [src/explainability.py](../src/explainability.py)  
**Dashboard UI:** [dashboard/app.py](../dashboard/app.py) (`Streamlit` + `Plotly`)  
**Persistence:** [src/database.py](../src/database.py) (`PostgreSQL` `prediction_history` table, schema unchanged)  
**Production Artifact:** `artifacts/wellscope_track_a_model.joblib` & `artifacts/model_metadata.json` *(v1 backups retained in `artifacts/v1_baseline/`)*

---

## 1. Production Architecture & Runtime Guarantees

1. **Single Startup Load (Zero Training in Serving):** FastAPI's `lifespan` loads `wellscope_track_a_model.joblib` (`LogisticRegression_v2`, `feature_mode="v2"`, `54` preprocessed cols) and `model_metadata.json` (`model_version="2.0.0"`, `decision_threshold=0.40`, `calibration.method="none"`) once on startup. `mlflow` is never imported or invoked during serving.
2. **Threshold & Explainability Consistency:** Both [src/predict.py](../src/predict.py) and `POST /predict` read `decision_threshold` (`0.40`) from `model_metadata.json` so CLI, API, and UI predictions match identically (`abs diff < 1e-12`). Every `/predict` call logs inference latency (`inference_latency_ms`) and returns the top `6` local log-odds contributors (`top_explanations`).
3. **Read-Only Explanation Endpoint (`POST /explain`):** Computes all `12` grouped raw-input log-odds weights, baseline intercept, reconstructed probability, and exact numerical reconstruction error (`< 1e-10`) without inserting a row into `prediction_history`.
4. **Backward-Compatible Persistence:** `PredictionHistory` PostgreSQL schema (`id`, 12 inputs, `predicted_label`, `predicted_probability`, `model_name`, UTC `created_at`) remains completely unchanged, preserving existing database records and deployment migrations.

---

## 2. Upgraded Streamlit Dashboard (`dashboard/`)

| Page | Purpose & Key Views |
|---|---|
| **Overview** | Hero banner, WellScope 2.0 Validation KPIs (`ROC-AUC 0.8759`, `Recall 0.9036`, `F1 0.8352` at `0.40`), historical v1 baseline parity note, recent DB activity |
| **Make a Prediction** | Grouped 12-field form, Plotly probability gauge anchored to `40%` (`0.40`) decision threshold, Technical Details (`model_version`, `inference_latency_ms`), **Local Log-Odds Feature Explanation chart**, lifestyle bar overview |
| **Prediction History** | Live PostgreSQL table (newest-first, `limit 10–100`) + per-record detail inspector |
| **Analytics** | Clean two-tab separation:<br>1. **Live Saved Predictions:** app usage counts, probability histogram (`0.40` line), class balance, time series, categorical summaries (with anti-population disclaimer)<br>2. **Offline Model Evaluation & Science (v2):** interactive Plotly Model Comparison (`7` models), Validation ROC/PR curves, Confusion Matrix, Calibration Reliability Diagram, Threshold Trade-Off Curve (`0.30–0.70`), Validation Permutation Importance, Phase 2 Statistical Summary, Limitations |
| **About WellScope** | End-to-end WellScope 2.0 methodology, leakage governance (`22,320` dev vs. `5,581` prior v1 holdout), benchmark table, responsible-use guardrails |

---

## 3. Running Locally

```bash
# Terminal 1: Start FastAPI backend
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000

# Terminal 2: Start Streamlit frontend
python -m streamlit run dashboard/app.py --server.port 8501
```
