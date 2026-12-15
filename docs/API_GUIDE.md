# WellScope API Guide

**Entry Point:** [src/api.py](../src/api.py)  
**Model Served:** Track A `LogisticRegression` (`C=0.05`) pipeline (`artifacts/wellscope_track_a_model.joblib`)  
**Interactive Docs:** `http://127.0.0.1:8000/docs` (Swagger UI)

> **Disclaimer:** This API is an educational machine learning deployment based on self-reported survey data. It is **not** intended for clinical diagnosis, medical advice, or treatment decisions.

---

## 1. API Purpose

The WellScope API exposes the saved Phase 3 Track A Scikit-learn `Pipeline` (`WellScopeFeatureEngineer` → `ColumnTransformer` → `LogisticRegression`) over HTTP/JSON. Because the entire preprocessing and feature engineering logic is packaged inside the `.joblib` artifact, incoming JSON requests pass straight through the exact same transformations used during model evaluation—preventing training-serving skew.

---

## 2. Installation Requirements

All core dependencies are listed in [requirements.txt](../requirements.txt). For API serving and testing, the key packages are:
- `fastapi`
- `uvicorn`
- `scikit-learn`, `pandas`, `numpy`, `joblib` (required by the saved pipeline)
- `httpx` and `pytest` (for automated API tests)

If setting up a fresh virtual environment:
```bash
pip install -r requirements.txt
```

---

## 3. How to Start the Server

Run Uvicorn from the **project root** (`WellScope project/`):

```bash
python -m uvicorn src.api:app --reload
```

Or specify host and port explicitly:

```bash
python -m uvicorn src.api:app --host 127.0.0.1 --port 8000 --reload
```

Once started, the API is available at `http://127.0.0.1:8000`.

---

## 4. Available Endpoints

| Method | Path | Purpose |
| :--- | :--- | :--- |
| `GET` | `/` | Returns a welcome message, links to `/docs` and `/health`, and the educational disclaimer. |
| `GET` | `/health` | Confirms service health and verifies whether `artifacts/wellscope_track_a_model.joblib` loaded successfully. |
| `POST` | `/predict` | Validates student lifestyle/academic inputs via Pydantic and returns the predicted class (`0`/`1`) and probability. |
| `GET` | `/docs` | Interactive Swagger UI documentation generated automatically by FastAPI. |

---

## 5. Input Validation Rules (`POST /predict`)

All `12` Track A inputs are required. Both clean `snake_case` field names and original dataset column names (e.g., `"Academic Pressure"`, `"Work/Study Hours"`) are accepted, while unknown extra fields (`extra="forbid"`), blank strings, wrong types, or out-of-range values return **`422 Unprocessable Entity`** without silently modifying inputs.

| Field (`snake_case`) | Raw Alias | Type & Allowed Values / Range |
| :--- | :--- | :--- |
| `gender` | `Gender` | `"Male"` or `"Female"` |
| `age` | `Age` | float (`15.0` to `100.0`) |
| `city` | `City` | non-blank string (`1–100` chars) |
| `academic_pressure` | `Academic Pressure` | float (`0.0` to `5.0`) |
| `cgpa` | `CGPA` | float (`0.0` to `10.0`) |
| `study_satisfaction` | `Study Satisfaction` | float (`0.0` to `5.0`) |
| `sleep_duration` | `Sleep Duration` | `"Less than 5 hours"`, `"5-6 hours"`, `"7-8 hours"`, `"More than 8 hours"`, or `"Others"` |
| `dietary_habits` | `Dietary Habits` | `"Unhealthy"`, `"Moderate"`, `"Healthy"`, or `"Others"` |
| `degree` | `Degree` | non-blank string (`1–100` chars, e.g., `"Class 12"`, `"B.Tech"`, `"MSc"`, `"PhD"`) |
| `work_study_hours` | `Work/Study Hours` | float (`0.0` to `24.0`) |
| `financial_stress` | `Financial Stress` | float (`1.0` to `5.0`) |
| `family_history_of_mental_illness` | `Family History of Mental Illness` | `"Yes"` or `"No"` |

---

## 6. Example Request & Response

### Example Request (`POST /predict`)
```json
{
  "gender": "Female",
  "age": 21.0,
  "city": "Pune",
  "academic_pressure": 4.0,
  "cgpa": 7.8,
  "study_satisfaction": 2.0,
  "sleep_duration": "Less than 5 hours",
  "dietary_habits": "Unhealthy",
  "degree": "B.Tech",
  "work_study_hours": 10.0,
  "financial_stress": 4.0,
  "family_history_of_mental_illness": "No"
}
```

### Example Response (`200 OK`)
```json
{
  "predicted_label": 1,
  "predicted_probability": 0.9708097898741043,
  "risk_indicator": "Elevated Self-Reported Risk Indicator",
  "model_name": "LogisticRegression",
  "disclaimer": "Educational analytical output based on self-reported survey data; not intended for clinical diagnosis or medical advice."
}
```

### Example `GET /health` Response (`200 OK`)
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "LogisticRegression",
  "feature_count": 12,
  "dataset_sha256": "a3e159e246789be5a61dcc7b4290fbc238f0140f3d95727585af50a61fd35404"
}
```

---

## 7. Testing Using Swagger UI (`/docs`)

1. Start the server with `python -m uvicorn src.api:app --reload`.
2. Open `http://127.0.0.1:8000/docs` in your browser.
3. Expand **`GET /health`**, click **Try it out** → **Execute**, and verify `"model_loaded": true`.
4. Expand **`POST /predict`**, click **Try it out**, adjust the pre-filled example JSON (or test an invalid value like `"cgpa": 15`), and click **Execute** to inspect the response body and HTTP status code.

To run the automated test suite:
```bash
python -m pytest -v
```

---

## 8. Known Limitations

- **Educational Scope Only:** Reflects statistical patterns from self-reported survey data (`58.55%` positive rate) and must never be used for clinical assessment.
- **Default `0.50` Classification Threshold:** `predicted_label` flips at `0.50`, where the Track A model has `84.70%` recall and `80.94%` precision (`500` false negatives out of `3,268` test positives).
- **Single-Record Inference:** `POST /predict` currently accepts one student profile per request (batch endpoints can be added later if needed).
- **No Auth, Persistence, or Containerization Yet:** Intentionally kept lightweight for Phase 5; database logging, MLflow, frontend UI, Docker, and CI/CD belong to later phases.
