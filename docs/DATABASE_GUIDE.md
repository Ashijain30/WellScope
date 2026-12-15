# WellScope PostgreSQL Database Guide

**Database Module:** [src/database.py](../src/database.py)  
**API Integration:** [src/api.py](../src/api.py)  
**Env Template:** [.env.example](../.env.example)

> **Scope Note:** The WellScope API is configured for **PostgreSQL** (`postgresql+psycopg2`) in production/local development. Because PostgreSQL may not be installed on every machine, automated unit/API tests use an isolated temporary SQLite database via dependency overrides—see Section 6 for the exact distinction.

---

## 1. PostgreSQL Installation & Database Setup (Windows)

### Step 1 — Install PostgreSQL
1. Download the official PostgreSQL installer for Windows from [https://www.postgresql.org/download/windows/](https://www.postgresql.org/download/windows/) (or run `winget install PostgreSQL.PostgreSQL` in a local terminal).
2. During setup:
   - Keep the default port **`5432`**.
   - Choose and save your `postgres` superuser password securely.
   - Ensure **pgAdmin 4** and **Command Line Tools (`psql`)** are included.

### Step 2 — Create the `wellscope` Database
Open **SQL Shell (`psql`)** or **pgAdmin 4 Query Tool** and run:

```sql
CREATE DATABASE wellscope;
```

Verify the database exists:
```sql
\l
```

*(You do **not** need to create the `prediction_history` table manually—`src/api.py` automatically creates it on startup via SQLAlchemy's `Base.metadata.create_all(bind=engine)`.)*

---

## 2. Table Structure (`prediction_history`)

Defined by `PredictionHistory` in [src/database.py](../src/database.py):

| Column Name | SQLAlchemy Type | Nullable | Description |
| :--- | :--- | :---: | :--- |
| `id` | `Integer` (PK, autoincrement) | No | Unique prediction ID |
| `gender` | `String(20)` | No | `"Male"` or `"Female"` |
| `age` | `Float` | No | Respondent age (`15–100`) |
| `city` | `String(100)` | No | Reported city |
| `academic_pressure` | `Float` | No | Rating (`0–5`) |
| `cgpa` | `Float` | No | CGPA (`0–10`) |
| `study_satisfaction` | `Float` | No | Rating (`0–5`) |
| `sleep_duration` | `String(50)` | No | Sleep duration bracket |
| `dietary_habits` | `String(50)` | No | Dietary category |
| `degree` | `String(100)` | No | Educational degree/level |
| `work_study_hours` | `Float` | No | Daily work/study hours (`0–24`) |
| `financial_stress` | `Float` | No | Rating (`1–5`) |
| `family_history_of_mental_illness` | `String(10)` | No | `"Yes"` or `"No"` |
| `predicted_label` | `Integer` | No | Predicted class (`0` or `1`) |
| `predicted_probability` | `Float` | No | Predicted probability for class `1` |
| `model_name` | `String(100)` | No | Model identifier (`LogisticRegression`) |
| `created_at` | `DateTime(timezone=True)` | No | UTC creation timestamp |

---

## 3. Connection Configuration (`.env`)

Never hardcode database passwords in Python files or commit `.env` to Git (`.gitignore` already excludes `.env`).

1. Copy `.env.example` to `.env` in the project root:
   ```powershell
   Copy-Item .env.example .env
   ```
2. Edit `.env` with your local PostgreSQL credentials using **either** `DATABASE_URL` or individual `POSTGRES_*` variables:
   ```ini
   DATABASE_URL=postgresql+psycopg2://postgres:YOUR_PASSWORD@localhost:5432/wellscope
   ```
   *(If `DATABASE_URL` is omitted, `src/database.py` builds the PostgreSQL URL from `POSTGRES_HOST`, `POSTGRES_PORT`, `POSTGRES_DB`, `POSTGRES_USER`, and `POSTGRES_PASSWORD`.)*

If credentials are missing or invalid, `get_database_url()` raises a `ValueError`, `/health` reports `"database_connected": false` (`"status": "degraded"`), and `/predict` and `/predictions` return `503 Service Unavailable`.

---

## 4. How to Run the Application

1. Ensure PostgreSQL is running and `.env` is configured.
2. Start FastAPI from the project root:
   ```bash
   python -m uvicorn src.api:app --reload
   ```
3. Open Swagger UI at `http://127.0.0.1:8000/docs`.

---

## 5. Example API Requests

### Store a Prediction (`POST /predict`)
```bash
curl -X POST "http://127.0.0.1:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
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
  }'
```

Example `200 OK` response:
```json
{
  "prediction_id": 1,
  "predicted_label": 1,
  "predicted_probability": 0.9708097898741043,
  "risk_indicator": "Elevated Self-Reported Risk Indicator",
  "model_name": "LogisticRegression",
  "created_at": "2026-12-04T11:30:00Z",
  "disclaimer": "Educational analytical output based on self-reported survey data; not intended for clinical diagnosis or medical advice."
}
```

### Retrieve Stored Predictions (`GET /predictions`)
```bash
curl "http://127.0.0.1:8000/predictions?limit=5"
```

Returns `{ "count": ..., "predictions": [...] }` ordered from newest to oldest (`limit` accepts `1` to `100`, defaulting to `20`).

---

## 6. Testing Instructions (Automated vs. Live PostgreSQL)

### A. Automated Tests (No Live PostgreSQL Required)
```bash
python -m pytest -v
```
- **What runs automatically (`23 passed, 1 skipped`):**
  - `tests/test_database.py`: validates PostgreSQL URL construction from env vars, rejects missing/invalid config, verifies clean failure on an unreachable PostgreSQL port, and tests `PredictionHistory` table creation, insertion, and ordered retrieval on a **temporary SQLite database**.
  - `tests/test_api.py`: overrides FastAPI's `get_db` dependency with a **temporary SQLite database** to verify `POST /predict` parity + persistence, `GET /predictions?limit=...`, `GET /health`, `422` validation, and `503` unconfigured-DB responses.
  - `tests/test_preprocessing.py` & `tests/test_model.py`: verify ML preprocessing and saved artifact integrity.

### B. Live PostgreSQL Verification (Requires Local PostgreSQL Running)
Once PostgreSQL is installed, `CREATE DATABASE wellscope;` has been executed, and `.env` has valid credentials, run the live PostgreSQL connection test explicitly:

```powershell
$env:WELLSCOPE_RUN_LIVE_PG_TESTS="1"
python -m pytest tests/test_database.py -v
```

Then start `python -m uvicorn src.api:app --reload`, check `GET /health` (`"database_connected": true`), send a `POST /predict` request, and verify the row appears in `GET /predictions` and in PostgreSQL (`SELECT * FROM prediction_history;`).
