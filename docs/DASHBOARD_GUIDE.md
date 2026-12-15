# WellScope Streamlit Dashboard Guide

**Entry Point:** [dashboard/app.py](../dashboard/app.py)  
**Theme Config:** [.streamlit/config.toml](../.streamlit/config.toml)  
**API Client:** [dashboard/api_client.py](../dashboard/api_client.py)

> **Disclaimer:** The WellScope dashboard is an educational machine learning interface trained on self-reported survey data. It is **not** a clinical diagnostic tool.

---

## 1. Dashboard Architecture

```text
dashboard/
├── app.py                   # Light-theme entry point, sidebar navigation & compact status pills
├── api_client.py            # HTTP client (httpx) for FastAPI + metadata loader
├── components/
│   ├── charts.py            # Light-theme Plotly charts & probability gauge
│   └── metrics.py           # Wellness KPI cards, hero styling & DataFrame formatters
└── pages/
    ├── overview.py          # Student hero, CTA buttons, actual Test metrics & recent activity
    ├── prediction.py        # 3-section 12-field form + 6-part Prediction Results Dashboard
    ├── history.py           # Stored prediction table (10-100 limit) + Record Inspector
    ├── analytics.py         # Interactive Plotly analytics & lifestyle breakdowns
    └── about.py             # Complete 19-point WellScope project story
```

**Design Separation:**
- Streamlit never loads `artifacts/wellscope_track_a_model.joblib` directly and never connects directly to PostgreSQL.
- All inference and database persistence pass strictly through the FastAPI backend (`WELLSCOPE_API_URL`).

---

## 2. Installation Requirements

Core dashboard dependencies are recorded in [requirements.txt](../requirements.txt):
- `streamlit`
- `plotly`
- `httpx`
- `pandas`
- `python-dotenv`

Install all project dependencies if setting up a fresh virtual environment:
```bash
pip install -r requirements.txt
```

---

## 3. Environment Variables

| Variable | Default | Purpose |
| :--- | :--- | :--- |
| `WELLSCOPE_API_URL` | `http://127.0.0.1:8000` | Base URL of the running FastAPI backend. |

Database credentials remain solely in `.env` for FastAPI (never exposed to Streamlit). Refer to [DATABASE_GUIDE.md](DATABASE_GUIDE.md) for PostgreSQL setup.

---

## 4. How to Start FastAPI and Streamlit

### Step 1 — Start the FastAPI Backend
In terminal 1 from the project root (`WellScope project/`):
```bash
python -m uvicorn src.api:app --reload
```
Verify FastAPI is listening at `http://127.0.0.1:8000/health`.

### Step 2 — Start the Streamlit Dashboard
In terminal 2 from the project root:
```bash
python -m streamlit run dashboard/app.py
```
Streamlit will open in your browser at `http://localhost:8501`.

---

## 5. Available Pages & Features

1. **Overview:** Welcoming student hero banner, Call-to-Action buttons, feature cards, actual Test metrics (`ROC-AUC 0.8665`, `Recall 0.8470`, `F1-Score 0.8278`), saved prediction count, and recent activity.
2. **Make a Prediction:** Grouped 3-section form validating all `12` required inputs client-side and submitting to `POST /predict`, rendering a 6-part results dashboard (color-coded card, Plotly probability gauge with `0.50` threshold marker, prediction summary, submitted lifestyle overview, educational context, and history/reset navigation).
3. **Prediction History:** Fetches `GET /predictions` (`10–100` limit) with probability progress bars, formatted timestamps, filters, search, and a **Detailed Record Inspector**.
4. **Analytics:** Interactive Plotly charts built strictly from stored prediction-history records (class distribution, probability histogram with `0.50` threshold, activity over time, and `Sleep Duration` / `Dietary Habits` breakdowns).
5. **About WellScope:** Visual cards and structured expanders covering all 19 project story topics from data quality through deployment and responsible use.

---

## 6. Testing Instructions

Run the complete automated test suite (including Streamlit `AppTest` checks across all 5 pages, API client error handling, and Plotly charts):
```bash
python -m pytest -v
```

- Automated dashboard tests mock FastAPI HTTP transport (`WellScopeAPIClient._request` / `httpx.MockTransport`) so all 5 pages and offline-API error handling run reliably without requiring a live PostgreSQL server.
- To verify live end-to-end persistence, ensure PostgreSQL + `.env` are configured, start both `uvicorn src.api:app` and `streamlit run dashboard/app.py`, and submit a test prediction from **Make a Prediction** followed by **Prediction History** and **Analytics**.

---

## 7. Known Limitations

- **API History Cap (`100` records):** `GET /predictions` currently caps `limit` at `100`, so the dashboard's **Prediction History** and **Analytics** pages summarize up to the latest `100` stored records.
- **Requires Running FastAPI & PostgreSQL for Live Persistence:** If FastAPI is offline or PostgreSQL `.env` is unconfigured, **Overview** and **About WellScope** still render saved model metadata while **Make a Prediction**, **Prediction History**, and **Analytics** display actionable connection/status messages.
- **Educational Scope Only:** Predictions reflect statistical associations from self-reported survey data (`58.55%` positive rate) and are not clinical diagnoses.
