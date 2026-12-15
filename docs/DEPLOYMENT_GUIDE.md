# WellScope 2.0 — Cloud Deployment Guide

This guide explains how to deploy **WellScope 2.0** publicly across managed cloud platforms while preserving local MLflow tracking, keeping raw datasets out of Git, and protecting database credentials.

---

## 1. Architecture Overview

| Layer | Platform | Entry Point / Artifact | Notes |
|---|---|---|---|
| **Frontend** | **Streamlit Community Cloud** | `dashboard/app.py` | Reads `WELLSCOPE_API_URL` from Streamlit Secrets; never connects directly to PostgreSQL |
| **Backend** | **Render Web Service** | `uvicorn src.api:app --host 0.0.0.0 --port $PORT` | Serves `artifacts/wellscope_track_a_model.joblib` (`v2.0.0`, threshold `0.40`) via `/`, `/health`, `/predict`, `/predictions`, `/explain` |
| **Database** | **Managed PostgreSQL** (Neon Free or Render PostgreSQL) | `DATABASE_URL` (`sslmode=require`) | Persists `prediction_history` records across restarts |
| **Experiment Tracking** | Local only (`mlruns/`) | Excluded via `.gitignore` | Offline research workflow decoupled from production API inference |

---

## 2. Hosting Costs & Free-Tier Tradeoffs

- **Streamlit Community Cloud (`$0/month`):** Public apps are free (`~690 MB–2.7 GB` RAM). Apps go to sleep after **12 hours** without human web traffic and wake on click.
- **Render Web Service (Free `$0/month` vs Starter `$7/month`):**
  - Free plan gives `512 MB` RAM and `750 hrs/month`, and **spins down after 15 minutes of inactivity** (`~45–60s` cold start on the next request). `requirements-api.txt` excludes Streamlit, Plotly, MLflow, XGBoost, and Jupyter so the API stays comfortably within `512 MB` RAM.
  - Starter plan (`$7/month`) eliminates cold starts.
- **Managed PostgreSQL (Important):**
  - **Neon PostgreSQL Free (`$0/month`, recommended for free permanent portfolios):** Non-expiring free project (`1 GB` storage, `100 CU-hours/month`, auto-scales to zero after 5 min idle with `~1–2s` wake latency).
  - **Render Free PostgreSQL (`$0/month`, 30-day limit):** Expires **30 days after creation** and deletes data after a 14-day grace period unless upgraded (`$6+/month`). Suitable only for temporary demos unless upgraded.

---

## 3. Step 1 — Create Managed PostgreSQL

### Option A: Neon PostgreSQL (`$0/month`, non-expiring)
1. Sign in at Neon (`https://neon.tech`) and create a project named `wellscope`.
2. Copy the **Connection string** (format: `postgresql://<user>:<password>@<host>/<db>?sslmode=require`).
3. Keep this URL private; you will paste it only into Render's secret environment variable field.

### Option B: Render PostgreSQL (`$6+/month` paid or 30-day free trial)
1. In Render Dashboard, create a new **PostgreSQL** instance in the same region as your Web Service.
2. Copy the **Internal Database URL** (or External Database URL with `sslmode=require`).

> Note: `src/database.py` automatically normalizes `postgres://` and `postgresql://` schemes to `postgresql+psycopg2` and preserves `sslmode=require`.

---

## 4. Step 2 — Deploy FastAPI Backend on Render

1. Open Render Dashboard (`https://dashboard.render.com`) -> **New +** -> **Web Service** (or **Blueprint** using `render.yaml`).
2. Connect GitHub repository **`Ashijain30/WellScope`** on branch **`main`**.
3. Configure service settings:
   - **Root Directory:** *(leave blank / repo root)*
   - **Runtime:** Python 3 (`PYTHON_VERSION=3.12.0`, also set in `.python-version`)
   - **Build Command:** `pip install -r requirements-api.txt`
   - **Start Command:** `uvicorn src.api:app --host 0.0.0.0 --port $PORT`
   - **Health Check Path:** `/health`
4. Set **Environment Variables** in Render (mark `DATABASE_URL` as secret):
   - `PYTHON_VERSION` = `3.12.0`
   - `DATABASE_URL` = *(paste your Neon or Render PostgreSQL connection string — never commit to Git)*
   - `WELLSCOPE_CORS_ORIGINS` = `https://<your-app-name>.streamlit.app` *(update once Streamlit URL is created)*
   - `WELLSCOPE_CORS_ORIGIN_REGEX` = `https://.*\.streamlit\.app`
5. Deploy and verify `https://<your-service>.onrender.com/health` returns JSON with `"model_loaded": true`, `"database_connected": true`, `"model_version": "2.0.0"`, and `"decision_threshold": 0.4`.

---

## 5. Step 3 — Deploy Streamlit Dashboard on Streamlit Community Cloud

1. Open Streamlit Community Cloud (`https://share.streamlit.io`) -> **Create app**.
2. Select:
   - **Repository:** `Ashijain30/WellScope`
   - **Branch:** `main`
   - **Main file path:** `dashboard/app.py`
   - **Advanced settings -> Python version:** `3.12`
3. Open **Advanced settings -> Secrets** and add:
   ```toml
   WELLSCOPE_API_URL = "https://<your-service>.onrender.com"
   WELLSCOPE_API_TIMEOUT = "60"
   ```
   *(Replace `<your-service>` with your actual Render backend URL; do not include a trailing slash or `localhost`.)*
4. Click **Deploy!**
5. Once live, copy your `https://<your-app-name>.streamlit.app` URL into Render's `WELLSCOPE_CORS_ORIGINS` env var if you want strict CORS restriction beyond `WELLSCOPE_CORS_ORIGIN_REGEX`.

---

## 6. Verification Checklist (Use Synthetic Inputs Only)

1. Open `https://<your-service>.onrender.com/` and `/health` -> confirm `"status": "healthy"` and `"model_version": "2.0.0"`.
2. Open your public Streamlit URL and confirm all 5 sidebar pages load cleanly.
3. Submit a **synthetic** prediction in **Make a Prediction** -> verify result dashboard, threshold `40%`, and closed-form log-odds explanation chart render.
4. Refresh **Prediction History** -> verify the synthetic record persists in managed PostgreSQL.
5. Open **Analytics** -> verify live saved history tabs and offline v2 model evaluation charts load cleanly.

> **Responsible Use:** WellScope is an educational analytics and screening-support demonstration built on cross-sectional, self-reported student survey data. It does not perform clinical diagnosis, infer causality, predict future mental-health episodes, or provide medical advice.
