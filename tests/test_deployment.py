"""Deployment-readiness tests covering cloud DB URLs, CORS, sanitized errors, secrets, and config files."""

from pathlib import Path
import sys

from fastapi.testclient import TestClient
import httpx
import pytest
from sqlalchemy.orm import sessionmaker

from dashboard.api_client import (
    APIConnectionError,
    WellScopeAPIClient,
    get_api_base_url,
    get_api_timeout,
)
from src.api import app, get_cors_origins
from src.config import PROJECT_ROOT
from src.database import create_db_engine, get_database_url, get_db, init_db


def _synthetic_payload() -> dict:
    return {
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
        "family_history_of_mental_illness": "No",
    }


def test_database_url_normalizes_managed_postgres_schemes(monkeypatch):
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgres://neonuser:p@ss#123@ep-demo.us-east-2.aws.neon.tech:5432/wellscope?sslmode=require",
    )
    url = get_database_url()
    assert url.drivername == "postgresql+psycopg2"
    assert url.username == "neonuser"
    assert url.password == "p@ss#123"
    assert url.host == "ep-demo.us-east-2.aws.neon.tech"
    assert url.port == 5432
    assert url.database == "wellscope"
    assert url.query["sslmode"] == "require"

    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql://renderuser:secret@dpg-demo.oregon-postgres.render.com/wellscope_db",
    )
    render_url = get_database_url()
    assert render_url.drivername == "postgresql+psycopg2"
    assert render_url.host == "dpg-demo.oregon-postgres.render.com"
    assert render_url.database == "wellscope_db"

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_HOST", "db.example.com")
    monkeypatch.setenv("POSTGRES_DB", "wellscope")
    monkeypatch.setenv("POSTGRES_USER", "appuser")
    monkeypatch.setenv("POSTGRES_PASSWORD", "pw")
    monkeypatch.setenv("POSTGRES_SSLMODE", "require")
    env_url = get_database_url()
    assert env_url.drivername == "postgresql+psycopg2"
    assert env_url.query["sslmode"] == "require"


def test_cors_configuration_and_sanitized_503_errors(monkeypatch):
    monkeypatch.setenv("WELLSCOPE_CORS_ORIGINS", "https://wellscope.streamlit.app, http://localhost:8501/")
    assert get_cors_origins() == ["https://wellscope.streamlit.app", "http://localhost:8501"]

    monkeypatch.setenv("WELLSCOPE_CORS_ORIGINS", "*")
    assert get_cors_origins() == ["*"]

    # Point DATABASE_URL to a closed port with sensitive dummy tokens to verify error responses never leak them.
    monkeypatch.setenv(
        "DATABASE_URL",
        "postgresql+psycopg2://secret_admin:TopSecretPass99@127.0.0.1:59998/wellscope_prod?connect_timeout=1",
    )
    app.dependency_overrides.clear()
    with TestClient(app) as client:
        cors_resp = client.get("/health", headers={"Origin": "https://wellscope-demo.streamlit.app"})
        assert cors_resp.status_code == 200
        assert cors_resp.headers.get("access-control-allow-origin") is not None

        pred_resp = client.post("/predict", json=_synthetic_payload())
        assert pred_resp.status_code == 503
        detail = pred_resp.json()["detail"]
        assert "TopSecretPass99" not in detail
        assert "secret_admin" not in detail
        assert "59998" not in detail


def test_api_client_resolves_streamlit_secrets_and_cloud_timeouts(monkeypatch):
    class _FakeSecrets(dict):
        pass

    class _FakeStreamlit:
        secrets = _FakeSecrets(
            {
                "WELLSCOPE_API_URL": "https://wellscope-api.onrender.com/",
                "WELLSCOPE_API_TIMEOUT": "60",
            }
        )

    monkeypatch.delenv("WELLSCOPE_API_URL", raising=False)
    monkeypatch.delenv("WELLSCOPE_API_TIMEOUT", raising=False)
    monkeypatch.setitem(sys.modules, "streamlit", _FakeStreamlit)

    assert get_api_base_url() == "https://wellscope-api.onrender.com"
    assert get_api_timeout() == 60.0

    # Explicit environment variable takes priority over Streamlit secrets
    monkeypatch.setenv("WELLSCOPE_API_URL", "https://custom-api.onrender.com/")
    assert get_api_base_url() == "https://custom-api.onrender.com"

    def fail_connect(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("Network down", request=request)

    cloud_client = WellScopeAPIClient(
        base_url="https://wellscope-api.onrender.com",
        transport=httpx.MockTransport(fail_connect),
    )
    assert cloud_client.timeout >= 45.0
    with pytest.raises(APIConnectionError) as exc_info:
        cloud_client.get_health()
    assert "uvicorn" not in str(exc_info.value)
    assert "starting up" in str(exc_info.value)

    def fail_timeout(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    timeout_client = WellScopeAPIClient(
        base_url="https://wellscope-api.onrender.com",
        transport=httpx.MockTransport(fail_timeout),
    )
    with pytest.raises(APIConnectionError, match="waking up"):
        timeout_client.get_health()


def test_dashboard_client_integrates_with_fastapi_over_non_localhost_url(tmp_path):
    db_file = tmp_path / "deploy_integration.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    init_db(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def _override_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_db
    try:
        with TestClient(app, base_url="https://wellscope-api.onrender.com") as test_client:
            def _asgi_bridge(request: httpx.Request) -> httpx.Response:
                return test_client.request(
                    method=request.method,
                    url=str(request.url.raw_path, "ascii"),
                    headers=dict(request.headers),
                    content=request.content,
                )

            client = WellScopeAPIClient(
                base_url="https://wellscope-api.onrender.com",
                transport=httpx.MockTransport(_asgi_bridge),
            )

            health = client.get_health()
            assert health["status"] == "healthy"
            assert health["model_version"] == "2.0.0"

            pred = client.predict(_synthetic_payload())
            assert pred["model_version"] == "2.0.0"
            assert pred["decision_threshold"] == pytest.approx(0.40)

            exp = client.explain(_synthetic_payload())
            assert exp["logit_reconstruction_error"] < 1e-10

            history = client.get_predictions(limit=10)
            assert history["count"] == 1
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_deployment_artifacts_contain_no_secrets_or_localhost_hardcodes():
    render_cfg = (PROJECT_ROOT / "render.yaml").read_text(encoding="utf-8")
    assert "uvicorn src.api:app --host 0.0.0.0 --port $PORT" in render_cfg
    assert "healthCheckPath: /health" in render_cfg
    assert "sync: false" in render_cfg
    assert "127.0.0.1" not in render_cfg
    assert "localhost" not in render_cfg

    api_reqs = (PROJECT_ROOT / "requirements-api.txt").read_text(encoding="utf-8")
    for required in ["fastapi", "uvicorn", "scikit-learn==1.8.0", "joblib==1.5.3", "numpy==1.26.4", "pandas==2.2.3"]:
        assert required in api_reqs
    for excluded in ["streamlit", "mlflow", "xgboost", "jupyter", "pytest"]:
        assert excluded not in api_reqs

    env_example = (PROJECT_ROOT / ".env.example").read_text(encoding="utf-8")
    assert "your_password_here" in env_example
    assert "WELLSCOPE_API_URL" in env_example
    assert "DATABASE_URL" in env_example

    py_ver = (PROJECT_ROOT / ".python-version").read_text(encoding="utf-8").strip()
    assert py_ver.startswith("3.12")
