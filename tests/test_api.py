"""API endpoint, validation, and database persistence tests for the WellScope FastAPI service."""

from fastapi.testclient import TestClient
import pandas as pd
import pytest
from sqlalchemy.orm import sessionmaker

from src.api import app
from src.config import RAW_DATA_PATH
from src.data_loader import load_raw_dataset, make_stratified_splits
from src.database import create_db_engine, get_db, init_db
from src.predict import predict_wellbeing_risk


def _valid_payload() -> dict:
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


@pytest.fixture()
def client_with_test_db(tmp_path):
    """Provide a FastAPI TestClient backed by an isolated temporary SQLite test database."""
    db_file = tmp_path / "api_test.db"
    engine = create_db_engine(f"sqlite:///{db_file}")
    init_db(engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

    def _override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    try:
        with TestClient(app) as client:
            yield client
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_root_and_health_endpoints(client_with_test_db):
    root_resp = client_with_test_db.get("/")
    assert root_resp.status_code == 200
    root_data = root_resp.json()
    assert "WellScope" in root_data["message"]
    assert root_data["docs_url"] == "/docs"
    assert root_data["predictions_url"] == "/predictions"
    assert "not intended for clinical diagnosis" in root_data["disclaimer"]

    health_resp = client_with_test_db.get("/health")
    assert health_resp.status_code == 200
    health_data = health_resp.json()
    assert health_data["status"] == "healthy"
    assert health_data["model_loaded"] is True
    assert health_data["database_connected"] is True
    assert health_data["model_name"] == "LogisticRegression"
    assert health_data["feature_count"] == 12


def test_swagger_docs_and_openapi_available(client_with_test_db):
    docs_resp = client_with_test_db.get("/docs")
    assert docs_resp.status_code == 200
    assert "Swagger UI" in docs_resp.text

    openapi_resp = client_with_test_db.get("/openapi.json")
    assert openapi_resp.status_code == 200
    paths = openapi_resp.json()["paths"]
    assert "/predict" in paths
    assert "/predictions" in paths


def test_predict_matches_direct_model_inference_and_persists_history(client_with_test_db):
    df = load_raw_dataset(RAW_DATA_PATH)
    splits = make_stratified_splits(df, track="A")
    sample_test = splits.X_test.head(5)
    direct_preds = predict_wellbeing_risk(sample_test)

    created_ids = []
    for i in range(len(sample_test)):
        raw_record = sample_test.iloc[i].to_dict()
        resp = client_with_test_db.post("/predict", json=raw_record)
        assert resp.status_code == 200
        body = resp.json()
        assert body["predicted_label"] == int(direct_preds.iloc[i]["predicted_label"])
        assert body["predicted_probability"] == pytest.approx(
            float(direct_preds.iloc[i]["predicted_probability"]), abs=1e-12
        )
        assert body["model_name"] == "LogisticRegression"
        assert isinstance(body["prediction_id"], int)
        assert body["created_at"]
        created_ids.append(body["prediction_id"])

    # Verify GET /predictions returns stored records in newest-first order and respects limit
    hist_resp = client_with_test_db.get("/predictions?limit=3")
    assert hist_resp.status_code == 200
    hist_data = hist_resp.json()
    assert hist_data["count"] == 3
    assert [item["id"] for item in hist_data["predictions"]] == list(reversed(created_ids[-3:]))


def test_predict_accepts_snake_case_payload_and_matches_direct(client_with_test_db):
    payload = _valid_payload()
    raw_df = pd.DataFrame(
        [
            {
                "Gender": payload["gender"],
                "Age": payload["age"],
                "City": payload["city"],
                "Academic Pressure": payload["academic_pressure"],
                "CGPA": payload["cgpa"],
                "Study Satisfaction": payload["study_satisfaction"],
                "Sleep Duration": payload["sleep_duration"],
                "Dietary Habits": payload["dietary_habits"],
                "Degree": payload["degree"],
                "Work/Study Hours": payload["work_study_hours"],
                "Financial Stress": payload["financial_stress"],
                "Family History of Mental Illness": payload["family_history_of_mental_illness"],
            }
        ]
    )
    direct = predict_wellbeing_risk(raw_df).iloc[0]

    resp = client_with_test_db.post("/predict", json=payload)
    assert resp.status_code == 200
    body = resp.json()
    assert body["predicted_label"] == int(direct["predicted_label"])
    assert body["predicted_probability"] == pytest.approx(float(direct["predicted_probability"]), abs=1e-12)


@pytest.mark.parametrize(
    "mutator",
    [
        lambda p: p.pop("age"),
        lambda p: p.update({"age": "not_a_number"}),
        lambda p: p.update({"cgpa": 12.5}),
        lambda p: p.update({"financial_stress": 0.0}),
        lambda p: p.update({"sleep_duration": "10 hours"}),
        lambda p: p.update({"city": "   "}),
        lambda p: p.update({"unknown_extra": 123}),
    ],
)
def test_predict_rejects_invalid_inputs_with_422(client_with_test_db, mutator):
    payload = _valid_payload()
    mutator(payload)
    resp = client_with_test_db.post("/predict", json=payload)
    assert resp.status_code == 422


def test_endpoints_return_503_when_database_not_configured(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("POSTGRES_DB", raising=False)
    monkeypatch.delenv("POSTGRES_USER", raising=False)
    monkeypatch.delenv("POSTGRES_PASSWORD", raising=False)

    app.dependency_overrides.clear()
    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["model_loaded"] is True
        assert health.json()["database_connected"] is False
        assert health.json()["status"] == "degraded"

        pred_resp = client.post("/predict", json=_valid_payload())
        assert pred_resp.status_code == 503

        list_resp = client.get("/predictions")
        assert list_resp.status_code == 503
