"""Comprehensive WellScope 2.0 tests for v2 features, calibration, explainability, API v2, and MLflow."""

import json
import sys

from fastapi.testclient import TestClient
import joblib
import numpy as np
import pytest
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss
from sqlalchemy.orm import sessionmaker
from streamlit.testing.v1 import AppTest

from dashboard.api_client import WellScopeAPIClient, load_model_metadata
from dashboard.components.charts import (
    build_calibration_chart,
    build_confusion_matrix_chart,
    build_global_importance_chart,
    build_local_explanation_chart,
    build_model_comparison_chart,
    build_roc_pr_curves_chart,
    build_threshold_tradeoff_chart,
)
from src.api import app
from src.config import MODEL_METADATA_PATH, RAW_DATA_PATH, TRACK_A_MODEL_PATH
from src.data_loader import load_raw_dataset, make_stratified_splits
from src.database import create_db_engine, get_db, init_db
from src.experiment_tracking import get_local_tracking_uri
from src.explainability import compute_global_coefficients_table
from src.feature_engineering import WellScopeFeatureEngineer
from src.predict import explain_wellbeing_risk, load_model_artifact, predict_wellbeing_risk
from src.preprocessing import build_model_pipeline


def _sample_v2_payload() -> dict:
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


def test_feature_mode_v2_eliminates_collinearity_and_preserves_full_rank():
    df = load_raw_dataset(RAW_DATA_PATH).sample(n=800, random_state=42).reset_index(drop=True)
    splits = make_stratified_splits(df, track="A")

    fe_v2 = WellScopeFeatureEngineer(include_suicidal_thoughts=False, feature_mode="v2")
    X_tr_fe = fe_v2.fit_transform(splits.X_train)

    assert "combined_stress_index" not in X_tr_fe.columns
    assert "pressure_satisfaction_gap" not in X_tr_fe.columns
    assert "sleep_hours_approx" not in X_tr_fe.columns
    assert "Sleep Duration" in X_tr_fe.columns
    assert "Dietary Habits" in X_tr_fe.columns

    complete_num = X_tr_fe[fe_v2.numeric_features_].dropna().to_numpy()
    assert complete_num.shape[1] == 7
    assert np.linalg.matrix_rank(complete_num) == 7


def test_predict_applies_metadata_decision_threshold_and_calibration(tmp_path):
    df = load_raw_dataset(RAW_DATA_PATH).sample(n=500, random_state=42).reset_index(drop=True)
    splits = make_stratified_splits(df, track="A")

    base_pipe = build_model_pipeline(LogisticRegression(C=0.1, max_iter=500), scale_numeric=True, feature_mode="v2")
    base_pipe.fit(splits.X_train, splits.y_train)

    # Verify calibration wrapper integrates cleanly without NaNs or out-of-range probabilities
    cal_pipe = CalibratedClassifierCV(base_pipe, cv=3, method="sigmoid")
    cal_pipe.fit(splits.X_train, splits.y_train)
    cal_probs = cal_pipe.predict_proba(splits.X_val)[:, 1]
    assert np.all((cal_probs >= 0.0) & (cal_probs <= 1.0))
    assert 0.0 < brier_score_loss(splits.y_val, cal_probs) < 0.30

    # Verify custom decision_threshold in metadata controls predicted_label cleanly
    model_path = tmp_path / "m_v2.joblib"
    meta_low_thr = tmp_path / "meta_low.json"
    meta_high_thr = tmp_path / "meta_high.json"
    joblib.dump(base_pipe, model_path)

    sample = splits.X_val.head(15)
    for meta_p, thr in [(meta_low_thr, 0.25), (meta_high_thr, 0.75)]:
        with open(meta_p, "w", encoding="utf-8") as handle:
            json.dump(
                {
                    "track_a_primary": {
                        "raw_input_features": list(splits.X_train.columns),
                        "decision_threshold": thr,
                    }
                },
                handle,
            )

    preds_low = predict_wellbeing_risk(sample, model_path=model_path, metadata_path=meta_low_thr)
    preds_high = predict_wellbeing_risk(sample, model_path=model_path, metadata_path=meta_high_thr)
    assert np.allclose(preds_low["predicted_probability"], preds_high["predicted_probability"])
    assert (preds_low["predicted_label"] == (preds_low["predicted_probability"] >= 0.25).astype(int)).all()
    assert (preds_high["predicted_label"] == (preds_high["predicted_probability"] >= 0.75).astype(int)).all()


def test_production_v2_metadata_and_exact_local_explanations():
    pipeline, metadata = load_model_artifact(TRACK_A_MODEL_PATH, MODEL_METADATA_PATH)
    assert metadata["model_version"] == "2.0.0"
    assert metadata["track_a_primary"]["feature_mode"] == "v2"
    assert metadata["track_a_primary"]["decision_threshold"] == pytest.approx(0.40)

    df = load_raw_dataset(RAW_DATA_PATH)
    splits = make_stratified_splits(df, track="A")
    sample = splits.X_val.head(25)

    coef_df = compute_global_coefficients_table(pipeline, splits.X_train.head(500))
    assert len(coef_df) == metadata["track_a_primary"]["preprocessed_feature_count"]
    assert (coef_df["or_ci_low"] <= coef_df["odds_ratio"]).all()
    assert (coef_df["odds_ratio"] <= coef_df["or_ci_high"]).all()

    explanations = explain_wellbeing_risk(sample)
    assert len(explanations) == 25
    for exp in explanations:
        assert exp["logit_reconstruction_error"] < 1e-10
        assert exp["probability_reconstruction_error"] < 1e-10
        assert len(exp["contributions"]) == 12


def test_api_v2_health_explain_and_predict_latency(tmp_path):
    db_file = tmp_path / "api_v2_test.db"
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
        with TestClient(app) as client:
            health = client.get("/health").json()
            assert health["model_version"] == "2.0.0"
            assert health["decision_threshold"] == pytest.approx(0.40)
            assert health["calibration_method"] == "none"

            # /explain is read-only (must not add DB rows)
            exp_resp = client.post("/explain", json=_sample_v2_payload())
            assert exp_resp.status_code == 200
            exp_body = exp_resp.json()
            assert exp_body["logit_reconstruction_error"] < 1e-10
            assert len(exp_body["contributions"]) == 12
            assert client.get("/predictions").json()["count"] == 0

            # /predict records inference latency and top explanations, and persists to DB
            pred_resp = client.post("/predict", json=_sample_v2_payload())
            assert pred_resp.status_code == 200
            pred_body = pred_resp.json()
            assert pred_body["model_version"] == "2.0.0"
            assert pred_body["decision_threshold"] == pytest.approx(0.40)
            assert pred_body["inference_latency_ms"] >= 0.0
            assert len(pred_body["top_explanations"]) == 6
            assert client.get("/predictions").json()["count"] == 1
    finally:
        app.dependency_overrides.clear()
        engine.dispose()


def test_new_v2_dashboard_charts_and_local_explanation_ui(monkeypatch):
    meta = load_model_metadata()
    summaries = meta["evaluation_summaries"]
    val_m = meta["track_a_primary"]["val_metrics"]

    assert len(build_model_comparison_chart(summaries["model_comparison"]).data) == 2
    assert len(
        build_roc_pr_curves_chart(
            summaries["val_roc_curve"], summaries["val_pr_curve"], val_m["roc_auc"], val_m["pr_auc"]
        ).data
    ) >= 2
    assert len(build_calibration_chart(summaries["val_calibration_curve"], val_m["brier_score"]).data) == 2
    assert len(build_threshold_tradeoff_chart(summaries["threshold_sweep"], selected_threshold=0.40).data) == 4
    assert len(build_confusion_matrix_chart(summaries["val_confusion_matrix"], threshold=0.40).data) == 1
    assert len(build_global_importance_chart(summaries["global_permutation_importance"]).data) == 1
    assert len(
        build_local_explanation_chart(
            [
                {"feature": "Academic Pressure", "input_value": "4.0", "log_odds_contribution": 0.72},
                {"feature": "Age", "input_value": "21.0", "log_odds_contribution": -0.35},
            ]
        ).data
    ) == 1

    # Verify Make a Prediction renders local explanation section when API returns top_explanations
    def mock_request(self, method: str, path: str, **kwargs) -> dict:
        if path == "/health":
            return {"status": "healthy", "model_loaded": True, "database_connected": True}
        if path == "/predictions":
            return {"count": 0, "predictions": []}
        if path == "/predict":
            return {
                "prediction_id": 101,
                "predicted_label": 1,
                "predicted_probability": 0.9123,
                "risk_indicator": "Elevated Self-Reported Risk Indicator",
                "model_name": "LogisticRegression",
                "model_version": "2.0.0",
                "decision_threshold": 0.40,
                "inference_latency_ms": 4.2,
                "top_explanations": [
                    {"feature": "Academic Pressure", "input_value": "4.0", "log_odds_contribution": 0.85},
                    {"feature": "Financial Stress", "input_value": "4.0", "log_odds_contribution": 0.52},
                ],
                "created_at": "2026-12-07T06:00:00Z",
                "disclaimer": "Educational analytical output only.",
            }
        raise ValueError(path)

    monkeypatch.setattr(WellScopeAPIClient, "_request", mock_request)
    at = AppTest.from_file("dashboard/app.py", default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("Make a Prediction").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("Local Model Explanation" in m.value for m in at.markdown)


def test_mlflow_tracking_decoupled_from_inference(tmp_path):
    uri = get_local_tracking_uri(tmp_path / "mlruns_isolated")
    assert uri.startswith("sqlite:///")
    # Confirm importing predict/api does not import mlflow at runtime
    assert "src.predict" in sys.modules
    with open("src/predict.py", "r", encoding="utf-8") as f:
        assert "mlflow" not in f.read()
    with open("src/api.py", "r", encoding="utf-8") as f:
        assert "mlflow" not in f.read()
