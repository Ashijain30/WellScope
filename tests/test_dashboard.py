"""Automated tests for the redesigned WellScope Streamlit dashboard, API client, and Plotly charts."""

import httpx
import pytest
from streamlit.testing.v1 import AppTest

from dashboard.api_client import (
    APIConnectionError,
    APIResponseError,
    WellScopeAPIClient,
    load_model_metadata,
)
from dashboard.components.charts import (
    build_activity_over_time_chart,
    build_class_distribution_chart,
    build_lifestyle_profile_chart,
    build_model_metrics_chart,
    build_probability_gauge,
    build_probability_histogram,
    build_saved_category_breakdown_chart,
)
from dashboard.components.metrics import predictions_to_dataframe


def _sample_records() -> list[dict]:
    return [
        {
            "id": 2,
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
            "predicted_label": 1,
            "predicted_probability": 0.9708,
            "model_name": "LogisticRegression",
            "created_at": "2026-12-04T12:05:00Z",
        },
        {
            "id": 1,
            "gender": "Male",
            "age": 34.0,
            "city": "Lucknow",
            "academic_pressure": 1.0,
            "cgpa": 9.1,
            "study_satisfaction": 4.0,
            "sleep_duration": "7-8 hours",
            "dietary_habits": "Healthy",
            "degree": "B.Com",
            "work_study_hours": 4.0,
            "financial_stress": 1.0,
            "family_history_of_mental_illness": "No",
            "predicted_label": 0,
            "predicted_probability": 0.0124,
            "model_name": "LogisticRegression",
            "created_at": "2026-12-04T12:00:00Z",
        },
    ]


def test_api_client_success_and_limit_validation():
    records = _sample_records()

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={"status": "healthy", "model_loaded": True, "database_connected": True, "model_name": "LogisticRegression"},
            )
        if request.url.path == "/predict":
            return httpx.Response(
                200,
                json={
                    "prediction_id": 3,
                    "predicted_label": 1,
                    "predicted_probability": 0.88,
                    "risk_indicator": "Elevated Self-Reported Risk Indicator",
                    "model_name": "LogisticRegression",
                    "created_at": "2026-12-04T12:10:00Z",
                    "disclaimer": "Educational only.",
                },
            )
        if request.url.path == "/predictions":
            return httpx.Response(200, json={"count": len(records), "predictions": records})
        return httpx.Response(404, json={"detail": "Not found"})

    client = WellScopeAPIClient(base_url="http://testserver", transport=httpx.MockTransport(handler))
    assert client.get_health()["database_connected"] is True
    assert client.predict({"age": 21})["prediction_id"] == 3
    assert client.get_predictions(limit=25)["count"] == 2

    with pytest.raises(ValueError, match="between 1 and 100"):
        client.get_predictions(limit=150)


def test_api_client_handles_errors_and_timeouts():
    def error_handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/predict":
            return httpx.Response(422, json={"detail": "Validation error"})
        if request.url.path == "/predictions":
            return httpx.Response(503, json={"detail": "DB unavailable"})
        raise httpx.ConnectError("Connection refused", request=request)

    client = WellScopeAPIClient(base_url="http://testserver", transport=httpx.MockTransport(error_handler))
    with pytest.raises(APIResponseError) as err422:
        client.predict({})
    assert err422.value.status_code == 422

    with pytest.raises(APIResponseError) as err503:
        client.get_predictions(limit=10)
    assert err503.value.status_code == 503

    with pytest.raises(APIConnectionError):
        client.get_health()

    def timeout_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("Timed out", request=request)

    timeout_client = WellScopeAPIClient(base_url="http://testserver", transport=httpx.MockTransport(timeout_handler))
    with pytest.raises(APIConnectionError, match="Timed out"):
        timeout_client.get_health()


def test_charts_and_dataframe_helpers():
    assert predictions_to_dataframe([]).empty
    df = predictions_to_dataframe(_sample_records())
    assert list(df["risk_class"]) == ["Elevated Risk (1)", "Lower Risk (0)"]
    assert list(df["probability_pct"]) == [97.1, 1.2]

    meta = load_model_metadata()
    test_metrics = meta["track_a_primary"]["test_metrics"]

    assert len(build_model_metrics_chart(test_metrics).data) == 1
    assert len(build_probability_gauge(0.9123, threshold=0.50).data) == 1
    assert len(build_lifestyle_profile_chart(_sample_records()[0]).data) == 1
    assert len(build_class_distribution_chart(df).data) >= 1
    assert len(build_probability_histogram(df, threshold=0.50).data) >= 1
    assert len(build_activity_over_time_chart(df).data) == 1
    assert len(build_saved_category_breakdown_chart(df, "sleep_duration", "Sleep Breakdown").data) == 1


def test_streamlit_all_pages_and_complete_prediction_workflow(monkeypatch):
    stored_records = _sample_records()

    def mock_request(self, method: str, path: str, **kwargs) -> dict:
        if path == "/health":
            return {
                "status": "healthy",
                "model_loaded": True,
                "database_connected": True,
                "model_name": "LogisticRegression",
                "feature_count": 12,
            }
        if path == "/predictions":
            return {"count": len(stored_records), "predictions": stored_records}
        if path == "/predict":
            return {
                "prediction_id": 99,
                "predicted_label": 1,
                "predicted_probability": 0.9123,
                "risk_indicator": "Elevated Self-Reported Risk Indicator",
                "model_name": "LogisticRegression",
                "created_at": "2026-12-04T12:15:00Z",
                "disclaimer": "Educational analytical output only.",
            }
        raise APIResponseError(404, "Not found")

    monkeypatch.setattr(WellScopeAPIClient, "_request", mock_request)

    # 1. Overview: hero, actual test metrics (0.8665, 0.8470, 0.8278), and CTA navigation
    at = AppTest.from_file("dashboard/app.py", default_timeout=30)
    at.run()
    assert not at.exception
    overview_html = " ".join(m.value for m in at.markdown)
    assert "Your well-being matters" in overview_html
    assert "0.8665" in overview_html
    assert "0.8470" in overview_html
    assert "0.8278" in overview_html

    # Click Overview CTA -> switches cleanly to Make a Prediction
    at.button[0].click().run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Make a Prediction"

    # 2. Make a Prediction: submit form and verify 6-part results dashboard
    at.button[0].click().run()
    assert not at.exception
    assert any("Record #99" in s.value for s in at.success)
    result_md = " ".join(m.value for m in at.markdown)
    assert "91.2%" in result_md
    assert "Your Submitted Lifestyle Overview" in result_md
    assert any("Educational Context" in i.value for i in at.info)

    # Navigate from results button -> Prediction History
    view_hist_btn = [b for b in at.button if "View in Prediction History" in b.label][0]
    view_hist_btn.click().run()
    assert not at.exception
    assert at.sidebar.radio[0].value == "Prediction History"

    # 3. Prediction History: table + record detail inspector
    assert len(at.dataframe) == 1
    assert any("Inspect a Saved Record" in m.value for m in at.markdown)

    # 4. Analytics: KPIs & Plotly charts from actual returned fields
    at.sidebar.radio[0].set_value("Analytics").run()
    assert not at.exception
    analytics_md = " ".join(m.value for m in at.markdown)
    assert "Submitted Input Patterns" in analytics_md
    assert any("not** be interpreted as population-level" in i.value or "population-level" in i.value for i in at.info)

    # 5. About WellScope: 19-point project story
    at.sidebar.radio[0].set_value("About WellScope").run()
    assert not at.exception
    about_md = " ".join(m.value for m in at.markdown)
    assert "1. What Is WellScope?" in about_md
    assert "0.8665" in about_md


def test_streamlit_graceful_handling_when_api_offline(monkeypatch):
    def offline_request(self, method: str, path: str, **kwargs) -> dict:
        raise APIConnectionError("Cannot connect to FastAPI at http://127.0.0.1:8000.")

    monkeypatch.setattr(WellScopeAPIClient, "_request", offline_request)

    at = AppTest.from_file("dashboard/app.py", default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.info) >= 1

    for page_name in ["Prediction History", "Analytics", "About WellScope"]:
        at.sidebar.radio[0].set_value(page_name).run()
        assert not at.exception

    at.sidebar.radio[0].set_value("Make a Prediction").run()
    at.button[0].click().run()
    assert not at.exception
    assert any("Service Unavailable" in e.value for e in at.error)


def test_streamlit_rejects_blank_custom_city_before_api_call(monkeypatch):
    called = {"predict": False}

    def mock_request(self, method: str, path: str, **kwargs) -> dict:
        if path == "/health":
            return {"status": "healthy", "model_loaded": True, "database_connected": True}
        if path == "/predictions":
            return {"count": 0, "predictions": []}
        if path == "/predict":
            called["predict"] = True
        return {}

    monkeypatch.setattr(WellScopeAPIClient, "_request", mock_request)

    at = AppTest.from_file("dashboard/app.py", default_timeout=30)
    at.run()
    at.sidebar.radio[0].set_value("Make a Prediction").run()
    # Selectbox order: [0]=Gender, [1]=City, [2]=Degree, [3]=Sleep Duration, [4]=Dietary Habits
    at.selectbox[1].set_value("Other (Custom)").run()
    at.button[0].click().run()

    assert not at.exception
    assert called["predict"] is False
    assert any("valid non-empty City" in e.value for e in at.error)
