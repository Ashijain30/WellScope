"""FastAPI application exposing the saved WellScope Track A model with PostgreSQL history."""

from contextlib import asynccontextmanager
from datetime import datetime
import logging
import os
import time
from typing import Any, Literal

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from pydantic import AliasChoices, BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import text
from sqlalchemy.orm import Session, sessionmaker

from src.config import MODEL_METADATA_PATH, TRACK_A_MODEL_PATH
from src.database import PredictionHistory, create_db_engine, get_db, init_db
from src.explainability import explain_local_predictions
from src.predict import load_model_artifact

EDUCATIONAL_DISCLAIMER = (
    "Educational analytical output based on self-reported survey data; "
    "not intended for clinical diagnosis or medical advice."
)
DEFAULT_CORS_ORIGINS = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
]
logger = logging.getLogger(__name__)


def get_cors_origins() -> list[str]:
    """Resolve allowed CORS origins from WELLSCOPE_CORS_ORIGINS or safe local defaults."""
    raw = os.getenv("WELLSCOPE_CORS_ORIGINS", "").strip()
    if not raw:
        return list(DEFAULT_CORS_ORIGINS)
    if raw == "*":
        return ["*"]
    return [origin.strip().rstrip("/") for origin in raw.split(",") if origin.strip()]


class WellbeingPredictionRequest(BaseModel):
    """Validated student lifestyle and academic input payload for Track A inference."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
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
        },
    )

    gender: Literal["Male", "Female"] = Field(
        validation_alias=AliasChoices("gender", "Gender"),
        description="Self-reported gender ('Male' or 'Female').",
    )
    age: float = Field(
        ge=15.0,
        le=100.0,
        validation_alias=AliasChoices("age", "Age"),
        description="Age in years (15 to 100).",
    )
    city: str = Field(
        min_length=1,
        max_length=100,
        validation_alias=AliasChoices("city", "City"),
        description="City name (unseen/rare cities are handled safely by the saved encoder).",
    )
    academic_pressure: float = Field(
        ge=0.0,
        le=5.0,
        validation_alias=AliasChoices("academic_pressure", "Academic Pressure"),
        description="Academic pressure rating (0 to 5).",
    )
    cgpa: float = Field(
        ge=0.0,
        le=10.0,
        validation_alias=AliasChoices("cgpa", "CGPA"),
        description="Cumulative Grade Point Average on a 0 to 10 scale.",
    )
    study_satisfaction: float = Field(
        ge=0.0,
        le=5.0,
        validation_alias=AliasChoices("study_satisfaction", "Study Satisfaction"),
        description="Study satisfaction rating (0 to 5).",
    )
    sleep_duration: Literal["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours", "Others"] = Field(
        validation_alias=AliasChoices("sleep_duration", "Sleep Duration"),
        description="Reported daily sleep bracket.",
    )
    dietary_habits: Literal["Unhealthy", "Moderate", "Healthy", "Others"] = Field(
        validation_alias=AliasChoices("dietary_habits", "Dietary Habits"),
        description="Self-reported dietary habit category.",
    )
    degree: str = Field(
        min_length=1,
        max_length=100,
        validation_alias=AliasChoices("degree", "Degree"),
        description="Current degree or educational level (e.g., 'Class 12', 'B.Tech', 'MSc', 'PhD').",
    )
    work_study_hours: float = Field(
        ge=0.0,
        le=24.0,
        validation_alias=AliasChoices("work_study_hours", "Work/Study Hours"),
        description="Daily work or study hours (0 to 24).",
    )
    financial_stress: float = Field(
        ge=1.0,
        le=5.0,
        validation_alias=AliasChoices("financial_stress", "Financial Stress"),
        description="Financial stress rating (1 to 5).",
    )
    family_history_of_mental_illness: Literal["Yes", "No"] = Field(
        validation_alias=AliasChoices("family_history_of_mental_illness", "Family History of Mental Illness"),
        description="Family history of mental illness ('Yes' or 'No').",
    )

    @field_validator("city", "degree")
    @classmethod
    def check_non_blank_text(cls, value: str) -> str:
        """Reject whitespace-only strings without silently altering valid inputs."""
        if not value.strip():
            raise ValueError("Field must not be blank or whitespace-only.")
        return value

    def to_raw_dataframe(self) -> pd.DataFrame:
        """Convert validated fields into a 1-row DataFrame matching the saved pipeline's raw columns."""
        record = {
            "Gender": self.gender,
            "Age": self.age,
            "City": self.city,
            "Academic Pressure": self.academic_pressure,
            "CGPA": self.cgpa,
            "Study Satisfaction": self.study_satisfaction,
            "Sleep Duration": self.sleep_duration,
            "Dietary Habits": self.dietary_habits,
            "Degree": self.degree,
            "Work/Study Hours": self.work_study_hours,
            "Financial Stress": self.financial_stress,
            "Family History of Mental Illness": self.family_history_of_mental_illness,
        }
        return pd.DataFrame([record])


class WelcomeResponse(BaseModel):
    """Response schema for the root welcome endpoint."""

    message: str
    project: str
    docs_url: str
    health_url: str
    predictions_url: str
    disclaimer: str


class HealthResponse(BaseModel):
    """Response schema for model and database readiness checks."""

    status: str
    model_loaded: bool
    database_connected: bool
    model_name: str | None = None
    model_version: str | None = None
    decision_threshold: float | None = None
    calibration_method: str | None = None
    feature_count: int | None = None
    dataset_sha256: str | None = None


class WellbeingPredictionResponse(BaseModel):
    """Response schema returned by POST /predict."""

    prediction_id: int
    predicted_label: int
    predicted_probability: float
    risk_indicator: str
    model_name: str
    model_version: str = "2.0.0"
    decision_threshold: float = 0.40
    inference_latency_ms: float | None = None
    top_explanations: list[dict[str, Any]] | None = None
    created_at: datetime
    disclaimer: str


class LocalExplanationResponse(BaseModel):
    """Read-only response schema returned by POST /explain."""

    predicted_label: int
    predicted_probability: float
    decision_threshold: float
    model_name: str
    model_version: str
    intercept_log_odds: float
    reconstructed_logit: float
    logit_reconstruction_error: float
    contributions: list[dict[str, Any]]
    disclaimer: str


class PredictionHistoryItem(BaseModel):
    """Serialized prediction record returned by GET /predictions."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    gender: str
    age: float
    city: str
    academic_pressure: float
    cgpa: float
    study_satisfaction: float
    sleep_duration: str
    dietary_habits: str
    degree: str
    work_study_hours: float
    financial_stress: float
    family_history_of_mental_illness: str
    predicted_label: int
    predicted_probability: float
    model_name: str
    created_at: datetime


class PredictionHistoryListResponse(BaseModel):
    """Paginated/limited prediction history wrapper."""

    count: int
    predictions: list[PredictionHistoryItem]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Load saved Track A pipeline and initialize PostgreSQL table on server startup."""
    app.state.pipeline = None
    app.state.metadata = None
    app.state.load_error = None
    try:
        pipeline, metadata = load_model_artifact(TRACK_A_MODEL_PATH, MODEL_METADATA_PATH)
        app.state.pipeline = pipeline
        app.state.metadata = metadata
    except Exception as exc:
        logger.exception("Failed to load Track A model artifact on startup (%s).", type(exc).__name__)
        app.state.load_error = "Saved model artifact is unavailable."

    app.state.db_engine = None
    app.state.session_factory = None
    app.state.db_connected = False
    app.state.db_error = None
    try:
        engine = create_db_engine()
        init_db(engine)
        app.state.db_engine = engine
        app.state.session_factory = sessionmaker(bind=engine, autoflush=False, autocommit=False)
        app.state.db_connected = True
    except Exception as exc:
        logger.warning("Database connection unavailable during startup (%s).", type(exc).__name__)
        app.state.db_error = "Database connection is not configured or unavailable."

    try:
        yield
    finally:
        if app.state.db_engine is not None:
            app.state.db_engine.dispose()


app = FastAPI(
    title="WellScope – Explainable Student Well-Being Analytics API",
    description=(
        "Educational REST API serving the validated WellScope 2.0 Track A Logistic Regression pipeline "
        "with closed-form local explanations and PostgreSQL prediction history logging."
    ),
    version="2.0.0",
    lifespan=lifespan,
)

cors_origin_regex = os.getenv("WELLSCOPE_CORS_ORIGIN_REGEX", r"https://.*\.streamlit\.app").strip() or None
app.add_middleware(
    CORSMiddleware,
    allow_origins=get_cors_origins(),
    allow_origin_regex=cors_origin_regex,
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


@app.get("/", response_model=WelcomeResponse, tags=["General"])
def read_root() -> WelcomeResponse:
    """Return an API welcome message and navigation links."""
    return WelcomeResponse(
        message="Welcome to the WellScope Lifestyle & Mental Well-Being Analytics API.",
        project="WellScope – Lifestyle & Mental Well-Being Analytics",
        docs_url="/docs",
        health_url="/health",
        predictions_url="/predictions",
        disclaimer=EDUCATIONAL_DISCLAIMER,
    )


@app.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check(request: Request) -> HealthResponse:
    """Confirm API health, saved Track A model readiness, and database connectivity."""
    pipeline = getattr(request.app.state, "pipeline", None)
    metadata = getattr(request.app.state, "metadata", None)
    model_ok = pipeline is not None and metadata is not None

    db_ok = False
    if get_db in request.app.dependency_overrides:
        db_ok = True
    else:
        session_factory = getattr(request.app.state, "session_factory", None)
        if session_factory is not None:
            try:
                with session_factory() as session:
                    session.execute(text("SELECT 1"))
                db_ok = True
            except Exception:
                db_ok = False

    track_a = metadata["track_a_primary"] if metadata else None
    cal_info = track_a.get("calibration", {}) if track_a else {}
    return HealthResponse(
        status="healthy" if (model_ok and db_ok) else "degraded",
        model_loaded=model_ok,
        database_connected=db_ok,
        model_name=track_a["selected_model"] if track_a else None,
        model_version=(track_a.get("model_version") or metadata.get("model_version")) if (track_a and metadata) else None,
        decision_threshold=float(track_a.get("decision_threshold", 0.5)) if track_a else None,
        calibration_method=cal_info.get("method") if cal_info else None,
        feature_count=len(track_a["raw_input_features"]) if track_a else None,
        dataset_sha256=metadata.get("dataset_sha256") if metadata else None,
    )


@app.post("/predict", response_model=WellbeingPredictionResponse, tags=["Prediction"])
def predict(
    payload: WellbeingPredictionRequest,
    request: Request,
    db: Session = Depends(get_db),
) -> WellbeingPredictionResponse:
    """Validate inputs, predict via the saved Track A pipeline, and store history in PostgreSQL."""
    pipeline = getattr(request.app.state, "pipeline", None)
    metadata = getattr(request.app.state, "metadata", None)
    if pipeline is None or metadata is None:
        detail = getattr(request.app.state, "load_error", None) or "Saved model artifact is not loaded."
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)

    track_a = metadata["track_a_primary"]
    required_cols = track_a["raw_input_features"]
    input_df = payload.to_raw_dataframe()[required_cols]

    t0 = time.perf_counter()
    threshold = float(track_a.get("decision_threshold", 0.5))
    probability = float(pipeline.predict_proba(input_df)[:, 1][0])
    predicted_label = int(probability >= threshold)
    local_exp = explain_local_predictions(pipeline, input_df)[0]
    latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

    model_name = track_a["selected_model"]
    model_version = str(track_a.get("model_version") or metadata.get("model_version", "2.0.0"))
    risk_indicator = (
        "Elevated Self-Reported Risk Indicator"
        if predicted_label == 1
        else "Lower Self-Reported Risk Indicator"
    )

    record = PredictionHistory(
        gender=payload.gender,
        age=payload.age,
        city=payload.city,
        academic_pressure=payload.academic_pressure,
        cgpa=payload.cgpa,
        study_satisfaction=payload.study_satisfaction,
        sleep_duration=payload.sleep_duration,
        dietary_habits=payload.dietary_habits,
        degree=payload.degree,
        work_study_hours=payload.work_study_hours,
        financial_stress=payload.financial_stress,
        family_history_of_mental_illness=payload.family_history_of_mental_illness,
        predicted_label=predicted_label,
        predicted_probability=probability,
        model_name=model_name,
    )
    try:
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception as exc:
        db.rollback()
        logger.warning("Failed to persist prediction record (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Failed to persist prediction record to database.",
        ) from exc

    return WellbeingPredictionResponse(
        prediction_id=record.id,
        predicted_label=predicted_label,
        predicted_probability=probability,
        risk_indicator=risk_indicator,
        model_name=model_name,
        model_version=model_version,
        decision_threshold=threshold,
        inference_latency_ms=latency_ms,
        top_explanations=local_exp["contributions"][:6],
        created_at=record.created_at,
        disclaimer=EDUCATIONAL_DISCLAIMER,
    )


@app.post("/explain", response_model=LocalExplanationResponse, tags=["Prediction"])
def explain_prediction(
    payload: WellbeingPredictionRequest,
    request: Request,
) -> LocalExplanationResponse:
    """Compute non-persisting prediction and exact closed-form log-odds feature contributions."""
    pipeline = getattr(request.app.state, "pipeline", None)
    metadata = getattr(request.app.state, "metadata", None)
    if pipeline is None or metadata is None:
        detail = getattr(request.app.state, "load_error", None) or "Saved model artifact is not loaded."
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=detail)

    track_a = metadata["track_a_primary"]
    input_df = payload.to_raw_dataframe()[track_a["raw_input_features"]]
    threshold = float(track_a.get("decision_threshold", 0.5))
    exp = explain_local_predictions(pipeline, input_df)[0]
    prob = float(exp["model_probability"])

    return LocalExplanationResponse(
        predicted_label=int(prob >= threshold),
        predicted_probability=prob,
        decision_threshold=threshold,
        model_name=track_a["selected_model"],
        model_version=str(track_a.get("model_version") or metadata.get("model_version", "2.0.0")),
        intercept_log_odds=float(exp["intercept_log_odds"]),
        reconstructed_logit=float(exp["reconstructed_logit"]),
        logit_reconstruction_error=float(exp["logit_reconstruction_error"]),
        contributions=exp["contributions"],
        disclaimer=EDUCATIONAL_DISCLAIMER,
    )


@app.get("/predictions", response_model=PredictionHistoryListResponse, tags=["Prediction"])
def list_predictions(
    limit: int = Query(default=20, ge=1, le=100, description="Maximum number of recent records to return."),
    db: Session = Depends(get_db),
) -> PredictionHistoryListResponse:
    """Retrieve stored prediction records ordered from newest to oldest."""
    records = (
        db.query(PredictionHistory)
        .order_by(PredictionHistory.created_at.desc(), PredictionHistory.id.desc())
        .limit(limit)
        .all()
    )
    items = [PredictionHistoryItem.model_validate(row) for row in records]
    return PredictionHistoryListResponse(count=len(items), predictions=items)
