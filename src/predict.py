"""Inference helper for loading the saved WellScope pipeline artifact."""

import json
from pathlib import Path

import joblib
import pandas as pd

from src.config import MODEL_METADATA_PATH, TRACK_A_MODEL_PATH
from src.explainability import explain_local_predictions


def load_model_artifact(
    model_path: Path = TRACK_A_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> tuple[object, dict]:
    """Load the saved Scikit-learn Pipeline artifact and its JSON metadata."""
    if not model_path.exists():
        raise FileNotFoundError(f"Saved model artifact not found at: {model_path}")
    if not metadata_path.exists():
        raise FileNotFoundError(f"Model metadata not found at: {metadata_path}")

    pipeline = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    return pipeline, metadata


def _prepare_ordered_input(input_df: pd.DataFrame, metadata: dict) -> pd.DataFrame:
    required_cols = metadata["track_a_primary"]["raw_input_features"]
    missing = [col for col in required_cols if col not in input_df.columns]
    if missing:
        raise ValueError(f"Input DataFrame is missing required columns: {missing}")
    return input_df[required_cols].copy()


def predict_wellbeing_risk(
    input_df: pd.DataFrame,
    model_path: Path = TRACK_A_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> pd.DataFrame:
    """Predict self-reported depression indicator probabilities and thresholded labels."""
    pipeline, metadata = load_model_artifact(model_path=model_path, metadata_path=metadata_path)
    ordered_df = _prepare_ordered_input(input_df, metadata)
    threshold = float(metadata.get("track_a_primary", {}).get("decision_threshold", 0.5))
    proba = pipeline.predict_proba(ordered_df)[:, 1]
    preds = (proba >= threshold).astype(int)

    return pd.DataFrame(
        {
            "predicted_label": preds,
            "predicted_probability": proba,
        },
        index=input_df.index,
    )


def explain_wellbeing_risk(
    input_df: pd.DataFrame,
    model_path: Path = TRACK_A_MODEL_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> list[dict]:
    """Return exact closed-form log-odds explanations for raw-schema records."""
    pipeline, metadata = load_model_artifact(model_path=model_path, metadata_path=metadata_path)
    ordered_df = _prepare_ordered_input(input_df, metadata)
    return explain_local_predictions(pipeline, ordered_df)
