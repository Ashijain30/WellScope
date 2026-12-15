"""Stateless, leakage-free feature engineering transformer for WellScope."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from src.config import (
    BINARY_YES_NO_MAP,
    DEGREE_TIER_MAP,
    DIET_QUALITY_MAP,
    NOMINAL_FEATURES,
    NOMINAL_FEATURES_V2,
    NUMERIC_FEATURES_BASE,
    NUMERIC_FEATURES_V2,
    SLEEP_HOURS_MAP,
    SUICIDAL_THOUGHTS_COLUMN,
    ZERO_SENTINEL_COLUMNS,
)


class WellScopeFeatureEngineer(BaseEstimator, TransformerMixin):
    """Apply deterministic Phase 1-3-justified transformations without fitting on targets or stats."""

    def __init__(self, include_suicidal_thoughts: bool = False, feature_mode: str = "v1"):
        self.include_suicidal_thoughts = include_suicidal_thoughts
        self.feature_mode = feature_mode

    def fit(self, X: pd.DataFrame, y=None):
        """Validate required raw input columns and record output feature schema."""
        mode = getattr(self, "feature_mode", "v1")
        if mode not in {"v1", "v2"}:
            raise ValueError("feature_mode must be 'v1' or 'v2'.")
        required = {
            "Gender",
            "Age",
            "City",
            "Academic Pressure",
            "CGPA",
            "Study Satisfaction",
            "Sleep Duration",
            "Dietary Habits",
            "Degree",
            "Work/Study Hours",
            "Financial Stress",
            "Family History of Mental Illness",
        }
        if self.include_suicidal_thoughts:
            required.add(SUICIDAL_THOUGHTS_COLUMN)

        missing = sorted(required - set(X.columns))
        if missing:
            raise ValueError(f"Missing required input columns: {missing}")

        if mode == "v2":
            self.numeric_features_ = list(NUMERIC_FEATURES_V2)
            self.nominal_features_ = list(NOMINAL_FEATURES_V2)
        else:
            self.numeric_features_ = list(NUMERIC_FEATURES_BASE)
            self.nominal_features_ = list(NOMINAL_FEATURES)

        if self.include_suicidal_thoughts:
            self.numeric_features_.append("suicidal_thoughts_flag")
        self.output_features_ = self.numeric_features_ + self.nominal_features_
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw student lifestyle inputs into engineered numeric and nominal columns."""
        df = X.copy()
        mode = getattr(self, "feature_mode", "v1")

        # Normalize 0.0 placeholders in academic fields to NaN for median imputation inside CV/train
        for col in ZERO_SENTINEL_COLUMNS:
            df[col] = pd.to_numeric(df[col], errors="coerce").replace(0.0, np.nan)

        for col in ("Age", "Work/Study Hours", "Financial Stress"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

        sleep_str = df["Sleep Duration"].astype(str).str.strip()
        diet_str = df["Dietary Habits"].astype(str).str.strip()
        df["Sleep Duration"] = sleep_str
        df["Dietary Habits"] = diet_str

        df["family_history_flag"] = df["Family History of Mental Illness"].astype(str).str.strip().map(BINARY_YES_NO_MAP)
        df["degree_tier"] = df["Degree"].astype(str).str.strip().map(DEGREE_TIER_MAP).fillna("Other")
        df["Gender"] = df["Gender"].astype(str).str.strip()
        df["City"] = df["City"].astype(str).str.strip()

        if mode == "v1":
            df["sleep_hours_approx"] = sleep_str.map(SLEEP_HOURS_MAP)
            df["is_short_sleep"] = np.where(
                sleep_str == "Less than 5 hours",
                1.0,
                np.where(sleep_str.isin(SLEEP_HOURS_MAP), 0.0, np.nan),
            )
            df["diet_quality_score"] = diet_str.map(DIET_QUALITY_MAP)
            # Interaction features evaluated in v1 (collinear; omitted in v2)
            df["combined_stress_index"] = df["Academic Pressure"] + df["Financial Stress"]
            df["pressure_satisfaction_gap"] = df["Academic Pressure"] - df["Study Satisfaction"]

        if self.include_suicidal_thoughts:
            df["suicidal_thoughts_flag"] = (
                df[SUICIDAL_THOUGHTS_COLUMN].astype(str).str.strip().map(BINARY_YES_NO_MAP)
            )

        return df[self.output_features_]

    def get_feature_names_out(self, input_features=None) -> np.ndarray:
        """Return output feature names for Scikit-learn pipeline introspection."""
        return np.asarray(self.output_features_, dtype=object)
