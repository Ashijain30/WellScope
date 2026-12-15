"""Scikit-learn preprocessing and unified model pipeline builders for WellScope."""

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import NOMINAL_FEATURES, NOMINAL_FEATURES_V2, NUMERIC_FEATURES_BASE, NUMERIC_FEATURES_V2
from src.feature_engineering import WellScopeFeatureEngineer


def build_preprocessor(
    scale_numeric: bool = False,
    include_suicidal_thoughts: bool = False,
    feature_mode: str = "v1",
) -> ColumnTransformer:
    """Build a ColumnTransformer with training-only imputation, rare-category pooling, and optional scaling."""
    if feature_mode not in {"v1", "v2"}:
        raise ValueError("feature_mode must be 'v1' or 'v2'.")
    numeric_cols = list(NUMERIC_FEATURES_V2 if feature_mode == "v2" else NUMERIC_FEATURES_BASE)
    nominal_cols = list(NOMINAL_FEATURES_V2 if feature_mode == "v2" else NOMINAL_FEATURES)
    if include_suicidal_thoughts:
        numeric_cols.append("suicidal_thoughts_flag")

    numeric_steps = [("imputer", SimpleImputer(strategy="median"))]
    if scale_numeric:
        numeric_steps.append(("scaler", StandardScaler()))
    numeric_pipeline = Pipeline(steps=numeric_steps)

    nominal_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=20,
                    sparse_output=False,
                ),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", nominal_pipeline, nominal_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(
    estimator,
    scale_numeric: bool = False,
    include_suicidal_thoughts: bool = False,
    feature_mode: str = "v1",
) -> Pipeline:
    """Combine feature engineering, ColumnTransformer preprocessing, and estimator into one Pipeline."""
    return Pipeline(
        steps=[
            (
                "feature_engineering",
                WellScopeFeatureEngineer(
                    include_suicidal_thoughts=include_suicidal_thoughts,
                    feature_mode=feature_mode,
                ),
            ),
            (
                "preprocessor",
                build_preprocessor(
                    scale_numeric=scale_numeric,
                    include_suicidal_thoughts=include_suicidal_thoughts,
                    feature_mode=feature_mode,
                ),
            ),
            ("classifier", estimator),
        ]
    )
