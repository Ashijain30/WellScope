"""Unit tests for data splitting, feature engineering, and leakage-free preprocessing."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from src.config import RAW_DATA_PATH, SUICIDAL_THOUGHTS_COLUMN
from src.data_loader import load_raw_dataset, make_stratified_splits
from src.feature_engineering import WellScopeFeatureEngineer
from src.preprocessing import build_model_pipeline, build_preprocessor


def _sample_raw_df() -> pd.DataFrame:
    """Create a minimal raw-schema DataFrame covering edge cases and sentinels."""
    return pd.DataFrame(
        [
            {
                "Gender": "Male",
                "Age": 22.0,
                "City": "Kalyan",
                "Academic Pressure": 0.0,
                "CGPA": 0.0,
                "Study Satisfaction": 0.0,
                "Sleep Duration": "Less than 5 hours",
                "Dietary Habits": "Unhealthy",
                "Degree": "B.Tech",
                "Work/Study Hours": 10.0,
                "Financial Stress": np.nan,
                "Family History of Mental Illness": "Yes",
                SUICIDAL_THOUGHTS_COLUMN: "Yes",
            },
            {
                "Gender": "Female",
                "Age": 26.0,
                "City": "Srinagar",
                "Academic Pressure": 4.0,
                "CGPA": 8.5,
                "Study Satisfaction": 2.0,
                "Sleep Duration": "Others",
                "Dietary Habits": "Others",
                "Degree": "PhD",
                "Work/Study Hours": 6.0,
                "Financial Stress": 3.0,
                "Family History of Mental Illness": "No",
                SUICIDAL_THOUGHTS_COLUMN: "No",
            },
            {
                "Gender": "Male",
                "Age": 19.0,
                "City": "UnknownWeirdCity",
                "Academic Pressure": 2.0,
                "CGPA": 7.0,
                "Study Satisfaction": 5.0,
                "Sleep Duration": "7-8 hours",
                "Dietary Habits": "Healthy",
                "Degree": "Class 12",
                "Work/Study Hours": 4.0,
                "Financial Stress": 1.0,
                "Family History of Mental Illness": "No",
                SUICIDAL_THOUGHTS_COLUMN: "No",
            },
        ]
    )


def test_stratified_splits_shared_across_tracks_and_disjoint():
    df = load_raw_dataset(RAW_DATA_PATH)
    splits_a = make_stratified_splits(df, track="A")
    splits_b = make_stratified_splits(df, track="B")

    assert len(splits_a.X_train) + len(splits_a.X_val) + len(splits_a.X_test) == len(df)
    assert len(splits_a.X_test) == 5581
    assert np.array_equal(splits_a.train_indices, splits_b.train_indices)
    assert np.array_equal(splits_a.val_indices, splits_b.val_indices)
    assert np.array_equal(splits_a.test_indices, splits_b.test_indices)

    # Disjoint index check
    assert len(set(splits_a.train_indices) & set(splits_a.test_indices)) == 0
    assert len(set(splits_a.val_indices) & set(splits_a.test_indices)) == 0

    # Excluded columns & track separation check
    for excluded in ("id", "Work Pressure", "Job Satisfaction", "Profession", "Depression"):
        assert excluded not in splits_a.X_train.columns
        assert excluded not in splits_b.X_train.columns
    assert SUICIDAL_THOUGHTS_COLUMN not in splits_a.X_train.columns
    assert SUICIDAL_THOUGHTS_COLUMN in splits_b.X_train.columns

    # Stratification proportion check
    full_rate = df["Depression"].mean()
    assert abs(splits_a.y_train.mean() - full_rate) < 0.002
    assert abs(splits_a.y_val.mean() - full_rate) < 0.002
    assert abs(splits_a.y_test.mean() - full_rate) < 0.002


def test_feature_engineer_sentinels_and_interactions():
    sample = _sample_raw_df()
    fe_a = WellScopeFeatureEngineer(include_suicidal_thoughts=False)
    out_a = fe_a.fit_transform(sample.drop(columns=[SUICIDAL_THOUGHTS_COLUMN]))

    # Row 0 zero sentinels converted to NaN
    assert np.isnan(out_a.loc[0, "Academic Pressure"])
    assert np.isnan(out_a.loc[0, "CGPA"])
    assert np.isnan(out_a.loc[0, "Study Satisfaction"])
    assert out_a.loc[0, "is_short_sleep"] == 1.0
    assert out_a.loc[0, "degree_tier"] == "Undergraduate"

    # Row 1 'Others' converted to NaN and interactions computed accurately
    assert np.isnan(out_a.loc[1, "sleep_hours_approx"])
    assert np.isnan(out_a.loc[1, "diet_quality_score"])
    assert out_a.loc[1, "degree_tier"] == "Doctorate"
    assert out_a.loc[1, "combined_stress_index"] == pytest.approx(7.0)
    assert out_a.loc[1, "pressure_satisfaction_gap"] == pytest.approx(2.0)

    # Track B includes suicidal_thoughts_flag
    fe_b = WellScopeFeatureEngineer(include_suicidal_thoughts=True)
    out_b = fe_b.fit_transform(sample)
    assert "suicidal_thoughts_flag" in out_b.columns
    assert out_b.loc[0, "suicidal_thoughts_flag"] == 1.0
    assert out_b.loc[1, "suicidal_thoughts_flag"] == 0.0


def test_preprocessor_fits_only_on_train_and_handles_unseen_categories():
    train_df = pd.concat([_sample_raw_df().iloc[[1, 2]]] * 15, ignore_index=True)
    train_df = train_df.drop(columns=[SUICIDAL_THOUGHTS_COLUMN])
    test_df = _sample_raw_df().iloc[[0]].drop(columns=[SUICIDAL_THOUGHTS_COLUMN]).copy()
    test_df["City"] = "BrandNewUnseenCity"

    fe = WellScopeFeatureEngineer(include_suicidal_thoughts=False)
    prep = build_preprocessor(scale_numeric=False, include_suicidal_thoughts=False)

    X_train_fe = fe.fit_transform(train_df)
    X_test_fe = fe.transform(test_df)

    prep.fit(X_train_fe)
    transformed_test = prep.transform(X_test_fe)

    # Train median for Financial Stress across rows [1, 2] is (3.0 + 1.0)/2 = 2.0
    feature_names = list(prep.get_feature_names_out())
    fs_idx = feature_names.index("Financial Stress")
    assert transformed_test[0, fs_idx] == pytest.approx(2.0)

    # Verify full pipeline works with estimator without errors on unseen City
    pipe = build_model_pipeline(LogisticRegression(max_iter=200), scale_numeric=True, include_suicidal_thoughts=False)
    y_train = np.array([0, 1] * 15)
    pipe.fit(train_df, y_train)
    probs = pipe.predict_proba(test_df)[:, 1]
    assert 0.0 <= probs[0] <= 1.0
