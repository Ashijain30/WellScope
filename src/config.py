"""Configuration constants for the WellScope Phase 3 ML pipeline."""

import os
from pathlib import Path

# Avoid Windows loky physical-core subprocess lookup hangs in restricted environments.
os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "Student Depression Dataset.csv"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

TRACK_A_MODEL_PATH = ARTIFACTS_DIR / "wellscope_track_a_model.joblib"
TRACK_B_BENCHMARK_PATH = ARTIFACTS_DIR / "wellscope_track_b_benchmark.joblib"
MODEL_METADATA_PATH = ARTIFACTS_DIR / "model_metadata.json"

RANDOM_SEED = 42
TEST_SIZE = 0.20
VAL_SIZE_WITHIN_DEV = 0.20  # 0.80 * 0.20 = 0.16 validation, 0.64 train, 0.20 test
CV_FOLDS = 5

TARGET_COLUMN = "Depression"
SUICIDAL_THOUGHTS_COLUMN = "Have you ever had suicidal thoughts ?"
EXCLUDED_COMMON_COLUMNS = ("id", "Work Pressure", "Job Satisfaction", "Profession")

ZERO_SENTINEL_COLUMNS = ("Academic Pressure", "Study Satisfaction", "CGPA")

SLEEP_HOURS_MAP = {
    "Less than 5 hours": 4.0,
    "5-6 hours": 5.5,
    "7-8 hours": 7.5,
    "More than 8 hours": 8.5,
}

DIET_QUALITY_MAP = {
    "Unhealthy": 0.0,
    "Moderate": 1.0,
    "Healthy": 2.0,
}

BINARY_YES_NO_MAP = {"No": 0.0, "Yes": 1.0}

DEGREE_TIER_MAP = {
    "Class 12": "Class 12",
    "B.Ed": "Undergraduate",
    "B.Com": "Undergraduate",
    "B.Arch": "Undergraduate",
    "BCA": "Undergraduate",
    "B.Tech": "Undergraduate",
    "BHM": "Undergraduate",
    "BSc": "Undergraduate",
    "B.Pharm": "Undergraduate",
    "MBBS": "Undergraduate",
    "BBA": "Undergraduate",
    "LLB": "Undergraduate",
    "BE": "Undergraduate",
    "BA": "Undergraduate",
    "MSc": "Postgraduate",
    "MCA": "Postgraduate",
    "M.Tech": "Postgraduate",
    "M.Ed": "Postgraduate",
    "M.Com": "Postgraduate",
    "M.Pharm": "Postgraduate",
    "MD": "Postgraduate",
    "MBA": "Postgraduate",
    "MA": "Postgraduate",
    "LLM": "Postgraduate",
    "MHM": "Postgraduate",
    "ME": "Postgraduate",
    "PhD": "Doctorate",
    "Others": "Other",
}

NUMERIC_FEATURES_BASE = [
    "Age",
    "CGPA",
    "Work/Study Hours",
    "Academic Pressure",
    "Study Satisfaction",
    "Financial Stress",
    "sleep_hours_approx",
    "is_short_sleep",
    "diet_quality_score",
    "family_history_flag",
    "combined_stress_index",
    "pressure_satisfaction_gap",
]

NUMERIC_FEATURES_V2 = [
    "Age",
    "CGPA",
    "Work/Study Hours",
    "Academic Pressure",
    "Study Satisfaction",
    "Financial Stress",
    "family_history_flag",
]

NOMINAL_FEATURES = ["Gender", "City", "degree_tier"]
NOMINAL_FEATURES_V2 = ["Gender", "City", "degree_tier", "Sleep Duration", "Dietary Habits"]
