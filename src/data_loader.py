"""Data loading and stratified splitting utilities for WellScope."""

from dataclasses import dataclass
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import (
    EXCLUDED_COMMON_COLUMNS,
    RANDOM_SEED,
    RAW_DATA_PATH,
    SUICIDAL_THOUGHTS_COLUMN,
    TARGET_COLUMN,
    TEST_SIZE,
    VAL_SIZE_WITHIN_DEV,
)


@dataclass(frozen=True)
class DatasetSplits:
    """Container holding stratified train, validation, and untouched test splits."""

    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    train_indices: np.ndarray
    val_indices: np.ndarray
    test_indices: np.ndarray


def compute_sha256(file_path: Path = RAW_DATA_PATH) -> str:
    """Compute SHA-256 fingerprint of a dataset file without modifying it."""
    digest = hashlib.sha256()
    with open(file_path, "rb") as handle:
        for chunk in iter(lambda: handle.read(8192), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_raw_dataset(file_path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the immutable raw CSV dataset and validate the target column."""
    if not file_path.exists():
        raise FileNotFoundError(f"Raw dataset not found at: {file_path}")
    df = pd.read_csv(file_path)
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Expected target column '{TARGET_COLUMN}' not found in dataset.")
    return df


def prepare_track_inputs(df: pd.DataFrame, track: str = "A") -> tuple[pd.DataFrame, pd.Series]:
    """Separate predictors and target for Track A (no suicidal thoughts) or Track B (benchmark)."""
    track_upper = track.upper()
    if track_upper not in {"A", "B"}:
        raise ValueError("track must be 'A' or 'B'.")

    drop_cols = list(EXCLUDED_COMMON_COLUMNS) + [TARGET_COLUMN]
    if track_upper == "A":
        drop_cols.append(SUICIDAL_THOUGHTS_COLUMN)

    missing_cols = [c for c in drop_cols if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing expected columns: {missing_cols}")

    X = df.drop(columns=drop_cols).copy()
    y = df[TARGET_COLUMN].astype(int).copy()
    return X, y


def make_stratified_splits(
    df: pd.DataFrame,
    track: str = "A",
    test_size: float = TEST_SIZE,
    val_size_within_dev: float = VAL_SIZE_WITHIN_DEV,
    random_state: int = RANDOM_SEED,
) -> DatasetSplits:
    """Create deterministic stratified 64/16/20 train/val/test splits shared across tracks."""
    X, y = prepare_track_inputs(df, track=track)
    all_idx = np.arange(len(df))

    dev_idx, test_idx = train_test_split(
        all_idx,
        test_size=test_size,
        stratify=y,
        random_state=random_state,
    )
    train_idx, val_idx = train_test_split(
        dev_idx,
        test_size=val_size_within_dev,
        stratify=y.iloc[dev_idx],
        random_state=random_state,
    )

    return DatasetSplits(
        X_train=X.iloc[train_idx].reset_index(drop=True),
        X_val=X.iloc[val_idx].reset_index(drop=True),
        X_test=X.iloc[test_idx].reset_index(drop=True),
        y_train=y.iloc[train_idx].reset_index(drop=True),
        y_val=y.iloc[val_idx].reset_index(drop=True),
        y_test=y.iloc[test_idx].reset_index(drop=True),
        train_indices=train_idx,
        val_indices=val_idx,
        test_indices=test_idx,
    )
