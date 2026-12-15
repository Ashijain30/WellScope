"""Promote the Phase 4-6 validated LogisticRegression_v2 pipeline to production artifacts cleanly."""

from datetime import datetime, timezone
import json

import joblib
import numpy as np
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import precision_recall_curve, roc_curve

from src.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    MODEL_METADATA_PATH,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    TRACK_A_MODEL_PATH,
    VAL_SIZE_WITHIN_DEV,
)
from src.data_loader import compute_sha256, load_raw_dataset, make_stratified_splits
from src.explainability import compute_global_coefficients_table

V1_BASELINE_METADATA_PATH = ARTIFACTS_DIR / "v1_baseline" / "model_metadata.json"
V2_CANDIDATES_DIR = ARTIFACTS_DIR / "v2_candidates"


def _downsample_curve(x_arr: np.ndarray, y_arr: np.ndarray, max_points: int = 80) -> dict:
    if len(x_arr) <= max_points:
        idx = np.arange(len(x_arr))
    else:
        idx = np.unique(np.linspace(0, len(x_arr) - 1, max_points, dtype=int))
    return {"x": [round(float(v), 5) for v in x_arr[idx]], "y": [round(float(v), 5) for v in y_arr[idx]]}


def build_and_save_v2_production_artifacts() -> dict:
    """Assemble validated v2 Track A pipeline + complete metadata (preserving v1 baseline metrics)."""
    model_cand_path = V2_CANDIDATES_DIR / "LogisticRegression_v2.joblib"
    p4_path = V2_CANDIDATES_DIR / "phase4_benchmark_summary.json"
    p5_path = V2_CANDIDATES_DIR / "phase5_reliability_summary.json"
    if not (model_cand_path.exists() and p4_path.exists() and p5_path.exists()):
        raise FileNotFoundError("Phase 4/5 candidate files missing; run Phases 4-5 notebooks first.")

    v2_pipe = joblib.load(model_cand_path)
    with open(p4_path, "r", encoding="utf-8") as f:
        p4_data = json.load(f)
    with open(p5_path, "r", encoding="utf-8") as f:
        p5_data = json.load(f)

    v1_meta = {}
    if V1_BASELINE_METADATA_PATH.exists():
        with open(V1_BASELINE_METADATA_PATH, "r", encoding="utf-8") as f:
            v1_meta = json.load(f)

    dataset_sha = compute_sha256(RAW_DATA_PATH)
    df = load_raw_dataset(RAW_DATA_PATH)
    splits = make_stratified_splits(df, track="A")
    X_train, y_train = splits.X_train, splits.y_train
    X_val, y_val = splits.X_val, splits.y_val

    selected_threshold = float(p5_data["selected_threshold"])
    val_proba = v2_pipe.predict_proba(X_val)[:, 1]
    fpr, tpr, _ = roc_curve(y_val, val_proba)
    pr_prec, pr_rec, _ = precision_recall_curve(y_val, val_proba)
    frac_pos, mean_pred = calibration_curve(y_val, val_proba, n_bins=10, strategy="uniform")

    # Compute validation permutation importance cleanly
    perm_res = permutation_importance(v2_pipe, X_val, y_val, scoring="roc_auc", n_repeats=15, random_state=RANDOM_SEED, n_jobs=1)
    perm_table = sorted(
        [
            {
                "feature": col,
                "roc_auc_drop_mean": round(float(m), 5),
                "roc_auc_drop_std": round(float(s), 5),
            }
            for col, m, s in zip(X_val.columns, perm_res.importances_mean, perm_res.importances_std)
        ],
        key=lambda r: r["roc_auc_drop_mean"],
        reverse=True,
    )

    coef_df = compute_global_coefficients_table(v2_pipe, X_train)
    top_weights = (
        coef_df[~coef_df["transformed_feature"].str.startswith("City_")]
        .head(16)[["transformed_feature", "raw_group", "coef_log_odds", "odds_ratio", "or_ci_low", "or_ci_high"]]
        .round(4)
        .to_dict(orient="records")
    )

    lr_bench = next(r for r in p4_data["benchmarks"] if r["model"] == "LogisticRegression")
    val_thr_row = next(r for r in p5_data["threshold_sweep"] if abs(float(r["threshold"]) - selected_threshold) < 1e-6)
    holdout = p5_data["previously_inspected_holdout_metrics"]

    fe_step = v2_pipe.named_steps["feature_engineering"]
    prep_step = v2_pipe.named_steps["preprocessor"]

    metadata = {
        "project": "WellScope — Explainable Student Well-being Analytics",
        "model_version": "2.0.0",
        "phase": "WellScope 2.0 Production Release",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": "data/raw/Student Depression Dataset.csv",
        "dataset_sha256": dataset_sha,
        "dataset_rows": int(len(df)),
        "target_column": TARGET_COLUMN,
        "random_seed": RANDOM_SEED,
        "split_strategy": {
            "train_rows": int(len(X_train)),
            "val_rows": int(len(X_val)),
            "test_rows": int(len(splits.X_test)),
            "development_rows": int(len(X_train) + len(X_val)),
            "test_size": TEST_SIZE,
            "val_size_within_dev": VAL_SIZE_WITHIN_DEV,
            "cv_folds": CV_FOLDS,
            "test_partition_note": "Previously inspected in WellScope v1; WellScope 2.0 feature selection, tuning, calibration, and thresholding used only the 22,320 development rows.",
        },
        "track_a_primary": {
            "selected_model": "LogisticRegression",
            "model_version": "2.0.0",
            "feature_mode": "v2",
            "decision_threshold": selected_threshold,
            "calibration": {
                "method": "none",
                "reason": "Uncalibrated L2 Logistic Regression matches Platt sigmoid within 0.00026 Log Loss on Validation (Brier 0.14020, ECE 0.01444) while preserving exact closed-form log-odds interpretability.",
            },
            "raw_input_features": list(X_train.columns),
            "engineered_features": list(fe_step.output_features_),
            "preprocessed_feature_count": int(len(prep_step.get_feature_names_out())),
            "best_params": json.loads(lr_bench["best_params"]),
            "cv_metrics": {
                "roc_auc_mean": float(lr_bench["cv_roc_auc"]),
                "roc_auc_std": float(lr_bench["cv_roc_auc_std"]),
                "overfit_gap": float(lr_bench["overfit_gap"]),
                "pr_auc_mean": float(lr_bench["cv_pr_auc"]),
                "log_loss_mean": float(lr_bench["cv_log_loss"]),
                "brier_mean": float(lr_bench["cv_brier"]),
            },
            "val_metrics": {
                "roc_auc": float(lr_bench["val_roc_auc"]),
                "pr_auc": float(lr_bench["val_pr_auc"]),
                "log_loss": float(lr_bench["val_log_loss"]),
                "brier_score": float(lr_bench["val_brier"]),
                "accuracy": float(val_thr_row["val_accuracy"]),
                "balanced_accuracy": float(val_thr_row["val_balanced_acc"]),
                "precision": float(val_thr_row["val_precision"]),
                "recall": float(val_thr_row["val_recall"]),
                "f1": float(val_thr_row["val_f1"]),
                "threshold": selected_threshold,
                "tn": int(val_thr_row["tn"]),
                "fp": int(val_thr_row["fp"]),
                "fn": int(val_thr_row["fn"]),
                "tp": int(val_thr_row["tp"]),
            },
            "test_metrics": {
                "split_note": "Previously inspected v1 holdout split (n=5,581), evaluated once post-lock",
                "roc_auc": float(holdout["roc_auc"]),
                "pr_auc": float(holdout["pr_auc"]),
                "accuracy": float(holdout["accuracy"]),
                "balanced_accuracy": float(holdout["balanced_accuracy"]),
                "precision": float(holdout["precision"]),
                "recall": float(holdout["recall"]),
                "f1": float(holdout["f1"]),
                "log_loss": float(holdout["log_loss"]),
                "brier_score": float(holdout["brier_score"]),
                "ece_10": float(holdout["ece_10"]),
                "tn": int(holdout["tn"]),
                "fp": int(holdout["fp"]),
                "fn": int(holdout["fn"]),
                "tp": int(holdout["tp"]),
            },
            "artifact_path": str(TRACK_A_MODEL_PATH.relative_to(TRACK_A_MODEL_PATH.parent.parent)),
        },
        "v1_historical_baseline": v1_meta.get("track_a_primary", {}).get("test_metrics", {}),
        "track_b_benchmark": v1_meta.get("track_b_benchmark", {}),
        "evaluation_summaries": {
            "model_comparison": p4_data["benchmarks"],
            "calibration_comparison": p5_data["calibration_comparison"],
            "threshold_sweep": p5_data["threshold_sweep"],
            "val_roc_curve": _downsample_curve(fpr, tpr),
            "val_pr_curve": _downsample_curve(pr_rec, pr_prec),
            "val_calibration_curve": {
                "mean_predicted": [round(float(v), 5) for v in mean_pred],
                "fraction_positive": [round(float(v), 5) for v in frac_pos],
            },
            "val_confusion_matrix": p5_data["val_confusion_matrix"],
            "global_permutation_importance": perm_table,
            "top_global_weights": top_weights,
        },
    }

    joblib.dump(v2_pipe, TRACK_A_MODEL_PATH)
    with open(MODEL_METADATA_PATH, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    return metadata


if __name__ == "__main__":
    meta = build_and_save_v2_production_artifacts()
    print(f"Promoted v2 artifact -> {TRACK_A_MODEL_PATH}")
    print(f"Model version: {meta['model_version']} | Threshold: {meta['track_a_primary']['decision_threshold']}")
    print(f"Val ROC-AUC: {meta['track_a_primary']['val_metrics']['roc_auc']:.5f} | Val F1@0.40: {meta['track_a_primary']['val_metrics']['f1']:.5f}")
