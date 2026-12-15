"""Model training, hyperparameter tuning, and artifact persistence for WellScope."""

from datetime import datetime, timezone
import json
from pathlib import Path
import time

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    ARTIFACTS_DIR,
    CV_FOLDS,
    MODEL_METADATA_PATH,
    RANDOM_SEED,
    RAW_DATA_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
    TRACK_A_MODEL_PATH,
    TRACK_B_BENCHMARK_PATH,
    VAL_SIZE_WITHIN_DEV,
)
from src.data_loader import compute_sha256, load_raw_dataset, make_stratified_splits
from src.evaluate import cross_validate_pipeline, evaluate_fitted_model
from src.preprocessing import build_model_pipeline


def get_candidate_specs(random_state: int = RANDOM_SEED) -> list[dict]:
    """Return baseline and gradient-boosted model configurations with tuning grids."""
    return [
        {
            "name": "LogisticRegression",
            "category": "Baseline (Linear)",
            "scale_numeric": True,
            "estimator": LogisticRegression(max_iter=1000, random_state=random_state),
            "tune": True,
            "param_distributions": {
                "classifier__C": [0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0],
            },
        },
        {
            "name": "DecisionTree",
            "category": "Baseline (Tree)",
            "scale_numeric": False,
            "estimator": DecisionTreeClassifier(max_depth=6, min_samples_leaf=20, random_state=random_state),
            "tune": False,
            "param_distributions": {},
        },
        {
            "name": "RandomForest",
            "category": "Baseline (Ensemble)",
            "scale_numeric": False,
            "estimator": RandomForestClassifier(
                n_estimators=150,
                max_depth=12,
                min_samples_leaf=10,
                random_state=random_state,
                n_jobs=1,
            ),
            "tune": True,
            "param_distributions": {
                "classifier__n_estimators": [100, 150, 200],
                "classifier__max_depth": [8, 12, 16, None],
                "classifier__min_samples_leaf": [5, 10, 20, 35],
                "classifier__max_features": ["sqrt", 0.3],
            },
        },
        {
            "name": "HistGradientBoosting",
            "category": "Advanced (Boosting)",
            "scale_numeric": False,
            "estimator": HistGradientBoostingClassifier(
                max_iter=150,
                max_depth=6,
                learning_rate=0.05,
                random_state=random_state,
            ),
            "tune": True,
            "param_distributions": {
                "classifier__max_iter": [100, 150, 200],
                "classifier__max_depth": [3, 4, 6, 8],
                "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "classifier__min_samples_leaf": [15, 25, 50],
                "classifier__l2_regularization": [0.0, 0.1, 1.0, 5.0],
            },
        },
        {
            "name": "XGBoost",
            "category": "Advanced (Boosting)",
            "scale_numeric": False,
            "estimator": XGBClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                eval_metric="logloss",
                random_state=random_state,
                n_jobs=1,
            ),
            "tune": True,
            "param_distributions": {
                "classifier__n_estimators": [100, 150, 200],
                "classifier__max_depth": [3, 4, 5, 6],
                "classifier__learning_rate": [0.03, 0.05, 0.08, 0.1],
                "classifier__subsample": [0.7, 0.8, 0.9, 1.0],
                "classifier__colsample_bytree": [0.7, 0.8, 0.9, 1.0],
                "classifier__min_child_weight": [1, 3, 5, 10],
                "classifier__reg_lambda": [0.5, 1.0, 2.0, 5.0],
            },
        },
    ]


def benchmark_candidates(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv: StratifiedKFold,
    include_suicidal_thoughts: bool = False,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, dict]:
    """Cross-validate all candidate models on Train and evaluate on Validation."""
    rows = []
    fitted_models = {}

    for spec in get_candidate_specs(random_state=random_state):
        pipe = build_model_pipeline(
            estimator=spec["estimator"],
            scale_numeric=spec["scale_numeric"],
            include_suicidal_thoughts=include_suicidal_thoughts,
        )
        cv_stats = cross_validate_pipeline(pipe, X_train, y_train, cv=cv)

        t0 = time.perf_counter()
        pipe.fit(X_train, y_train)
        fit_time = time.perf_counter() - t0

        val_eval = evaluate_fitted_model(pipe, X_val, y_val)
        vm = val_eval["metrics"]
        fitted_models[spec["name"]] = pipe

        rows.append(
            {
                "model": spec["name"],
                "category": spec["category"],
                "cv_roc_auc": cv_stats["cv_roc_auc_mean"],
                "cv_roc_auc_std": cv_stats["cv_roc_auc_std"],
                "train_roc_auc": cv_stats["train_roc_auc_mean"],
                "cv_f1": cv_stats["cv_f1_mean"],
                "cv_recall": cv_stats["cv_recall_mean"],
                "val_accuracy": vm["accuracy"],
                "val_precision": vm["precision"],
                "val_recall": vm["recall"],
                "val_f1": vm["f1"],
                "val_roc_auc": vm["roc_auc"],
                "val_pr_auc": vm["pr_auc"],
                "fit_time_sec": fit_time,
            }
        )

    return pd.DataFrame(rows).sort_values(by="val_roc_auc", ascending=False).reset_index(drop=True), fitted_models


def tune_promising_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    cv: StratifiedKFold,
    include_suicidal_thoughts: bool = False,
    n_iter: int = 6,
    random_state: int = RANDOM_SEED,
) -> tuple[pd.DataFrame, dict, dict]:
    """Run RandomizedSearchCV (3-fold inner CV) then score best estimators on 5-fold CV & Validation."""
    rows = []
    tuned_models = {}
    best_params_by_model = {}
    search_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=random_state)

    for spec in get_candidate_specs(random_state=random_state):
        if not spec["tune"]:
            continue

        print(f"  -> Tuning {spec['name']}...", flush=True)
        base_pipe = build_model_pipeline(
            estimator=spec["estimator"],
            scale_numeric=spec["scale_numeric"],
            include_suicidal_thoughts=include_suicidal_thoughts,
        )
        param_space = spec["param_distributions"]
        total_combos = 1
        for vals in param_space.values():
            total_combos *= len(vals)
        search_iter = min(n_iter, total_combos)

        search = RandomizedSearchCV(
            estimator=base_pipe,
            param_distributions=param_space,
            n_iter=search_iter,
            scoring="roc_auc",
            cv=search_cv,
            random_state=random_state,
            n_jobs=1,
            refit=True,
        )

        t0 = time.perf_counter()
        search.fit(X_train, y_train)
        search_time = time.perf_counter() - t0

        best_pipe = search.best_estimator_
        cv_stats = cross_validate_pipeline(best_pipe, X_train, y_train, cv=cv)
        val_eval = evaluate_fitted_model(best_pipe, X_val, y_val)
        vm = val_eval["metrics"]

        tuned_models[spec["name"]] = best_pipe
        best_params_by_model[spec["name"]] = search.best_params_

        rows.append(
            {
                "model": f"{spec['name']} (Tuned)",
                "base_model": spec["name"],
                "cv_roc_auc": cv_stats["cv_roc_auc_mean"],
                "cv_roc_auc_std": cv_stats["cv_roc_auc_std"],
                "train_roc_auc": cv_stats["train_roc_auc_mean"],
                "cv_f1": cv_stats["cv_f1_mean"],
                "cv_recall": cv_stats["cv_recall_mean"],
                "val_accuracy": vm["accuracy"],
                "val_precision": vm["precision"],
                "val_recall": vm["recall"],
                "val_f1": vm["f1"],
                "val_roc_auc": vm["roc_auc"],
                "val_pr_auc": vm["pr_auc"],
                "search_time_sec": search_time,
            }
        )

    return (
        pd.DataFrame(rows).sort_values(by="val_roc_auc", ascending=False).reset_index(drop=True),
        tuned_models,
        best_params_by_model,
    )


def select_best_model_name(tuned_df: pd.DataFrame) -> str:
    """Select final model balancing ROC-AUC, F1, Recall, and small train-CV gap."""
    ranked = tuned_df.copy()
    ranked["overfit_gap"] = (ranked["train_roc_auc"] - ranked["cv_roc_auc"]).clip(lower=0.0)
    # Composite selection check: prioritize val_roc_auc and val_f1 while penalizing overfitting > 0.02
    ranked["selection_score"] = ranked["val_roc_auc"] + 0.25 * ranked["val_f1"] + 0.15 * ranked["val_recall"] - 0.5 * ranked["overfit_gap"]
    best_row = ranked.sort_values(by="selection_score", ascending=False).iloc[0]
    return str(best_row["base_model"])


def save_artifacts(
    track_a_pipeline,
    track_b_pipeline,
    metadata: dict,
    track_a_path: Path = TRACK_A_MODEL_PATH,
    track_b_path: Path = TRACK_B_BENCHMARK_PATH,
    metadata_path: Path = MODEL_METADATA_PATH,
) -> None:
    """Persist fitted pipelines and metadata JSON to the artifacts directory."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(track_a_pipeline, track_a_path)
    if track_b_pipeline is not None:
        joblib.dump(track_b_pipeline, track_b_path)
    with open(metadata_path, "w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def run_phase3_training(verbose: bool = True) -> dict:
    """Execute the full Phase 3 training, tuning, test evaluation, and artifact saving workflow."""
    dataset_sha256 = compute_sha256(RAW_DATA_PATH)
    df = load_raw_dataset(RAW_DATA_PATH)

    splits_a = make_stratified_splits(df, track="A")
    splits_b = make_stratified_splits(df, track="B")
    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_SEED)

    # Track A: Primary Lifestyle/Academic Models
    if verbose:
        print("[1/4] Benchmarking Track A baselines (5-fold CV + Validation)...", flush=True)
    baseline_a, _ = benchmark_candidates(
        splits_a.X_train, splits_a.y_train, splits_a.X_val, splits_a.y_val, cv=cv, include_suicidal_thoughts=False
    )
    if verbose:
        print("[2/4] Tuning Track A promising models (RandomizedSearchCV)...", flush=True)
    tuned_a, tuned_models_a, best_params_a = tune_promising_models(
        splits_a.X_train, splits_a.y_train, splits_a.X_val, splits_a.y_val, cv=cv, include_suicidal_thoughts=False
    )
    selected_name = select_best_model_name(tuned_a)
    final_track_a_model = tuned_models_a[selected_name]

    # Track B: Controlled Benchmark (same split, same tuning protocol)
    if verbose:
        print("[3/4] Benchmarking Track B baselines (5-fold CV + Validation)...", flush=True)
    baseline_b, _ = benchmark_candidates(
        splits_b.X_train, splits_b.y_train, splits_b.X_val, splits_b.y_val, cv=cv, include_suicidal_thoughts=True
    )
    if verbose:
        print("[4/4] Tuning Track B promising models (RandomizedSearchCV)...", flush=True)
    tuned_b, tuned_models_b, best_params_b = tune_promising_models(
        splits_b.X_train, splits_b.y_train, splits_b.X_val, splits_b.y_val, cv=cv, include_suicidal_thoughts=True
    )
    selected_name_b = select_best_model_name(tuned_b)
    final_track_b_model = tuned_models_b[selected_name_b]

    # One-time final evaluation on untouched test set
    test_eval_a = evaluate_fitted_model(final_track_a_model, splits_a.X_test, splits_a.y_test)
    test_eval_b = evaluate_fitted_model(final_track_b_model, splits_b.X_test, splits_b.y_test)

    engineered_features_a = list(final_track_a_model.named_steps["feature_engineering"].output_features_)
    preprocessed_features_a = list(final_track_a_model.named_steps["preprocessor"].get_feature_names_out())

    metadata = {
        "project": "WellScope - Lifestyle & Mental Well-Being Analytics",
        "phase": "Phase 3",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_path": "data/raw/Student Depression Dataset.csv",
        "dataset_sha256": dataset_sha256,
        "dataset_rows": int(len(df)),
        "target_column": TARGET_COLUMN,
        "random_seed": RANDOM_SEED,
        "split_strategy": {
            "train_rows": int(len(splits_a.X_train)),
            "val_rows": int(len(splits_a.X_val)),
            "test_rows": int(len(splits_a.X_test)),
            "test_size": TEST_SIZE,
            "val_size_within_dev": VAL_SIZE_WITHIN_DEV,
            "cv_folds": CV_FOLDS,
        },
        "track_a_primary": {
            "selected_model": selected_name,
            "raw_input_features": list(splits_a.X_train.columns),
            "engineered_features": engineered_features_a,
            "preprocessed_feature_count": len(preprocessed_features_a),
            "best_params": best_params_a[selected_name],
            "val_metrics": tuned_a.loc[tuned_a["base_model"] == selected_name].iloc[0].to_dict(),
            "test_metrics": test_eval_a["metrics"],
            "artifact_path": str(TRACK_A_MODEL_PATH.relative_to(TRACK_A_MODEL_PATH.parent.parent)),
        },
        "track_b_benchmark": {
            "selected_model": selected_name_b,
            "raw_input_features": list(splits_b.X_train.columns),
            "best_params": best_params_b[selected_name_b],
            "val_metrics": tuned_b.loc[tuned_b["base_model"] == selected_name_b].iloc[0].to_dict(),
            "test_metrics": test_eval_b["metrics"],
            "artifact_path": str(TRACK_B_BENCHMARK_PATH.relative_to(TRACK_B_BENCHMARK_PATH.parent.parent)),
        },
    }

    save_artifacts(final_track_a_model, final_track_b_model, metadata)

    return {
        "baseline_a": baseline_a,
        "tuned_a": tuned_a,
        "best_params_a": best_params_a,
        "selected_name_a": selected_name,
        "test_eval_a": test_eval_a,
        "baseline_b": baseline_b,
        "tuned_b": tuned_b,
        "best_params_b": best_params_b,
        "selected_name_b": selected_name_b,
        "test_eval_b": test_eval_b,
        "metadata": metadata,
    }


if __name__ == "__main__":
    summary = run_phase3_training()
    print("=== Track A Baseline (CV + Validation) ===")
    print(summary["baseline_a"].round(4).to_string(index=False))
    print("\n=== Track A Tuned (CV + Validation) ===")
    print(summary["tuned_a"].round(4).to_string(index=False))
    print(f"\nSelected Track A Final Model: {summary['selected_name_a']}")
    print("Track A Untouched Test Metrics:", summary["test_eval_a"]["metrics"])
    print("\n=== Track B Benchmark Tuned (CV + Validation) ===")
    print(summary["tuned_b"].round(4).to_string(index=False))
    print(f"\nSelected Track B Benchmark Model: {summary['selected_name_b']}")
    print("Track B Untouched Test Metrics:", summary["test_eval_b"]["metrics"])
