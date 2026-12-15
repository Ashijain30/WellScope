"""Local-first MLflow experiment tracking utilities for WellScope 2.0 training & benchmarks.

Keep MLflow completely decoupled from inference paths (`src/predict.py`, `src/api.py`)
so runtime prediction serving has zero tracking overhead.
"""

import json
import os
from pathlib import Path

import joblib
import mlflow
from mlflow.tracking import MlflowClient

from src.config import ARTIFACTS_DIR, PROJECT_ROOT, RANDOM_SEED, RAW_DATA_PATH
from src.data_loader import compute_sha256

DEFAULT_MLRUNS_DIR = PROJECT_ROOT / "mlruns"
BENCHMARK_EXPERIMENT = "wellscope-v2-model-benchmark"
PRODUCTION_EXPERIMENT = "wellscope-v2-production-candidate"


def get_local_tracking_uri(mlruns_dir: Path = DEFAULT_MLRUNS_DIR) -> str:
    """Return a clean SQLite tracking URI stored under local `mlruns/` (excluded from Git)."""
    mlruns_dir.mkdir(parents=True, exist_ok=True)
    db_path = (mlruns_dir / "mlflow.db").resolve().as_posix()
    return f"sqlite:///{db_path}"


def configure_mlflow(experiment_name: str, mlruns_dir: Path = DEFAULT_MLRUNS_DIR) -> str:
    """Set local SQLite MLflow tracking URI and target experiment."""
    os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
    uri = get_local_tracking_uri(mlruns_dir)
    mlflow.set_tracking_uri(uri)
    client = MlflowClient(tracking_uri=uri)
    existing = client.get_experiment_by_name(experiment_name)
    if existing is None:
        artifact_root = (mlruns_dir / "artifacts").resolve().as_uri()
        client.create_experiment(experiment_name, artifact_location=artifact_root)
    mlflow.set_experiment(experiment_name)
    return uri


def log_phase4_and_phase5_experiments(
    mlruns_dir: Path = DEFAULT_MLRUNS_DIR,
    candidates_dir: Path = ARTIFACTS_DIR / "v2_candidates",
    figures_dir: Path = PROJECT_ROOT / "reports" / "figures",
) -> dict:
    """Log all Phase 4 candidate benchmarks and the locked Phase 5 candidate into local MLflow."""
    summary_path = candidates_dir / "phase4_benchmark_summary.json"
    rel_path = candidates_dir / "phase5_reliability_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"Missing Phase 4 benchmark summary: {summary_path}")

    with open(summary_path, "r", encoding="utf-8") as handle:
        p4_data = json.load(handle)

    p5_data = {}
    if rel_path.exists():
        with open(rel_path, "r", encoding="utf-8") as handle:
            p5_data = json.load(handle)

    dataset_sha = compute_sha256(RAW_DATA_PATH) if RAW_DATA_PATH.exists() else "unavailable"
    uri = configure_mlflow(BENCHMARK_EXPERIMENT, mlruns_dir=mlruns_dir)

    logged_benchmark_runs = []
    for row in p4_data.get("benchmarks", []):
        model_name = row["model"]
        run_name = f"{model_name}_v2"
        with mlflow.start_run(run_name=run_name) as run:
            mlflow.set_tags(
                {
                    "model_family": row["family"],
                    "feature_set": p4_data.get("feature_mode", "v2"),
                    "model_version": "2.0.0",
                    "dataset_sha256": dataset_sha,
                    "eval_scope": "dev_17856_cv5_and_val_4464",
                }
            )
            params_dict = json.loads(row.get("best_params", "{}"))
            mlflow.log_params(
                {
                    "model_type": model_name,
                    "feature_mode": p4_data.get("feature_mode", "v2"),
                    "random_seed": p4_data.get("random_seed", RANDOM_SEED),
                    "train_rows": p4_data.get("train_rows", 17856),
                    "val_rows": p4_data.get("val_rows", 4464),
                    **{k.replace("classifier__", ""): v for k, v in params_dict.items()},
                }
            )
            metric_keys = [
                "train_roc_auc",
                "cv_roc_auc",
                "cv_roc_auc_std",
                "overfit_gap",
                "cv_pr_auc",
                "cv_accuracy",
                "cv_precision",
                "cv_recall",
                "cv_f1",
                "cv_balanced_acc",
                "cv_log_loss",
                "cv_brier",
                "val_roc_auc",
                "val_pr_auc",
                "val_accuracy",
                "val_balanced_acc",
                "val_precision",
                "val_recall",
                "val_f1",
                "val_log_loss",
                "val_brier",
                "fit_time_sec",
                "tune_time_sec",
            ]
            mlflow.log_metrics({k: float(row[k]) for k in metric_keys if k in row})

            cand_path = candidates_dir / f"{model_name}_v2.joblib"
            if cand_path.exists():
                mlflow.log_artifact(str(cand_path), artifact_path="model_pipeline")

            logged_benchmark_runs.append({"model": model_name, "run_id": run.info.run_id})

    # Log the finalized Phase 5/6 candidate run with calibration, threshold, and figures
    configure_mlflow(PRODUCTION_EXPERIMENT, mlruns_dir=mlruns_dir)
    selected_name = p5_data.get("selected_model", "LogisticRegression")
    selected_thr = float(p5_data.get("selected_threshold", 0.40))
    holdout = p5_data.get("previously_inspected_holdout_metrics", {})

    with mlflow.start_run(run_name="WellScope_v2_Selected_Production") as prod_run:
        mlflow.set_tags(
            {
                "model_version": "2.0.0",
                "selected_model": selected_name,
                "calibration": p5_data.get("calibration_method", "none"),
                "feature_set": "v2 (54 full-rank features, Cat Sleep & Diet)",
                "dataset_sha256": dataset_sha,
            }
        )
        mlflow.log_params(
            {
                "model_type": selected_name,
                "feature_mode": "v2",
                "calibration_method": p5_data.get("calibration_method", "none"),
                "decision_threshold": selected_thr,
                "random_seed": RANDOM_SEED,
                "penalty": "l2",
                "C": 0.03,
            }
        )
        # Log validation threshold metrics + holdout parity metrics clearly prefixed
        val_row = next(r for r in p4_data["benchmarks"] if r["model"] == selected_name)
        prod_metrics = {
            "cv_roc_auc": float(val_row["cv_roc_auc"]),
            "cv_log_loss": float(val_row["cv_log_loss"]),
            "val_roc_auc": float(val_row["val_roc_auc"]),
            "val_pr_auc": float(val_row["val_pr_auc"]),
            "val_log_loss": float(val_row["val_log_loss"]),
            "val_brier": float(val_row["val_brier"]),
            "fit_time_sec": float(val_row["fit_time_sec"]),
        }
        for t_row in p5_data.get("threshold_sweep", []):
            if abs(float(t_row["threshold"]) - selected_thr) < 1e-6:
                prod_metrics.update(
                    {
                        "val_thr_accuracy": float(t_row["val_accuracy"]),
                        "val_thr_balanced_acc": float(t_row["val_balanced_acc"]),
                        "val_thr_precision": float(t_row["val_precision"]),
                        "val_thr_recall": float(t_row["val_recall"]),
                        "val_thr_f1": float(t_row["val_f1"]),
                    }
                )
        for hk in ("roc_auc", "pr_auc", "accuracy", "balanced_accuracy", "precision", "recall", "f1", "log_loss", "brier_score", "ece_10"):
            if hk in holdout:
                prod_metrics[f"prior_holdout_{hk}"] = float(holdout[hk])

        mlflow.log_metrics(prod_metrics)
        lr_cand = candidates_dir / f"{selected_name}_v2.joblib"
        if lr_cand.exists():
            # Verify loadable before logging
            _ = joblib.load(lr_cand)
            mlflow.log_artifact(str(lr_cand), artifact_path="production_candidate")
        if summary_path.exists():
            mlflow.log_artifact(str(summary_path), artifact_path="reports_json")
        if rel_path.exists():
            mlflow.log_artifact(str(rel_path), artifact_path="reports_json")
        if figures_dir.exists():
            mlflow.log_artifacts(str(figures_dir), artifact_path="figures")

        prod_run_id = prod_run.info.run_id

    client = MlflowClient(tracking_uri=uri)
    return {
        "tracking_uri": uri,
        "experiments": [e.name for e in client.search_experiments() if e.name != "Default"],
        "benchmark_runs_logged": len(logged_benchmark_runs),
        "production_run_id": prod_run_id,
    }


if __name__ == "__main__":
    summary = log_phase4_and_phase5_experiments()
    print("MLflow local tracking completed:")
    print(json.dumps(summary, indent=2))
