"""Evaluation metrics, cross-validation, and curve helpers for WellScope."""

import time

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import cross_validate


def compute_classification_metrics(y_true, y_pred, y_proba) -> dict:
    """Compute core classification, ranking, and confusion-count metrics."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def cross_validate_pipeline(pipeline, X_train, y_train, cv) -> dict:
    """Run stratified cross-validation strictly on the training split."""
    scoring = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "f1",
        "roc_auc": "roc_auc",
    }
    start = time.perf_counter()
    cv_res = cross_validate(
        pipeline,
        X_train,
        y_train,
        cv=cv,
        scoring=scoring,
        return_train_score=True,
        n_jobs=1,
    )
    elapsed = time.perf_counter() - start
    return {
        "cv_accuracy_mean": float(np.mean(cv_res["test_accuracy"])),
        "cv_precision_mean": float(np.mean(cv_res["test_precision"])),
        "cv_recall_mean": float(np.mean(cv_res["test_recall"])),
        "cv_f1_mean": float(np.mean(cv_res["test_f1"])),
        "cv_roc_auc_mean": float(np.mean(cv_res["test_roc_auc"])),
        "cv_roc_auc_std": float(np.std(cv_res["test_roc_auc"])),
        "train_roc_auc_mean": float(np.mean(cv_res["train_roc_auc"])),
        "cv_wall_time_sec": float(elapsed),
        "mean_fit_time_sec": float(np.mean(cv_res["fit_time"])),
    }


def evaluate_fitted_model(fitted_pipeline, X, y) -> dict:
    """Evaluate an already-fitted pipeline on a validation or test split."""
    y_pred = fitted_pipeline.predict(X)
    y_proba = fitted_pipeline.predict_proba(X)[:, 1]
    metrics = compute_classification_metrics(y, y_pred, y_proba)
    cm = confusion_matrix(y, y_pred)
    report = classification_report(y, y_pred, target_names=["No (0)", "Yes (1)"], digits=4)
    fpr, tpr, _ = roc_curve(y, y_proba)
    pr_prec, pr_rec, _ = precision_recall_curve(y, y_proba)

    return {
        "metrics": metrics,
        "confusion_matrix": cm,
        "classification_report": report,
        "y_pred": y_pred,
        "y_proba": y_proba,
        "roc_curve": (fpr, tpr),
        "pr_curve": (pr_prec, pr_rec),
    }
