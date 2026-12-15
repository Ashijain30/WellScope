"""Unit tests for model pipeline training, evaluation metrics, and artifact inference."""

import json

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

from src.config import RAW_DATA_PATH, TRACK_A_MODEL_PATH
from src.data_loader import load_raw_dataset, make_stratified_splits
from src.evaluate import compute_classification_metrics, evaluate_fitted_model
from src.predict import predict_wellbeing_risk
from src.preprocessing import build_model_pipeline


def test_pipeline_fit_and_evaluation_on_stratified_sample():
    df = load_raw_dataset(RAW_DATA_PATH).sample(n=600, random_state=42).reset_index(drop=True)
    splits = make_stratified_splits(df, track="A")

    for estimator, scale in [
        (LogisticRegression(max_iter=500, random_state=42), True),
        (XGBClassifier(n_estimators=20, max_depth=3, eval_metric="logloss", random_state=42), False),
    ]:
        pipe = build_model_pipeline(estimator, scale_numeric=scale, include_suicidal_thoughts=False)
        pipe.fit(splits.X_train, splits.y_train)
        eval_res = evaluate_fitted_model(pipe, splits.X_val, splits.y_val)
        m = eval_res["metrics"]

        assert 0.0 <= m["roc_auc"] <= 1.0
        assert 0.0 <= m["f1"] <= 1.0
        assert (m["tn"] + m["fp"] + m["fn"] + m["tp"]) == len(splits.y_val)
        assert np.all((eval_res["y_proba"] >= 0.0) & (eval_res["y_proba"] <= 1.0))


def test_compute_classification_metrics_exact():
    y_true = np.array([0, 0, 1, 1])
    y_pred = np.array([0, 1, 0, 1])
    y_proba = np.array([0.1, 0.6, 0.4, 0.9])
    m = compute_classification_metrics(y_true, y_pred, y_proba)

    assert m["tn"] == 1 and m["fp"] == 1 and m["fn"] == 1 and m["tp"] == 1
    assert m["accuracy"] == 0.5
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5


def test_saved_artifact_prediction_roundtrip(tmp_path):
    df = load_raw_dataset(RAW_DATA_PATH).sample(n=300, random_state=42).reset_index(drop=True)
    splits = make_stratified_splits(df, track="A")

    pipe = build_model_pipeline(LogisticRegression(max_iter=500, random_state=42), scale_numeric=True)
    pipe.fit(splits.X_train, splits.y_train)

    model_path = tmp_path / "test_model.joblib"
    meta_path = tmp_path / "test_meta.json"
    joblib.dump(pipe, model_path)
    with open(meta_path, "w", encoding="utf-8") as handle:
        json.dump({"track_a_primary": {"raw_input_features": list(splits.X_train.columns)}}, handle)

    preds = predict_wellbeing_risk(splits.X_test.head(5), model_path=model_path, metadata_path=meta_path)
    assert list(preds.columns) == ["predicted_label", "predicted_probability"]
    assert len(preds) == 5
    assert set(preds["predicted_label"]).issubset({0, 1})
    assert ((preds["predicted_probability"] >= 0.0) & (preds["predicted_probability"] <= 1.0)).all()


def test_persisted_production_artifact_if_present():
    if not TRACK_A_MODEL_PATH.exists():
        return
    df = load_raw_dataset(RAW_DATA_PATH)
    splits = make_stratified_splits(df, track="A")
    preds = predict_wellbeing_risk(splits.X_test.head(10))
    assert len(preds) == 10
    assert ((preds["predicted_probability"] >= 0.0) & (preds["predicted_probability"] <= 1.0)).all()
