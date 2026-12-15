"""Mathematically verified global and local explainability utilities for WellScope Logistic Regression pipelines."""

from typing import Any

import numpy as np
import pandas as pd
from scipy import stats
from scipy.special import expit

from src.config import DEGREE_TIER_MAP


def _map_transformed_feature_to_raw_group(feat_name: str) -> str:
    """Map a preprocessed ColumnTransformer feature name cleanly to its raw input concept."""
    if feat_name == "family_history_flag":
        return "Family History of Mental Illness"
    if feat_name.startswith("degree_tier_"):
        return "Degree"
    if feat_name.startswith("Sleep Duration_"):
        return "Sleep Duration"
    if feat_name.startswith("Dietary Habits_"):
        return "Dietary Habits"
    if feat_name.startswith("Gender_"):
        return "Gender"
    if feat_name.startswith("City_"):
        return "City"
    return feat_name


def compute_global_coefficients_table(fitted_pipeline, X_train: pd.DataFrame) -> pd.DataFrame:
    """Extract Logistic Regression weights, Odds Ratios, and Fisher Wald 95% CIs on X_train."""
    fe = fitted_pipeline.named_steps["feature_engineering"]
    prep = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]

    X_proc = prep.transform(fe.transform(X_train))
    feature_names = list(prep.get_feature_names_out())
    coefs = clf.coef_[0]

    # Fisher information matrix covariance for L2 Logistic Regression (approximate Wald SEs on train matrix)
    probs = np.clip(clf.predict_proba(X_proc)[:, 1], 1e-12, 1.0 - 1e-12)
    X_design = np.column_stack([np.ones(len(X_proc)), X_proc])
    weights = probs * (1.0 - probs)
    hessian = X_design.T @ (weights[:, None] * X_design)
    # Add small L2 penalty precision on non-intercept weights matching sklearn objective (C * sum logloss + 0.5 ||w||^2)
    c_reg = float(getattr(clf, "C", 1.0))
    penalty_diag = np.zeros(X_design.shape[1])
    penalty_diag[1:] = 1.0 / max(c_reg, 1e-9)
    hessian += np.diag(penalty_diag)

    cov = np.linalg.pinv(hessian)
    se = np.sqrt(np.maximum(np.diag(cov)[1:], 0.0))
    z_vals = np.divide(coefs, se, out=np.zeros_like(coefs), where=se > 0)
    p_vals = 2.0 * stats.norm.sf(np.abs(z_vals))

    df = pd.DataFrame(
        {
            "transformed_feature": feature_names,
            "raw_group": [_map_transformed_feature_to_raw_group(f) for f in feature_names],
            "coef_log_odds": coefs,
            "se": se,
            "odds_ratio": np.exp(coefs),
            "or_ci_low": np.exp(coefs - 1.959964 * se),
            "or_ci_high": np.exp(coefs + 1.959964 * se),
            "abs_coef": np.abs(coefs),
            "p_wald": p_vals,
        }
    ).sort_values("abs_coef", ascending=False, ignore_index=True)
    return df


def explain_local_predictions(
    fitted_pipeline,
    input_df: pd.DataFrame,
    tolerance: float = 1e-10,
) -> list[dict[str, Any]]:
    """
    Compute exact additive log-odds contributions for raw input rows.

    Verifies mathematically that:
        intercept + sum(grouped_contributions) == decision_function(X_row)
    and expit(reconstructed_logit) == predict_proba(X_row)[:, 1] within tolerance.
    """
    fe = fitted_pipeline.named_steps["feature_engineering"]
    prep = fitted_pipeline.named_steps["preprocessor"]
    clf = fitted_pipeline.named_steps["classifier"]

    X_fe = fe.transform(input_df)
    X_proc = prep.transform(X_fe)
    feature_names = list(prep.get_feature_names_out())
    coefs = clf.coef_[0]
    intercept = float(clf.intercept_[0])

    raw_groups = [_map_transformed_feature_to_raw_group(f) for f in feature_names]
    df_decision = fitted_pipeline.decision_function(input_df)
    df_proba = fitted_pipeline.predict_proba(input_df)[:, 1]

    explanations = []
    for i in range(len(input_df)):
        row_vec = X_proc[i]
        element_contribs = coefs * row_vec

        grouped: dict[str, float] = {}
        for grp_name, val in zip(raw_groups, element_contribs):
            grouped[grp_name] = grouped.get(grp_name, 0.0) + float(val)

        reconstructed_logit = intercept + sum(grouped.values())
        reconstructed_proba = float(expit(reconstructed_logit))
        logit_error = abs(reconstructed_logit - float(df_decision[i]))
        proba_error = abs(reconstructed_proba - float(df_proba[i]))

        if logit_error > tolerance or proba_error > tolerance:
            raise AssertionError(
                f"Local log-odds reconstruction tolerance exceeded at row {i}: "
                f"logit_err={logit_error:.3e}, proba_err={proba_error:.3e}"
            )

        row_raw = input_df.iloc[i]
        items = []
        for grp_name, contrib in grouped.items():
            raw_val = row_raw.get(grp_name, "")
            if grp_name == "Degree" and raw_val != "":
                tier = DEGREE_TIER_MAP.get(str(raw_val).strip(), "Other")
                display_val = f"{raw_val} ({tier})"
            else:
                display_val = str(raw_val)
            items.append(
                {
                    "feature": grp_name,
                    "input_value": display_val,
                    "log_odds_contribution": float(contrib),
                    "abs_contribution": abs(float(contrib)),
                    "direction": "Increases risk score" if contrib > 0 else ("Decreases risk score" if contrib < 0 else "Neutral"),
                }
            )
        items.sort(key=lambda d: d["abs_contribution"], reverse=True)

        explanations.append(
            {
                "intercept_log_odds": intercept,
                "reconstructed_logit": reconstructed_logit,
                "model_decision_function": float(df_decision[i]),
                "reconstructed_probability": reconstructed_proba,
                "model_probability": float(df_proba[i]),
                "logit_reconstruction_error": logit_error,
                "probability_reconstruction_error": proba_error,
                "contributions": items,
            }
        )

    return explanations
