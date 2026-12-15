"""Interactive Analytics page cleanly separating live saved predictions from offline v2 evaluation."""

import streamlit as st

from dashboard.api_client import APIConnectionError, APIResponseError, WellScopeAPIClient
from dashboard.components.charts import (
    build_activity_over_time_chart,
    build_calibration_chart,
    build_class_distribution_chart,
    build_confusion_matrix_chart,
    build_global_importance_chart,
    build_model_comparison_chart,
    build_probability_histogram,
    build_roc_pr_curves_chart,
    build_saved_category_breakdown_chart,
    build_threshold_tradeoff_chart,
)
from dashboard.components.metrics import (
    predictions_to_dataframe,
    render_kpi_cards,
    render_page_header,
)


def _render_live_history_tab(client: WellScopeAPIClient, threshold: float) -> None:
    st.info(
        "**Important Context:** These charts reflect **predictions saved in this application** "
        "(up to the latest 100 records)—they represent app usage patterns and should **not** be "
        "interpreted as population-level student mental-health statistics or causal relationships."
    )

    limit = st.slider("History window size (latest records)", min_value=10, max_value=100, value=100, step=10)

    try:
        response = client.get_predictions(limit=limit)
    except APIConnectionError as exc:
        st.error(f"Service Unavailable: {exc}")
        return
    except APIResponseError as exc:
        st.warning(f"Analytics unavailable ({exc.status_code}): {exc.detail}")
        return

    records = response.get("predictions", [])
    if not records:
        st.info("No saved predictions yet. Submit a lifestyle snapshot on **Make a Prediction** to unlock charts.")
        return

    df = predictions_to_dataframe(records)
    total_count = len(df)
    elevated_count = int((df["predicted_label"] == 1).sum())
    lower_count = int((df["predicted_label"] == 0).sum())
    avg_prob = float(df["predicted_probability"].mean())

    render_kpi_cards(
        [
            {"label": "Total Saved Records", "value": f"{total_count}", "sub": f"Requested window: {limit}", "accent": "#6D28D9"},
            {
                "label": "Elevated Risk (1)",
                "value": f"{elevated_count}",
                "sub": f"{elevated_count / total_count * 100:.1f}% of saved records",
                "accent": "#F43F5E",
            },
            {
                "label": "Lower Risk (0)",
                "value": f"{lower_count}",
                "sub": f"{lower_count / total_count * 100:.1f}% of saved records",
                "accent": "#0D9488",
            },
            {
                "label": "Average Probability",
                "value": f"{avg_prob * 100:.1f}%",
                "sub": "Mean P(Depression = 1) in window",
                "accent": "#2563EB",
            },
        ]
    )

    c1, c2 = st.columns(2)
    with c1:
        st.plotly_chart(build_class_distribution_chart(df), width="stretch")
    with c2:
        st.plotly_chart(build_probability_histogram(df, threshold=threshold), width="stretch")

    st.plotly_chart(build_activity_over_time_chart(df), width="stretch")

    st.markdown('<div class="ws-section-title">Submitted Input Patterns (Across Saved Records)</div>', unsafe_allow_html=True)
    b1, b2 = st.columns(2)
    with b1:
        if "sleep_duration" in df.columns:
            st.plotly_chart(
                build_saved_category_breakdown_chart(df, "sleep_duration", "Saved Predictions by Sleep Duration"),
                width="stretch",
            )
    with b2:
        if "dietary_habits" in df.columns:
            st.plotly_chart(
                build_saved_category_breakdown_chart(df, "dietary_habits", "Saved Predictions by Dietary Habits"),
                width="stretch",
            )


def _render_offline_evaluation_tab(metadata: dict, threshold: float) -> None:
    summaries = metadata.get("evaluation_summaries", {})
    track_a = metadata.get("track_a_primary", {})
    val_m = track_a.get("val_metrics", {})

    st.info(
        "**Offline Model Evaluation (Separate from Live App Usage):** Metrics below come strictly from "
        "controlled WellScope 2.0 cross-validation (`17,856` Train) and internal Validation (`4,464` rows) "
        "within the `22,320`-row development pool—never mixed with live prediction history."
    )

    # 1. Model Comparison
    benchmarks = summaries.get("model_comparison", [])
    if benchmarks:
        st.plotly_chart(build_model_comparison_chart(benchmarks), width="stretch")

    # 2. ROC / PR Curves
    roc_data = summaries.get("val_roc_curve")
    pr_data = summaries.get("val_pr_curve")
    if roc_data and pr_data:
        st.plotly_chart(
            build_roc_pr_curves_chart(roc_data, pr_data, val_m.get("roc_auc", 0.0), val_m.get("pr_auc", 0.0)),
            width="stretch",
        )

    # 3-4. Confusion Matrix + Calibration Curve
    cm = summaries.get("val_confusion_matrix")
    cal_data = summaries.get("val_calibration_curve")
    col_cm, col_cal = st.columns(2)
    with col_cm:
        if cm:
            st.plotly_chart(build_confusion_matrix_chart(cm, threshold=threshold), width="stretch")
    with col_cal:
        if cal_data:
            st.plotly_chart(build_calibration_chart(cal_data, brier=val_m.get("brier_score", 0.1402)), width="stretch")

    # 5-6. Threshold Analysis + Global Permutation Importance
    sweep = summaries.get("threshold_sweep", [])
    perm = summaries.get("global_permutation_importance", [])
    col_thr, col_imp = st.columns(2)
    with col_thr:
        if sweep:
            st.plotly_chart(build_threshold_tradeoff_chart(sweep, selected_threshold=threshold), width="stretch")
    with col_imp:
        if perm:
            st.plotly_chart(build_global_importance_chart(perm), width="stretch")

    # 7-8. Statistical Findings & Limitations Summary
    with st.expander("Phase 2 Statistical Findings & Model Limitations (Dev Pool, n = 22,320)", expanded=True):
        st.markdown(
            """
            - **Dominant Predictors:** `Academic Pressure` (`OR = 2.36` adjusted per pt; Perm AUC drop `0.1578`) and `Financial Stress` (`OR = 1.78` adjusted; Perm AUC drop `0.0723`) lead both bivariate and multivariable analyses.
            - **Age Confounding Reversal:** Unadjusted `Class 12` prevalence (`70.84%`) is driven by younger age (`OR = 0.56` per `+5` yrs); conditioning on `Age` flips university degrees (`OR ~ 1.23–1.33` vs. `Class 12`).
            - **Non-Linearity & Feature Upgrade:** Nested LRTs proved linear `Sleep Duration` (`p_BH = 1.60e-16`) and `Work/Study Hours` (`p_BH = 3.22e-8`) misspecify patterns, leading to `feature_mode="v2"` categorical encoding.
            - **Additive Log-Odds Structure:** Testing 5 interaction terms yielded only `delta_AUC = +0.00024` across 5-fold dev CV—supporting regularized `LogisticRegression` as the most stable, interpretable model.
            - **Limitations:** Cross-sectional self-report survey (non-causal, not diagnostic, not population-prevalence calibrated); predictions reflect survey pattern similarity only.
            """
        )


def render(client: WellScopeAPIClient, metadata: dict) -> None:
    """Render Analytics with clear separation between Live Saved History and Offline Evaluation."""
    render_page_header(
        "WellScope Analytics & Model Diagnostics",
        "Inspect live prediction trends from PostgreSQL alongside offline WellScope 2.0 validation science.",
    )
    threshold = float(metadata.get("track_a_primary", {}).get("decision_threshold", 0.40))

    live_tab, science_tab = st.tabs(["Live Saved Predictions (PostgreSQL)", "Offline Model Evaluation & Science (v2)"])
    with live_tab:
        _render_live_history_tab(client, threshold=threshold)
    with science_tab:
        _render_offline_evaluation_tab(metadata, threshold=threshold)
