"""Updated About WellScope page covering WellScope 2.0 methodology, audit rigor, and honest disclosures."""

import pandas as pd
import streamlit as st

from dashboard.api_client import WellScopeAPIClient
from dashboard.components.metrics import render_disclaimer_banner, render_page_header


def render(client: WellScopeAPIClient, metadata: dict) -> None:
    """Render the About WellScope 2.0 page using verified project documentation."""
    render_page_header(
        "About WellScope 2.0",
        "Explainable Student Well-Being Analytics: from leakage audit and statistical testing to reproducible production ML.",
    )
    render_disclaimer_banner()

    # 1-3: What, Why, Problem Statement
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
            <div class="ws-feature-card" style="border-top-color: #6D28D9;">
                <strong>1. What Is WellScope?</strong><br/>
                <span style="color:#475569;font-size:0.89rem;">
                    WellScope is an educational Data Science &amp; Machine Learning application exploring
                    statistical associations between student lifestyle, academic stress, and self-reported
                    well-being patterns.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
            <div class="ws-feature-card" style="border-top-color: #0D9488;">
                <strong>2. Why It Was Upgraded (v2)</strong><br/>
                <span style="color:#475569;font-size:0.89rem;">
                    WellScope 2.0 enforces strict development-pool isolation (22,320 rows), resolves v1
                    collinearity and sleep linearity assumptions, verifies calibration and thresholds,
                    and adds closed-form local explanations + MLflow tracking.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
            <div class="ws-feature-card" style="border-top-color: #2563EB;">
                <strong>3. Problem Statement</strong><br/>
                <span style="color:#475569;font-size:0.89rem;">
                    Evaluate which upstream academic, lifestyle, and demographic factors predict self-reported
                    depression status without target-symptom leakage (<code>suicidal thoughts</code> excluded in Track A).
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # 4-5: Dataset, Leakage Audit & Split Governance
    with st.expander("4–5. Dataset, Data Quality & Test-Exposure Governance", expanded=True):
        st.markdown(
            """
            - **Dataset:** `Student Depression Dataset.csv` — **27,901 rows × 18 columns** (`0` duplicate rows; raw SHA-256 verified across every phase).
            - **Prior v1 Test Exposure Disclosure:** Because v1 already inspected the `5,581`-row test partition (`20%`, `random_state=42`), WellScope 2.0 restricts **all** new EDA, feature selection, hyperparameter search, calibration comparison, and threshold optimization strictly to the **`22,320`-row development pool** (`17,856` Train CV + `4,464` Validation).
            - **Data Quality & Collinearity Fixes:** Normalized `0.0` sentinels (`14` rows) cleanly inside CV folds; removed v1 exact linear sums (`combined_stress_index`, `pressure_satisfaction_gap`) to restore **full numeric matrix rank (`7/7`)**.
            """
        )

    # 6-7: Statistical Analysis
    with st.expander("6–7. Advanced Statistical Analysis (Dev Pool, n = 22,320)", expanded=True):
        st.markdown(
            """
            - **Confounding & Simpson's Reversal:** Unadjusted `Class 12` prevalence (`70.84%`) exceeds `Postgraduate` (`53.59%`) due to age confounding (`Age OR = 0.558` per `+5` yrs). Conditioning simultaneously flips university degrees slightly positive (`OR = 1.234–1.328` vs. `Class 12`).
            - **Non-Linearity Confirmed via Nested LRT:** Categorical `Sleep Duration` (`p_BH = 1.60e-16`) and `Work/Study Hours` (`p_BH = 3.22e-8`) outperform linear encodings.
            - **Statistical vs. Practical Significance:** Interaction `Academic Pressure × Study Satisfaction` is statistically significant (`p_BH = 7.48e-7`), yet adding all 5 interactions improves 5-fold dev CV ROC-AUC by only `+0.00024`—proving an overwhelmingly additive log-odds boundary.
            """
        )

    # 8-12: Feature Engineering & Model Benchmarking
    with st.expander("8–12. Feature Engineering, Model Comparison & Selection", expanded=True):
        st.markdown(
            """
            - **Selected Feature Mode (`v2`, `54` full-rank columns):** Full-rank numeric inputs + categorical one-hot encoding (`Sleep Duration`, `Dietary Habits`, `Gender`, `degree_tier`, frequency-grouped `City`).
            """
        )
        benchmarks = metadata.get("evaluation_summaries", {}).get("model_comparison", [])
        if benchmarks:
            comp_df = pd.DataFrame(benchmarks)[
                ["model", "cv_roc_auc", "overfit_gap", "val_roc_auc", "val_log_loss", "val_brier", "fit_time_sec"]
            ].rename(
                columns={
                    "model": "Model (v2 Tuned)",
                    "cv_roc_auc": "CV ROC-AUC",
                    "overfit_gap": "Train-CV Gap",
                    "val_roc_auc": "Val ROC-AUC",
                    "val_log_loss": "Val Log Loss",
                    "val_brier": "Val Brier",
                    "fit_time_sec": "Fit Time (s)",
                }
            )
            st.dataframe(comp_df.round(4), width="stretch", hide_index=True)

        st.markdown(
            """
            - **Why Logistic Regression (`L2, C=0.03`) Remains Selected:** Matches tuned `XGBoost` (`0.8765` Val ROC-AUC vs. `0.8759`, difference `0.0005` << CV fold SD `0.0054`) with a **9× smaller overfit gap (`0.0014` vs. `0.0124`)**, `0.37s` training speed, native calibration (`ECE = 0.0144`), and exact log-odds interpretability.
            - **Calibration & Decision Threshold (`0.40`):** Uncalibrated probabilities match Platt scaling within `0.00026` Log Loss. Setting threshold to `0.40` maximizes Validation `F1` (`0.8352`) and boosts Recall to `90.36%` (`FN = 252` vs `391` at `0.50`).
            - **Benchmark Reference Transparency:** Historical v1 baseline (`v1`, thr=`0.50`, `n=5,581`) scored ROC-AUC `0.8665`, Recall `0.8470`, F1 `0.8278`; post-lock v2 check on that previously inspected holdout scored ROC-AUC `0.8673`, Recall `0.8969`, F1 `0.8333`.
            """
        )

    # 13: Explainability & Responsible Use
    with st.expander("13–14. Exact Explainability & Responsible Use"):
        st.markdown(
            """
            - **Exact Additive Log-Odds Explanations:** `src/explainability.py` decomposes every prediction into its exact raw-feature log-odds contributions, verifying `|reconstructed_logit - decision_function| < 1e-10` across all `4,464` validation records (`max error = 8.88e-16`).
            - **Top Validation Permutation Predictors:** `Academic Pressure` (`0.1578` ROC-AUC drop), `Financial Stress` (`0.0723`), `Age` (`0.0310`), `Work/Study Hours` (`0.0183`), `Dietary Habits` (`0.0176`), `Study Satisfaction` (`0.0102`).
            - **Responsible Use:** WellScope provides educational statistical insights only—never clinical diagnoses, causal explanations, or future risk predictions.
            """
        )
