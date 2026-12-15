"""Redesigned Make a Prediction page with grouped student form and 6-part results dashboard."""

import streamlit as st

from dashboard.api_client import APIConnectionError, APIResponseError, WellScopeAPIClient
from dashboard.components.charts import (
    build_lifestyle_profile_chart,
    build_local_explanation_chart,
    build_probability_gauge,
)
from dashboard.components.metrics import format_timestamp_str, render_disclaimer_banner, render_page_header
import pandas as pd

COMMON_CITIES = [
    "Pune",
    "Kalyan",
    "Srinagar",
    "Hyderabad",
    "Vasai-Virar",
    "Lucknow",
    "Thane",
    "Ludhiana",
    "Agra",
    "Surat",
    "Kolkata",
    "Jaipur",
    "Patna",
    "Mumbai",
    "Delhi",
    "Bangalore",
    "Chennai",
    "Other (Custom)",
]

COMMON_DEGREES = [
    "Class 12",
    "B.Tech",
    "B.Com",
    "BSc",
    "BCA",
    "B.Ed",
    "B.Arch",
    "BA",
    "BBA",
    "MSc",
    "M.Tech",
    "MCA",
    "MBA",
    "MA",
    "PhD",
    "Others",
    "Other (Custom)",
]

SLEEP_OPTIONS = ["Less than 5 hours", "5-6 hours", "7-8 hours", "More than 8 hours", "Others"]
DIET_OPTIONS = ["Unhealthy", "Moderate", "Healthy", "Others"]
DEFAULT_DECISION_THRESHOLD = 0.40


def _render_results_dashboard(result: dict, payload: dict, threshold: float = DEFAULT_DECISION_THRESHOLD) -> None:
    """Render the complete results dashboard with probability gauge, summary, lifestyle snapshot, and local log-odds chart."""
    active_threshold = float(result.get("decision_threshold") or threshold)
    prob = float(result["predicted_probability"])
    prob_pct = prob * 100.0
    label = int(result["predicted_label"])
    is_elevated = label == 1

    banner_cls = "ws-result-elevated" if is_elevated else "ws-result-lower"
    accent_hex = "#BE123C" if is_elevated else "#0F766E"
    friendly_title = "Elevated Well-Being Risk Pattern" if is_elevated else "Lower Well-Being Risk Pattern"
    friendly_badge = "Class 1 · Elevated Indicator" if is_elevated else "Class 0 · Lower Indicator"

    # A. Main Prediction Card
    st.markdown(
        f"""
        <div class="ws-result-banner {banner_cls}">
            <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:0.5rem;">
                <div>
                    <div style="font-size:0.78rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;color:{accent_hex};">
                        {friendly_badge}
                    </div>
                    <div style="font-size:1.45rem;font-weight:700;color:#1E293B;margin-top:0.15rem;">
                        {friendly_title}
                    </div>
                </div>
                <div style="text-align:right;">
                    <div style="font-size:0.78rem;color:#475569;">Estimated Probability</div>
                    <div style="font-size:1.85rem;font-weight:700;color:{accent_hex};">{prob_pct:.1f}%</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # B. Probability Visualization + C. Prediction Summary
    gauge_col, summary_col = st.columns([1.15, 1.0])
    with gauge_col:
        st.plotly_chart(build_probability_gauge(prob, threshold=active_threshold), width="stretch")
        st.caption(
            f"What this means: Based on statistical survey patterns, the model assigns a "
            f"**{prob_pct:.1f}%** probability to this profile. Scores at or above WellScope 2.0's "
            f"**{active_threshold * 100:.0f}%** screening threshold map to Class 1 (Elevated Indicator); "
            f"scores below map to Class 0 (Lower Indicator)."
        )

    with summary_col:
        formatted_ts = format_timestamp_str(pd.Series([result["created_at"]])).iloc[0]
        model_ver = result.get("model_version", "2.0.0")
        latency_str = (
            f"{result['inference_latency_ms']:.2f} ms"
            if result.get("inference_latency_ms") is not None
            else "N/A"
        )
        st.markdown(
            f"""
            <div class="ws-card">
                <div class="ws-section-title">Prediction Summary</div>
                <p style="margin:0.35rem 0;color:#334155;"><strong>Saved Record ID:</strong> #{result['prediction_id']}</p>
                <p style="margin:0.35rem 0;color:#334155;"><strong>Saved At:</strong> {formatted_ts}</p>
                <p style="margin:0.35rem 0;color:#334155;"><strong>Indicator Label:</strong> {result['risk_indicator']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        with st.expander("Technical Details"):
            st.write(f"- **Model:** `{result['model_name']}` (Track A, v{model_ver})")
            st.write(f"- **Decision Threshold:** `{active_threshold:.2f}` (`{active_threshold * 100:.0f}%`)")
            st.write(f"- **Raw Probability:** `{prob:.6f}`")
            st.write(f"- **Inference Latency:** `{latency_str}`")

    # D. Local Feature Explanations (if provided by API v2)
    explanations = result.get("top_explanations")
    if explanations:
        st.markdown('<div class="ws-section-title">Local Model Explanation (Key Factor Weights)</div>', unsafe_allow_html=True)
        st.plotly_chart(build_local_explanation_chart(explanations), width="stretch")
        st.caption(
            "Positive bars push the model's score above the dataset baseline; negative bars pull it lower. "
            "These reflect statistical model weights—not personal clinical causes."
        )

    # E. Lifestyle Overview
    st.markdown('<div class="ws-section-title">Your Submitted Lifestyle Overview</div>', unsafe_allow_html=True)
    snap_col, cards_col = st.columns([1.2, 1.0])
    with snap_col:
        st.plotly_chart(build_lifestyle_profile_chart(payload), width="stretch")

    with cards_col:
        st.markdown(
            f"""
            <div class="ws-card">
                <strong>🎓 Academic Profile</strong><br/>
                <span style="color:#475569;font-size:0.90rem;">
                    Degree: <strong>{payload['degree']}</strong> · CGPA: <strong>{payload['cgpa']:.2f}/10</strong><br/>
                    Academic Pressure: <strong>{payload['academic_pressure']:.0f}/5</strong> ·
                    Study Satisfaction: <strong>{payload['study_satisfaction']:.0f}/5</strong> ·
                    Work/Study: <strong>{payload['work_study_hours']:.0f} hrs/day</strong>
                </span>
            </div>
            <div class="ws-card">
                <strong>🛌 Sleep, Diet &amp; Financial Context</strong><br/>
                <span style="color:#475569;font-size:0.90rem;">
                    Sleep Duration: <strong>{payload['sleep_duration']}</strong><br/>
                    Dietary Habits: <strong>{payload['dietary_habits']}</strong> ·
                    Financial Stress: <strong>{payload['financial_stress']:.0f}/5</strong>
                </span>
            </div>
            <div class="ws-card">
                <strong>👤 Demographic &amp; Background</strong><br/>
                <span style="color:#475569;font-size:0.90rem;">
                    Gender: <strong>{payload['gender']}</strong> · Age: <strong>{payload['age']:.0f}</strong> ·
                    City: <strong>{payload['city']}</strong><br/>
                    Family History of Mental Illness: <strong>{payload['family_history_of_mental_illness']}</strong>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # E. Educational Context
    st.info(
        "**Educational Context & Responsible Use:** This result is a statistical estimate generated from "
        "self-reported student survey patterns. It is **not** a clinical diagnosis, medical screening, or "
        "treatment recommendation. If you are experiencing distress, please reach out to a campus counselor, "
        "trusted mentor, or qualified healthcare professional."
    )

    # F. Navigation
    nav_col1, nav_col2, _ = st.columns([1.2, 1.2, 2.0])
    with nav_col1:
        if st.button("🗂️ View in Prediction History", type="primary", use_container_width=True):
            st.session_state["pending_page"] = "Prediction History"
            st.rerun()
    with nav_col2:
        if st.button("🔄 Make Another Prediction", use_container_width=True):
            st.session_state.pop("last_prediction", None)
            st.rerun()


def render(client: WellScopeAPIClient, metadata: dict) -> None:
    """Render the redesigned Make a Prediction page."""
    render_page_header(
        "Lifestyle Well-Being Check-In",
        "Answer 12 quick questions about your student routine to see how your profile compares with survey patterns.",
    )
    render_disclaimer_banner()

    with st.form("wellscope_prediction_form"):
        st.markdown("##### 1. About You")
        a1, a2, a3 = st.columns(3)
        with a1:
            gender = st.selectbox("Gender", options=["Female", "Male"], help="Self-reported gender.")
            age = st.number_input("Age (years)", min_value=15.0, max_value=100.0, value=21.0, step=1.0)
        with a2:
            city_choice = st.selectbox("City", options=COMMON_CITIES, help="Select your city or choose 'Other (Custom)'.")
            custom_city = st.text_input("Custom City (if 'Other (Custom)')", value="", max_chars=100)
        with a3:
            degree_choice = st.selectbox("Degree / Education Level", options=COMMON_DEGREES, index=1)
            custom_degree = st.text_input("Custom Degree (if 'Other (Custom)')", value="", max_chars=100)
            family_history = st.radio(
                "Family History of Mental Illness",
                options=["No", "Yes"],
                horizontal=True,
                help="Whether mental illness has been reported in your family.",
            )

        st.divider()
        st.markdown("##### 2. Academic Life")
        b1, b2, b3, b4 = st.columns(4)
        with b1:
            cgpa = st.number_input("CGPA (0.0 – 10.0)", min_value=0.0, max_value=10.0, value=7.8, step=0.1)
        with b2:
            academic_pressure = st.slider(
                "Academic Pressure",
                min_value=0.0,
                max_value=5.0,
                value=4.0,
                step=1.0,
                help="0 = not applicable/none, 5 = very high pressure.",
            )
        with b3:
            study_satisfaction = st.slider(
                "Study Satisfaction",
                min_value=0.0,
                max_value=5.0,
                value=2.0,
                step=1.0,
                help="0 = not applicable/none, 5 = very satisfied.",
            )
        with b4:
            work_study_hours = st.slider(
                "Daily Work / Study Hours",
                min_value=0.0,
                max_value=24.0,
                value=10.0,
                step=1.0,
                help="Typical hours spent studying or working per day.",
            )

        st.divider()
        st.markdown("##### 3. Daily Lifestyle & Financial Stress")
        c1, c2, c3 = st.columns(3)
        with c1:
            sleep_duration = st.selectbox("Typical Sleep Duration", options=SLEEP_OPTIONS)
        with c2:
            dietary_habits = st.selectbox("Dietary Habits", options=DIET_OPTIONS)
        with c3:
            financial_stress = st.slider(
                "Financial Stress (1 – 5)",
                min_value=1.0,
                max_value=5.0,
                value=4.0,
                step=1.0,
                help="1 = minimal financial stress, 5 = severe financial stress.",
            )

        submitted = st.form_submit_button("Generate Prediction", type="primary")

    if submitted:
        city = custom_city.strip() if city_choice == "Other (Custom)" else city_choice
        degree = custom_degree.strip() if degree_choice == "Other (Custom)" else degree_choice

        validation_errors = []
        if not city:
            validation_errors.append("Please enter a valid non-empty City name.")
        if not degree:
            validation_errors.append("Please enter a valid non-empty Degree name.")

        if validation_errors:
            for err in validation_errors:
                st.error(err)
            return

        payload = {
            "gender": gender,
            "age": float(age),
            "city": city,
            "academic_pressure": float(academic_pressure),
            "cgpa": float(cgpa),
            "study_satisfaction": float(study_satisfaction),
            "sleep_duration": sleep_duration,
            "dietary_habits": dietary_habits,
            "degree": degree,
            "work_study_hours": float(work_study_hours),
            "financial_stress": float(financial_stress),
            "family_history_of_mental_illness": family_history,
        }

        try:
            with st.spinner("Analyzing your lifestyle snapshot..."):
                result = client.predict(payload)
        except APIConnectionError as exc:
            st.error(f"Service Unavailable: {exc}")
            return
        except APIResponseError as exc:
            st.error(f"Could not complete prediction ({exc.status_code}): {exc.detail}")
            return

        st.session_state["last_prediction"] = {"result": result, "payload": payload}
        st.success(f"Snapshot saved successfully (Record #{result['prediction_id']}).")

    meta_threshold = float(metadata.get("track_a_primary", {}).get("decision_threshold", DEFAULT_DECISION_THRESHOLD))
    if "last_prediction" in st.session_state:
        st.divider()
        _render_results_dashboard(
            st.session_state["last_prediction"]["result"],
            st.session_state["last_prediction"]["payload"],
            threshold=meta_threshold,
        )
