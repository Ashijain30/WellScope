"""Redesigned Prediction History page with friendly table formatting and detailed record view."""

import streamlit as st

from dashboard.api_client import APIConnectionError, APIResponseError, WellScopeAPIClient
from dashboard.components.metrics import predictions_to_dataframe, render_page_header


def render(client: WellScopeAPIClient, metadata: dict) -> None:
    """Render the Prediction History page."""
    render_page_header(
        "Prediction History",
        "Search, filter, and inspect previously saved student lifestyle snapshots.",
    )

    with st.container():
        ctrl_col1, ctrl_col2, ctrl_col3, ctrl_col4 = st.columns([1.15, 1.0, 0.9, 0.7])
        with ctrl_col1:
            limit = st.slider("Records to load", min_value=10, max_value=100, value=50, step=10)
        with ctrl_col2:
            class_filter = st.selectbox("Result Filter", options=["All", "Elevated Risk (1)", "Lower Risk (0)"])
        with ctrl_col3:
            gender_filter = st.selectbox("Gender Filter", options=["All", "Female", "Male"])
        with ctrl_col4:
            st.write("")
            st.button("🔄 Refresh", key="refresh_history_btn", use_container_width=True)

        search_text = st.text_input("Search by City or Degree", value="", placeholder="e.g., Pune, B.Tech, or MSc")

    try:
        response = client.get_predictions(limit=limit)
    except APIConnectionError as exc:
        st.error(f"Service Unavailable: {exc}")
        return
    except APIResponseError as exc:
        st.warning(f"Prediction history is currently unavailable ({exc.status_code}): {exc.detail}")
        return

    records = response.get("predictions", [])
    if not records:
        st.info("No saved predictions found yet. Visit **Make a Prediction** to create your first snapshot.")
        return

    df = predictions_to_dataframe(records)

    if class_filter != "All":
        df = df[df["risk_class"] == class_filter]
    if gender_filter != "All":
        df = df[df["gender"] == gender_filter]
    if search_text.strip():
        q = search_text.strip().lower()
        mask = df["city"].str.lower().str.contains(q, na=False) | df["degree"].str.lower().str.contains(q, na=False)
        df = df[mask]

    st.caption(f"Showing **{len(df)}** matching records out of **{len(records)}** loaded from history.")

    if df.empty:
        st.info("No records match your current filters. Try clearing the search or filter options.")
        return

    table_cols = [
        "id",
        "timestamp_display",
        "risk_class",
        "probability_pct",
        "gender",
        "age",
        "city",
        "degree",
        "academic_pressure",
        "financial_stress",
        "sleep_duration",
        "dietary_habits",
        "work_study_hours",
        "study_satisfaction",
        "cgpa",
    ]
    available_cols = [c for c in table_cols if c in df.columns]

    st.dataframe(
        df[available_cols],
        width="stretch",
        hide_index=True,
        column_config={
            "id": st.column_config.NumberColumn("ID", format="#%d"),
            "timestamp_display": st.column_config.TextColumn("Saved At"),
            "risk_class": st.column_config.TextColumn("Result"),
            "probability_pct": st.column_config.ProgressColumn(
                "Probability",
                min_value=0.0,
                max_value=100.0,
                format="%.1f%%",
            ),
            "gender": "Gender",
            "age": st.column_config.NumberColumn("Age", format="%.0f"),
            "city": "City",
            "degree": "Degree",
            "academic_pressure": st.column_config.NumberColumn("Acad. Pressure", format="%.0f/5"),
            "financial_stress": st.column_config.NumberColumn("Fin. Stress", format="%.0f/5"),
            "sleep_duration": "Sleep",
            "dietary_habits": "Diet",
            "work_study_hours": st.column_config.NumberColumn("Hours/Day", format="%.0f"),
            "study_satisfaction": st.column_config.NumberColumn("Satisfaction", format="%.0f/5"),
            "cgpa": st.column_config.NumberColumn("CGPA", format="%.2f"),
        },
    )

    # Detailed Record Inspector
    st.divider()
    st.markdown('<div class="ws-section-title">Inspect a Saved Record</div>', unsafe_allow_html=True)
    record_ids = df["id"].tolist()
    selected_id = st.selectbox("Select Prediction ID for Full Details", options=record_ids, format_func=lambda x: f"Record #{x}")
    row = df[df["id"] == selected_id].iloc[0]

    d1, d2, d3 = st.columns(3)
    with d1:
        st.markdown(
            f"""
            <div class="ws-card">
                <strong>Result Summary</strong><br/>
                <span style="color:#475569;font-size:0.90rem;">
                    ID: <strong>#{int(row['id'])}</strong><br/>
                    Result: <strong>{row['risk_class']}</strong><br/>
                    Probability: <strong>{row['probability_pct']:.1f}%</strong><br/>
                    Saved: <strong>{row.get('timestamp_display', 'N/A')}</strong>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with d2:
        st.markdown(
            f"""
            <div class="ws-card">
                <strong>Academic Details</strong><br/>
                <span style="color:#475569;font-size:0.90rem;">
                    Degree: <strong>{row['degree']}</strong><br/>
                    CGPA: <strong>{row['cgpa']:.2f} / 10</strong><br/>
                    Academic Pressure: <strong>{row['academic_pressure']:.0f} / 5</strong><br/>
                    Study Satisfaction: <strong>{row['study_satisfaction']:.0f} / 5</strong>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with d3:
        st.markdown(
            f"""
            <div class="ws-card">
                <strong>Lifestyle &amp; Context</strong><br/>
                <span style="color:#475569;font-size:0.90rem;">
                    Sleep: <strong>{row['sleep_duration']}</strong> · Diet: <strong>{row['dietary_habits']}</strong><br/>
                    Work/Study: <strong>{row['work_study_hours']:.0f} hrs/day</strong> · Financial Stress: <strong>{row['financial_stress']:.0f}/5</strong><br/>
                    Gender/Age: <strong>{row['gender']}, {row['age']:.0f}</strong> · City: <strong>{row['city']}</strong>
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
