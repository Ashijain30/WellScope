"""Student-friendly Overview page with welcoming hero, feature cards, v2 benchmarks, and CTA."""

import streamlit as st

from dashboard.api_client import APIConnectionError, APIResponseError, WellScopeAPIClient
from dashboard.components.charts import build_model_metrics_chart
from dashboard.components.metrics import (
    predictions_to_dataframe,
    render_disclaimer_banner,
    render_kpi_cards,
)


def render(client: WellScopeAPIClient, metadata: dict) -> None:
    """Render the WellScope 2.0 Overview page."""
    st.markdown(
        """
        <div class="ws-hero">
            <div class="ws-hero-kicker">WellScope 2.0 · Explainable Student Well-Being Analytics</div>
            <h2 class="ws-hero-title">
                Your well-being matters. Understand your lifestyle, explore your patterns,
                and take a more informed look at your student life.
            </h2>
            <p class="ws-hero-sub">
                WellScope explores how everyday habits—like sleep, diet, study hours,
                academic pressure, and financial stress—connect statistically with self-reported
                mental well-being patterns in student survey data, backed by exact local explanations.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    cta_col1, cta_col2, _ = st.columns([1.2, 1.2, 2.6])
    with cta_col1:
        if st.button("✨ Check Your Lifestyle Snapshot", type="primary", use_container_width=True):
            st.session_state["pending_page"] = "Make a Prediction"
            st.rerun()
    with cta_col2:
        if st.button("📖 Explore How WellScope Works", use_container_width=True):
            st.session_state["pending_page"] = "About WellScope"
            st.rerun()

    render_disclaimer_banner()

    st.markdown('<div class="ws-section-title">What You Can Do With WellScope</div>', unsafe_allow_html=True)
    feat1, feat2, feat3 = st.columns(3)
    with feat1:
        st.markdown(
            """
            <div class="ws-feature-card" style="border-top-color: #6D28D9;">
                <strong>📝 Lifestyle Check-In &amp; Explanations</strong><br/>
                <span style="color:#475569;font-size:0.88rem;">
                    Enter 12 everyday academic, sleep, diet, and stress inputs to receive an instant
                    estimate with closed-form factor contributions.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with feat2:
        st.markdown(
            """
            <div class="ws-feature-card" style="border-top-color: #0D9488;">
                <strong>🗂️ Review Saved History</strong><br/>
                <span style="color:#475569;font-size:0.88rem;">
                    Browse, filter, and inspect past saved snapshots cleanly with timestamps and
                    input summaries.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with feat3:
        st.markdown(
            """
            <div class="ws-feature-card" style="border-top-color: #2563EB;">
                <strong>📊 Live &amp; Offline Science Analytics</strong><br/>
                <span style="color:#475569;font-size:0.88rem;">
                    Explore live saved prediction patterns alongside offline ROC/PR, calibration,
                    threshold trade-offs, and global importance diagnostics.
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )

    track_a = metadata.get("track_a_primary", {})
    val_metrics = track_a.get("val_metrics") or track_a.get("test_metrics", {})
    test_metrics = track_a.get("test_metrics", {})
    v1_base = metadata.get("v1_historical_baseline", {})
    split_info = metadata.get("split_strategy", {})
    thr = float(track_a.get("decision_threshold", 0.40))

    health_data = None
    history_records = []
    status_note = None
    try:
        health_data = client.get_health()
        if health_data.get("database_connected"):
            history_resp = client.get_predictions(limit=100)
            history_records = history_resp.get("predictions", [])
        else:
            status_note = (
                "Prediction saving and history are paused while the database is disconnected. "
                "You can still explore model benchmarks and documentation."
            )
    except (APIConnectionError, APIResponseError):
        status_note = (
            "The prediction service is currently unreachable or waking up from idle sleep. "
            "Please wait a moment and refresh, or check that the backend service is running."
        )

    saved_count_val = (
        f"{len(history_records)}" if (health_data and health_data.get("database_connected")) else "Unavailable"
    )
    saved_count_sub = (
        "In latest 100-record window"
        if (health_data and health_data.get("database_connected"))
        else "Connect backend & database to view"
    )

    st.markdown('<div class="ws-section-title">WellScope 2.0 Model Benchmarks &amp; Saved Activity</div>', unsafe_allow_html=True)
    render_kpi_cards(
        [
            {
                "label": "Validation ROC-AUC (v2)",
                "value": f"{val_metrics['roc_auc']:.4f}" if "roc_auc" in val_metrics else "N/A",
                "sub": f"Dev Val split ({split_info.get('val_rows', 4464):,} rows)",
                "accent": "#6D28D9",
            },
            {
                "label": f"Val Recall @ {thr:.2f}",
                "value": f"{val_metrics['recall']:.4f}" if "recall" in val_metrics else "N/A",
                "sub": "Elevated cases identified",
                "accent": "#0D9488",
            },
            {
                "label": f"Val F1-Score @ {thr:.2f}",
                "value": f"{val_metrics['f1']:.4f}" if "f1" in val_metrics else "N/A",
                "sub": f"Precision: {val_metrics.get('precision', 0):.4f}",
                "accent": "#2563EB",
            },
            {
                "label": "Saved Predictions",
                "value": saved_count_val,
                "sub": saved_count_sub,
                "accent": "#F43F5E",
            },
        ]
    )
    v1_auc = v1_base.get("roc_auc", 0.8665)
    v1_rec = v1_base.get("recall", 0.8470)
    v1_f1 = v1_base.get("f1", 0.8278)
    holdout_auc = test_metrics.get("roc_auc", 0.0)
    st.markdown(
        f"""
        <p style="font-size:0.84rem;color:#64748B;margin-top:0.2rem;">
            <strong>Methodology Note:</strong> Active v2 Validation metrics (<code>n={split_info.get('val_rows', 4464):,}</code>,
            thr={thr:.2f}) reflect development-pool evaluation; one-time post-lock check on the previously
            inspected v1 holdout (<code>n=5,581</code>) scored ROC-AUC <code>{holdout_auc:.4f}</code>.
            Historical v1 baseline (<code>n=5,581</code>, thr=0.50): ROC-AUC <strong>{v1_auc:.4f}</strong>,
            Recall <strong>{v1_rec:.4f}</strong>, F1-score <strong>{v1_f1:.4f}</strong>. Metrics evaluate aggregate
            survey performance—not individual prediction guarantees.
        </p>
        """,
        unsafe_allow_html=True,
    )

    if status_note:
        st.info(status_note)

    chart_col, recent_col = st.columns([1.05, 1.25])
    with chart_col:
        if val_metrics:
            st.plotly_chart(
                build_model_metrics_chart(
                    val_metrics,
                    title=f"WellScope 2.0 Validation Metrics (n = {split_info.get('val_rows', 4464):,}, thr = {thr:.2f})",
                ),
                width="stretch",
            )

    with recent_col:
        st.markdown('<div class="ws-section-title">Recent Saved Activity</div>', unsafe_allow_html=True)
        if history_records:
            recent_df = predictions_to_dataframe(history_records[:5])
            friendly_recent = recent_df[
                [
                    c
                    for c in [
                        "id",
                        "timestamp_display",
                        "risk_class",
                        "probability_pct",
                        "academic_pressure",
                        "sleep_duration",
                    ]
                    if c in recent_df.columns
                ]
            ].rename(
                columns={
                    "id": "ID",
                    "timestamp_display": "Created",
                    "risk_class": "Result",
                    "probability_pct": "Prob (%)",
                    "academic_pressure": "Acad. Pressure",
                    "sleep_duration": "Sleep",
                }
            )
            st.dataframe(friendly_recent, width="stretch", hide_index=True)
        elif health_data and health_data.get("database_connected"):
            st.info("No saved predictions yet. Click **Check Your Lifestyle Snapshot** above to create your first entry.")
        else:
            st.info("Recent saved snapshots will appear here once the prediction service and database are connected.")
