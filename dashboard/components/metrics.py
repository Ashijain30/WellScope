"""Light wellness theme styling, cards, status pills, and DataFrame formatters."""

import pandas as pd
import streamlit as st

EDUCATIONAL_DISCLAIMER = (
    "Educational Analytics Notice: WellScope provides statistical estimates based on self-reported "
    "student survey patterns. Results are not a medical diagnosis or clinical advice."
)


def inject_dashboard_styles() -> None:
    """Apply soft lavender/off-white SaaS styling with purple, blue, teal, and coral accents."""
    st.markdown(
        """
        <style>
        .stApp {
            background-color: #F7F6FB;
            color: #1E293B;
        }
        [data-testid="stSidebar"] {
            background-color: #EFEFF8;
            border-right: 1px solid #E2E0F0;
        }
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1180px;
        }
        .ws-hero {
            background: linear-gradient(135deg, #FFFFFF 0%, #F3F0FF 65%, #EEF6FF 100%);
            border: 1px solid #E2DFF5;
            border-radius: 16px;
            padding: 1.6rem 1.8rem;
            box-shadow: 0 4px 16px rgba(109, 40, 217, 0.06);
            margin-bottom: 1.1rem;
        }
        .ws-hero-kicker {
            display: inline-block;
            background-color: #EDE9FE;
            color: #5B21B6;
            font-size: 0.76rem;
            font-weight: 700;
            letter-spacing: 0.05em;
            text-transform: uppercase;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            margin-bottom: 0.65rem;
        }
        .ws-hero-title {
            font-size: 1.55rem;
            font-weight: 700;
            color: #1E1B4B;
            line-height: 1.3;
            margin: 0 0 0.5rem 0;
        }
        .ws-hero-sub {
            font-size: 0.98rem;
            color: #475569;
            line-height: 1.55;
            margin: 0;
        }
        .ws-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-radius: 14px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            margin-bottom: 0.85rem;
        }
        .ws-feature-card {
            background-color: #FFFFFF;
            border: 1px solid #E2E8F0;
            border-top: 3px solid #6D28D9;
            border-radius: 14px;
            padding: 1.05rem 1.15rem;
            box-shadow: 0 2px 10px rgba(15, 23, 42, 0.04);
            height: 100%;
            margin-bottom: 0.75rem;
        }
        .ws-kpi-label {
            font-size: 0.75rem;
            font-weight: 600;
            color: #64748B;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            margin-bottom: 0.25rem;
        }
        .ws-kpi-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #1E293B;
            line-height: 1.25;
        }
        .ws-kpi-sub {
            font-size: 0.80rem;
            color: #64748B;
            margin-top: 0.25rem;
        }
        .ws-result-banner {
            border-radius: 14px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 0.9rem;
            box-shadow: 0 3px 12px rgba(15, 23, 42, 0.05);
        }
        .ws-result-lower {
            background-color: #F0FDFA;
            border: 1px solid #99F6E4;
            border-left: 5px solid #0D9488;
        }
        .ws-result-elevated {
            background-color: #FFF1F2;
            border: 1px solid #FECDD3;
            border-left: 5px solid #F43F5E;
        }
        .ws-badge {
            display: inline-block;
            padding: 0.18rem 0.58rem;
            border-radius: 999px;
            font-size: 0.74rem;
            font-weight: 600;
            margin: 0.12rem 0.15rem 0.12rem 0;
        }
        .ws-badge-ok {
            background-color: #CCFBF1;
            color: #0F766E;
            border: 1px solid #99F6E4;
        }
        .ws-badge-warn {
            background-color: #FEF3C7;
            color: #B45309;
            border: 1px solid #FDE68A;
        }
        .ws-badge-err {
            background-color: #FFE4E6;
            color: #BE123C;
            border: 1px solid #FECDD3;
        }
        .ws-disclaimer {
            background-color: #FFFFFF;
            border-left: 4px solid #2563EB;
            border-top: 1px solid #E2E8F0;
            border-right: 1px solid #E2E8F0;
            border-bottom: 1px solid #E2E8F0;
            border-radius: 10px;
            padding: 0.75rem 1rem;
            color: #334155;
            font-size: 0.88rem;
            margin-top: 0.4rem;
            margin-bottom: 1rem;
        }
        .ws-section-title {
            font-size: 1.05rem;
            font-weight: 700;
            color: #1E293B;
            margin: 0.3rem 0 0.5rem 0;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_page_header(title: str, subtitle: str) -> None:
    """Render a clean, balanced page header without oversized technical headings."""
    st.markdown(f"### {title}")
    st.caption(subtitle)


def render_disclaimer_banner() -> None:
    """Render the standard non-clinical educational disclaimer."""
    st.markdown(f'<div class="ws-disclaimer">{EDUCATIONAL_DISCLAIMER}</div>', unsafe_allow_html=True)


def render_kpi_cards(items: list[dict]) -> None:
    """Render responsive light wellness KPI cards in columns."""
    cols = st.columns(len(items))
    for col, item in zip(cols, items):
        accent = item.get("accent", "#6D28D9")
        sub_html = f'<div class="ws-kpi-sub">{item["sub"]}</div>' if item.get("sub") else ""
        with col:
            st.markdown(
                f"""
                <div class="ws-card" style="border-top: 3px solid {accent};">
                    <div class="ws-kpi-label">{item["label"]}</div>
                    <div class="ws-kpi-value">{item["value"]}</div>
                    {sub_html}
                </div>
                """,
                unsafe_allow_html=True,
            )


def format_timestamp_str(ts_series: pd.Series) -> pd.Series:
    """Format UTC timestamps cleanly for student-friendly tables."""
    parsed = pd.to_datetime(ts_series, utc=True, errors="coerce")
    return parsed.dt.strftime("%Y-%m-%d %H:%M UTC").fillna("N/A")


def predictions_to_dataframe(records: list[dict]) -> pd.DataFrame:
    """Convert raw GET /predictions items into a clean analysis DataFrame."""
    if not records:
        return pd.DataFrame()
    df = pd.DataFrame(records)
    if "created_at" in df.columns:
        df["created_at"] = pd.to_datetime(df["created_at"], utc=True, errors="coerce")
        df["timestamp_display"] = df["created_at"].dt.strftime("%Y-%m-%d %H:%M UTC").fillna("N/A")
    if "predicted_label" in df.columns:
        df["risk_class"] = df["predicted_label"].map({0: "Lower Risk (0)", 1: "Elevated Risk (1)"}).fillna("Unknown")
    if "predicted_probability" in df.columns:
        df["probability_pct"] = (df["predicted_probability"] * 100.0).round(1)
    return df
