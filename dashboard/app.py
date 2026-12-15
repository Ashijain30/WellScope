"""Main Streamlit entry point for WellScope's student-friendly wellness analytics UI."""

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from dashboard.api_client import APIConnectionError, APIResponseError, WellScopeAPIClient, load_model_metadata
from dashboard.components.metrics import inject_dashboard_styles
from dashboard.pages import about, analytics, history, overview, prediction

PAGES = {
    "Overview": overview.render,
    "Make a Prediction": prediction.render,
    "Prediction History": history.render,
    "Analytics": analytics.render,
    "About WellScope": about.render,
}


def get_api_client() -> WellScopeAPIClient:
    """Return an API client instance (isolated helper for clean testing/injection)."""
    return WellScopeAPIClient()


def navigate_to(page_name: str) -> None:
    """Switch the active page cleanly via session state."""
    if page_name in PAGES:
        st.session_state["active_page"] = page_name
        st.rerun()


def render_sidebar_status(client: WellScopeAPIClient) -> None:
    """Display compact, secondary system status pills at the bottom of the sidebar."""
    st.sidebar.caption("System Status")
    try:
        health = client.get_health()
        api_badge = '<span class="ws-badge ws-badge-ok">API Online</span>'
        model_badge = (
            '<span class="ws-badge ws-badge-ok">Model Ready</span>'
            if health.get("model_loaded")
            else '<span class="ws-badge ws-badge-err">Model Unavailable</span>'
        )
        db_badge = (
            '<span class="ws-badge ws-badge-ok">Database Connected</span>'
            if health.get("database_connected")
            else '<span class="ws-badge ws-badge-warn">Database Disconnected</span>'
        )
        st.sidebar.markdown(f"{api_badge} {model_badge} {db_badge}", unsafe_allow_html=True)
    except (APIConnectionError, APIResponseError):
        st.sidebar.markdown(
            '<span class="ws-badge ws-badge-err">API Offline</span> '
            '<span class="ws-badge ws-badge-warn">Database Disconnected</span>',
            unsafe_allow_html=True,
        )


def main() -> None:
    st.set_page_config(
        page_title="WellScope – Student Wellness Analytics",
        page_icon="✨",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_dashboard_styles()

    if "pending_page" in st.session_state:
        target = st.session_state.pop("pending_page")
        if target in PAGES:
            st.session_state["active_page"] = target

    if "active_page" not in st.session_state or st.session_state["active_page"] not in PAGES:
        st.session_state["active_page"] = "Overview"

    client = get_api_client()
    metadata = load_model_metadata()

    st.sidebar.markdown("## WellScope")
    st.sidebar.caption("Student Lifestyle & Wellness Analytics")
    selected_page = st.sidebar.radio(
        "Navigation",
        options=list(PAGES.keys()),
        key="active_page",
        label_visibility="collapsed",
    )
    st.sidebar.divider()
    render_sidebar_status(client)
    st.sidebar.caption("Educational analytics only — not a clinical diagnostic tool.")

    PAGES[selected_page](client, metadata)


if __name__ == "__main__":
    main()
