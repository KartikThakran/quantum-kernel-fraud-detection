"""Q-FraudX Interactive Streamlit Dashboard entry point.

Launch locally via:
    streamlit run app/streamlit_app.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure repository root is importable when launched via `streamlit run app/streamlit_app.py`
_ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import pandas as pd
import streamlit as st

from app.api_client import ApiResult, QFraudXApiClient
from app.config import get_dashboard_settings
from app.pages_ui import (
    _show_api_error,
    render_dataset,
    render_executive_overview,
    render_experiment_history,
    render_explainable_ai,
    render_fraud_prediction,
    render_methodology,
    render_model_comparison,
    render_quantum_lab,
    render_system_status,
)
from app.theme import LOGO_HTML, apply_dark_fintech_theme

st.set_page_config(
    page_title="Q-FraudX | Quantum-Classical Fraud Lab",
    page_icon="◈",
    layout="wide",
    initial_sidebar_state="expanded",
)

apply_dark_fintech_theme()
settings = get_dashboard_settings()
client = QFraudXApiClient(
    base_url=settings.api_base_url,
    timeout_sec=settings.request_timeout_sec,
)


@st.cache_data(ttl=20, show_spinner=False)
def _cached_get(base_url: str, timeout_sec: float, endpoint_name: str) -> ApiResult:
    """Short-TTL cache for read-only metadata; predictions are NEVER cached."""
    c = QFraudXApiClient(base_url=base_url, timeout_sec=timeout_sec)
    dispatch = {
        "dataset": c.get_dataset,
        "health": c.get_health,
        "models": c.get_models,
        "comparison": c.get_model_comparison,
        "experiments": c.get_experiments,
        "predictions": c.get_predictions,
        "shap": c.get_global_shap,
        "quantum_lab": c.get_quantum_lab,
    }
    return dispatch[endpoint_name]()


PAGES = [
    "Research overview",
    "Dataset explorer",
    "Model comparison",
    "Quantum lab",
    "Fraud prediction",
    "Explainable AI",
    "Experiment history",
    "Prediction history",
    "Methodology",
    "System status",
]


def read(endpoint):
    return _cached_get(settings.api_base_url, settings.request_timeout_sec, endpoint)


with st.sidebar:
    st.markdown(LOGO_HTML, unsafe_allow_html=True)
    selected_page = st.radio("Navigation", options=PAGES, label_visibility="collapsed")
    st.divider()
    h = read("health")
    st.caption(
        "●   API connected" if h.ok and h.data["status"] == "ok" else "○   Check system status"
    )
    if st.button("Refresh data", width="stretch"):
        _cached_get.clear()
        st.rerun()

with st.spinner("Loading research data…"):
    if selected_page == "Research overview":
        render_executive_overview(read("dataset"), read("comparison"), read("quantum_lab"))
    elif selected_page == "Dataset explorer":
        render_dataset(read("dataset"))
    elif selected_page == "Fraud prediction":
        render_fraud_prediction(client, read("models"), read("shap"))
    elif selected_page == "Model comparison":
        render_model_comparison(read("comparison"))
    elif selected_page == "Explainable AI":
        render_explainable_ai(client, read("shap"))
    elif selected_page == "Quantum lab":
        render_quantum_lab(read("quantum_lab"), read("experiments"))
    elif selected_page == "Experiment history":
        render_experiment_history(read("experiments"))
    elif selected_page == "Prediction history":
        st.header("Prediction history")
        st.caption(
            "Up to 50 recent scores from this API. Inputs are excluded. IDs are local to the database."
        )
        res = client.get_predictions()
        if h.ok and not h.data["prediction_logging"]:
            st.info("Prediction history is disabled or unavailable on this server.")
        elif not res.ok:
            _show_api_error(res, "History")
        elif res.data:
            st.dataframe(pd.DataFrame(res.data), width="stretch", hide_index=True)
        else:
            st.info("No predictions have been logged.")
    elif selected_page == "Methodology":
        render_methodology(read("dataset"))
    else:
        render_system_status(client, settings)
