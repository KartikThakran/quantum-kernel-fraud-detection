"""Reusable UI cards, banners, and Plotly charts for Q-FraudX."""

from __future__ import annotations

from html import escape
from typing import Any

import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

PLOTLY_LAYOUT_DEFAULTS = {
    "template": "plotly_dark",
    "paper_bgcolor": "rgba(14, 21, 37, 0.0)",
    "plot_bgcolor": "rgba(14, 21, 37, 0.65)",
    "font": {"color": "#E2E8F0", "size": 12},
    "margin": {"l": 20, "r": 20, "t": 42, "b": 20},
}


def render_kpi_card(label: str, value: str, subtitle: str = "") -> None:
    """Render a styled dark fintech KPI card."""
    label, value, subtitle = map(escape, (label, value, subtitle))
    sub_html = f'<div class="qfx-metric-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(
        f"""
        <div class="qfx-card">
          <div class="qfx-metric-label">{label}</div>
          <div class="qfx-metric-value">{value}</div>
          {sub_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_synthetic_disclaimer(is_synthetic: bool, dataset_source: str, extra: str = "") -> None:
    """Clearly display dataset provenance and synthetic warnings."""
    if is_synthetic:
        msg = "<strong>Synthetic benchmark</strong> Metrics and explanations use generated data."
        if extra:
            msg += f" {extra}"
        st.markdown(f'<div class="qfx-banner-synthetic">{msg}</div>', unsafe_allow_html=True)
    else:
        name = (
            "ULB · Credit Card Fraud Detection"
            if dataset_source == "kaggle_creditcard"
            else "Local CSV"
        )
        st.caption(name + ("   /   " + extra if extra else ""))


def build_metrics_comparison_chart(models: list[dict[str, Any]], title: str) -> go.Figure:
    """Grouped bar chart comparing PR-AUC, ROC-AUC, F1, Precision, and Recall."""
    names = [m["model_name"] for m in models]
    metric_keys = [
        ("pr_auc", "Average precision", "#59dfcb"),
        ("roc_auc", "ROC-AUC", "#3B82F6"),
        ("f1", "F1-Score", "#A855F7"),
        ("precision", "Precision", "#34D399"),
        ("recall", "Recall", "#F59E0B"),
    ]
    fig = go.Figure()
    for key, label, color in metric_keys:
        fig.add_trace(
            go.Bar(
                name=label,
                x=names,
                y=[m["metrics"][key] for m in models],
                marker_color=color,
                text=[f"{m['metrics'][key]:.3f}" for m in models],
                textposition="none",
            )
        )
    fig.update_layout(
        **PLOTLY_LAYOUT_DEFAULTS,
        title=title,
        barmode="group",
        yaxis={"range": [0, 1.12], "title": "Score"},
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "right", "x": 1},
        height=390,
    )
    return fig


def build_confusion_matrix_figure(metrics: dict[str, Any], model_name: str) -> go.Figure:
    """Render a 2x2 confusion matrix heatmap for a single model."""
    z = [
        [metrics["tn"], metrics["fp"]],
        [metrics["fn"], metrics["tp"]],
    ]
    text = [
        [f"TN: {metrics['tn']}", f"FP: {metrics['fp']}"],
        [f"FN: {metrics['fn']}", f"TP: {metrics['tp']}"],
    ]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Pred: Normal (0)", "Pred: Fraud (1)"],
            y=["Actual: Normal (0)", "Actual: Fraud (1)"],
            text=text,
            texttemplate="%{text}",
            colorscale=[[0, "#0F172A"], [0.5, "#1D4ED8"], [1, "#22D3EE"]],
            showscale=False,
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_DEFAULTS,
        title=f"{model_name}",
        height=270,
    )
    fig.update_yaxes(autorange="reversed")
    return fig


def build_shap_global_chart(importances: list[dict[str, Any]], top_k: int = 12) -> go.Figure:
    """Horizontal bar chart of mean(|SHAP|) global Random Forest importances."""
    top = list(reversed(importances[:top_k]))
    fig = go.Figure(
        go.Bar(
            x=[row["mean_abs_shap"] for row in top],
            y=[row["feature"] for row in top],
            orientation="h",
            marker={
                "color": [row["mean_abs_shap"] for row in top],
                "colorscale": [[0, "#3B82F6"], [1, "#22D3EE"]],
            },
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_DEFAULTS,
        title="Global importance",
        xaxis_title="Mean |SHAP value| (impact on fraud probability)",
        height=390,
    )
    return fig


def build_shap_individual_chart(contributions: list[dict[str, Any]], top_k: int = 10) -> go.Figure:
    """Diverging bar chart showing positive vs negative SHAP push factors."""
    top = list(reversed(contributions[:top_k]))
    colors = ["#EF4444" if c["shap_value"] >= 0 else "#22D3EE" for c in top]
    labels = [c["feature_name"] for c in top]
    fig = go.Figure(
        go.Bar(
            x=[c["shap_value"] for c in top],
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{c['shap_value']:+.4f}" for c in top],
            textposition="outside",
        )
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_DEFAULTS,
        title="Local contributions",
        xaxis_title="SHAP value (change from base probability)",
        height=380,
    )
    return fig


def build_kernel_heatmap(matrix: list[list[float]], labels: list[int]) -> go.Figure:
    """Plot 12x12 quantum fidelity kernel matrix slice."""
    fig = px.imshow(
        matrix,
        x=[f"S{i}" for i in labels],
        y=[f"S{i}" for i in labels],
        color_continuous_scale=[[0, "#090F1D"], [0.5, "#4F46E5"], [1, "#22D3EE"]],
        zmin=0.0,
        zmax=1.0,
        aspect="equal",
    )
    fig.update_layout(
        **PLOTLY_LAYOUT_DEFAULTS,
        title="Training state fidelity",
        coloraxis_colorbar={"title": "Fidelity"},
        height=400,
    )
    return fig
