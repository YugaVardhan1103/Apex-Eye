"""Shared Plotly chart builders and styling for the ApexEye Streamlit UI."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.model import MultiSkillElo


def inject_custom_styles() -> None:
    st.markdown(
        """
        <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2rem;
        }
        div[data-testid="stMetric"] {
            background: rgba(128, 128, 128, 0.06);
            border: 1px solid rgba(128, 128, 128, 0.18);
            border-radius: 10px;
            padding: 0.65rem 0.9rem;
        }
        div[data-testid="stMetric"] label {
            font-size: 0.78rem;
            opacity: 0.8;
        }
        .stTabs [data-baseweb="tab-list"] {
            gap: 0.5rem;
        }
        .stTabs [data-baseweb="tab"] {
            border-radius: 8px 8px 0 0;
            padding: 0.5rem 1rem;
            font-weight: 600;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_mastery_chart(model: MultiSkillElo, user_id: str, topics: list[str]) -> go.Figure:
    mastery_values = [float(model.get_mastery_pct(user_id, topic)) for topic in topics]
    fig = go.Figure(
        go.Bar(
            x=mastery_values,
            y=topics,
            orientation="h",
            text=[f"{v:.1f}%" for v in mastery_values],
            textposition="auto",
            marker_color="#2E86AB",
        )
    )
    fig.update_layout(
        title="Estimated Mastery % Across All Topics (Model Estimate)",
        xaxis=dict(title="Estimated Mastery (%)", range=[0, 100], gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="Topic"),
        height=320,
        margin=dict(l=20, r=20, t=45, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def render_calibration_chart(eval_results: dict[str, object]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            name="Ideal Calibration",
            line=dict(dash="dash", color="gray"),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=eval_results.get("elo_cal_pred", []),
            y=eval_results.get("elo_cal_true", []),
            mode="lines+markers",
            name="Multi-Skill Elo KT",
            line=dict(color="#2E86AB", width=3),
            marker=dict(size=8),
        )
    )
    if len(eval_results.get("bkt_cal_pred", [])) > 0:  # type: ignore[arg-type]
        fig.add_trace(
            go.Scatter(
                x=eval_results.get("bkt_cal_pred", []),
                y=eval_results.get("bkt_cal_true", []),
                mode="lines+markers",
                name="BKT Baseline",
                line=dict(color="#2A9D8F", width=2, dash="dot"),
                marker=dict(size=7),
            )
        )
    fig.add_trace(
        go.Scatter(
            x=eval_results.get("base_cal_pred", []),
            y=eval_results.get("base_cal_true", []),
            mode="lines+markers",
            name="Adaptive Topic Baseline",
            line=dict(color="#E07A5F", width=2),
            marker=dict(size=7),
        )
    )
    fig.update_layout(
        title="Probability Calibration Curve (10 Bins)",
        xaxis=dict(title="Predicted Success Probability", range=[0, 1], gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="Observed Accuracy", range=[0, 1], gridcolor="rgba(128,128,128,0.18)"),
        height=430,
        margin=dict(l=20, r=20, t=55, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def render_learning_curve(history: list[dict[str, object]]) -> go.Figure:
    fig = go.Figure()
    if history:
        history_df = pd.DataFrame(history)
        for topic, rows in history_df.groupby("Topic", sort=False):
            fig.add_trace(
                go.Scatter(x=rows["Step"], y=rows["Mastery After"], mode="lines+markers", name=str(topic))
            )
    fig.update_layout(
        title="Learning curve — estimated mastery after each answer",
        xaxis=dict(title="Attempt", gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="Estimated mastery (%)", range=[0, 100], gridcolor="rgba(128,128,128,0.18)"),
        height=340,
        margin=dict(l=20, r=20, t=50, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def render_prediction_curve(history: list[dict[str, object]]) -> go.Figure:
    fig = go.Figure()
    fig.add_hrect(
        y0=0.70,
        y1=0.75,
        fillcolor="rgba(46, 134, 171, 0.12)",
        line_width=0,
        annotation_text="70-75% target zone",
        annotation_position="top left",
    )
    if history:
        history_df = pd.DataFrame(history)
        colors = ["#2E86AB" if float(v) >= 0.5 else "#E07A5F" for v in history_df["Correct"]]
        fig.add_trace(
            go.Scatter(
                x=history_df["Step"],
                y=history_df["Prediction"],
                mode="lines+markers",
                marker=dict(color=colors, size=10),
                name="Predicted success",
                customdata=history_df["Outcome"],
                hovertemplate="Attempt %{x}<br>Predicted %{y:.1%}<br>Outcome %{customdata}<extra></extra>",
            )
        )
    fig.add_hline(y=0.72, line_dash="dash", line_color="gray", annotation_text="72% target")
    fig.update_layout(
        title="Prediction and outcome by attempt",
        xaxis=dict(title="Attempt", gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="Predicted success", range=[0, 1], tickformat=".0%", gridcolor="rgba(128,128,128,0.18)"),
        height=340,
        margin=dict(l=20, r=20, t=50, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig
