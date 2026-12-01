"""Validation & Calibration tab renderer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.charts import render_calibration_chart


def render_validation_tab(eval_results: dict[str, object]) -> None:
    st.subheader("Held-out student evaluation")
    st.caption(
        "Measures next-response prediction and probability calibration on held-out learners (80/20 student split) "
        "using fixed Elo (k_student=0.40, k_item=0.15) and BKT (p_learn=0.12, p_guess=0.20, p_slip=0.12) parameters. "
        "All sequential models update per topic from the same observed responses. These metrics evaluate predictive fit "
        "and calibration, not causal learning gains."
    )
    metrics_df = eval_results.get("metrics_table")
    stage_df = eval_results.get("stage_metrics_table")
    topic_df = eval_results.get("topic_metrics_table")
    if isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
        elo_row = metrics_df.loc[metrics_df["Model"] == "Multi-Skill Elo KT"]
        base_row = metrics_df.loc[metrics_df["Model"] == "Item-Difficulty Baseline"]
        if base_row.empty:
            base_row = metrics_df.loc[metrics_df["Model"] == "Adaptive Topic Baseline"]
        if not elo_row.empty and not base_row.empty:
            k1, k2, k3, k4 = st.columns(4)
            elo_auc = float(elo_row["ROC-AUC"].iloc[0])
            base_auc = float(base_row["ROC-AUC"].iloc[0])
            elo_acc = float(elo_row["Accuracy"].iloc[0])
            base_acc = float(base_row["Accuracy"].iloc[0])
            elo_brier = float(elo_row["Brier Score"].iloc[0])
            base_brier = float(base_row["Brier Score"].iloc[0])
            elo_ece = float(elo_row["ECE"].iloc[0])
            base_ece = float(base_row["ECE"].iloc[0])
            k1.metric("Multi-Skill Elo ROC-AUC", f"{elo_auc:.4f}", f"{elo_auc - base_auc:+.4f} vs item baseline")
            k2.metric("Multi-Skill Elo Accuracy", f"{elo_acc:.1%}", f"{(elo_acc - base_acc) * 100:+.1f} pp vs item baseline")
            k3.metric("Multi-Skill Elo Brier Score", f"{elo_brier:.4f}", f"{elo_brier - base_brier:+.4f} vs item baseline", delta_color="inverse")
            k4.metric("Multi-Skill Elo ECE", f"{elo_ece:.4f}", f"{elo_ece - base_ece:+.4f} vs item baseline", delta_color="inverse")

        with st.container(border=True):
            st.markdown("**Overall Held-Out Performance (Elo vs. BKT vs. Baselines)**")
            st.dataframe(metrics_df, width="stretch", hide_index=True)

        if isinstance(stage_df, pd.DataFrame) and not stage_df.empty:
            with st.container(border=True):
                st.markdown("**Cold-Start & Within-Topic Adaptation by Attempt Range**")
                st.caption(
                    "Attempt 1 measures cold-start prediction on a learner's first encounter with a topic; "
                    "later ranges measure per-topic adaptation as more responses in that topic are observed."
                )
                st.dataframe(stage_df, width="stretch", hide_index=True)

        if isinstance(topic_df, pd.DataFrame) and not topic_df.empty:
            with st.container(border=True):
                st.markdown("**Per-Topic Held-Out Predictive Performance**")
                st.dataframe(topic_df, width="stretch", hide_index=True)

        with st.container(border=True):
            st.plotly_chart(render_calibration_chart(eval_results), width="stretch")
    else:
        eval_msg = str(
            eval_results.get("eval_status")
            or "Not enough held-out test interactions to compute validation metrics."
        )
        st.warning(eval_msg)
