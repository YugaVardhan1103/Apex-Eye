"""Validation & Calibration tab renderer."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.ui.charts import render_calibration_chart


def render_validation_tab(eval_results: dict[str, object]) -> None:
    st.subheader("Held-out student evaluation")
    st.caption(
        "Measures next-response prediction and probability calibration on held-out learners (80/20 student split). "
        "Multi-Skill Elo KT, BKT Baseline, and Adaptive Topic Baseline all start from the training-set topic prior "
        "and update sequentially from the same observed responses. These metrics evaluate predictive fit, not causal learning gains."
    )
    metrics_df = eval_results.get("metrics_table")
    stage_df = eval_results.get("stage_metrics_table")
    if isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
        elo_row = metrics_df.loc[metrics_df["Model"] == "Multi-Skill Elo KT"]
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
            k1.metric("Multi-Skill Elo ROC-AUC", f"{elo_auc:.4f}", f"{elo_auc - base_auc:+.4f} vs baseline")
            k2.metric("Multi-Skill Elo Accuracy", f"{elo_acc:.1%}", f"{(elo_acc - base_acc) * 100:+.1f} pp vs baseline")
            k3.metric("Multi-Skill Elo Brier Score", f"{elo_brier:.4f}", f"{elo_brier - base_brier:+.4f} vs baseline", delta_color="inverse")
            k4.metric("Multi-Skill Elo ECE", f"{elo_ece:.4f}", f"{elo_ece - base_ece:+.4f} vs baseline", delta_color="inverse")

        with st.container(border=True):
            st.markdown("**Overall Held-Out Performance (Elo vs. BKT vs. Baselines)**")
            st.dataframe(metrics_df, width="stretch", hide_index=True)

        if isinstance(stage_df, pd.DataFrame) and not stage_df.empty:
            with st.container(border=True):
                st.markdown("**Cold-Start & Sequence Adaptation by Attempt Range**")
                st.caption(
                    "Attempt 1 measures cold-start prediction before any learner-specific history; "
                    "later ranges measure how quickly each model adapts as more responses are observed."
                )
                st.dataframe(stage_df, width="stretch", hide_index=True)

        with st.container(border=True):
            st.plotly_chart(render_calibration_chart(eval_results), width="stretch")
    else:
        eval_msg = str(
            eval_results.get("eval_status")
            or "Not enough held-out test interactions to compute validation metrics."
        )
        st.warning(eval_msg)
