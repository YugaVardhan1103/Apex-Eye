"""Streamlit dashboard for Adaptive Mastery & Next-Question Recommender."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.data_loader import load_dataset
from src.model import MultiSkillElo, evaluate_predictions
from src.recommender import recommend_next_questions


def main() -> None:
    st.set_page_config(page_title="Adaptive Mastery", layout="wide")
    st.title("Adaptive Mastery & Next-Question Recommender")
    st.caption("Multi-Skill Elo knowledge tracing with ~70-75% target success probability selection")

    with st.sidebar:
        st.header("Configuration")
        dataset_choice = st.selectbox("Dataset", ["Synthetic Fallback", "ASSISTments 2009-2010", "EdNet KT1"])
        uploaded = st.file_uploader("Upload CSV (optional)", type=["csv"])
        k_student = st.slider("Student Elo K-factor", 0.05, 1.0, 0.35, 0.05)
        k_question = st.slider("Question Elo K-factor", 0.05, 1.0, 0.15, 0.05)
        target_prob = st.slider("Target Success Probability", 0.50, 0.90, 0.725, 0.025)

    source_map = {
        "Synthetic Fallback": "synthetic",
        "ASSISTments 2009-2010": "assistments",
        "EdNet KT1": "ednet",
    }
    df = load_dataset(source=source_map[dataset_choice], path=uploaded)

    model = MultiSkillElo(k_student=k_student, k_question=k_question)
    scored_df = model.fit_and_predict(df)
    metrics = evaluate_predictions(scored_df["correct"], scored_df["pred_prob"])

    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Interactions", f"{len(scored_df):,}")
    col2.metric("ROC-AUC", f"{metrics['roc_auc']:.3f}")
    col3.metric("Accuracy", f"{metrics['accuracy']:.3f}")
    col4.metric("Brier Score", f"{metrics['brier_score']:.3f}")

    st.subheader("Calibration Curve")
    cal_df = pd.DataFrame(
        {
            "Predicted Probability": metrics["calibration_pred"],
            "Observed Accuracy": metrics["calibration_true"],
        }
    ).set_index("Predicted Probability")
    st.line_chart(cal_df)

    st.subheader("Next-Question Recommendation")
    student_ids = sorted(scored_df["student_id"].unique().tolist())
    selected_student = st.selectbox("Select Student", student_ids)
    attempted = set(scored_df.loc[scored_df["student_id"] == selected_student, "question_id"])

    recs = recommend_next_questions(
        model=model,
        student_id=selected_student,
        attempted_questions=attempted,
        target_prob=target_prob,
        top_k=5,
    )
    st.dataframe(recs, use_container_width=True)


if __name__ == "__main__":
    main()
