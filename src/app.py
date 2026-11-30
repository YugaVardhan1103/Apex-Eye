from __future__ import annotations

from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import load_interactions, split_by_student
from src.model import MultiSkillElo
from src.recommender import recommend_next_question


PERSONA_RATINGS = {
    "Fast Learner": 1.35,
    "Struggling Learner": -1.25,
    "New Student": 0.0,
}


@st.cache_resource
def load_and_train() -> tuple[MultiSkillElo, dict[str, object], list[str]]:
    df = load_interactions()
    train_df, test_df = split_by_student(df, test_size=0.2, seed=42)
    model = MultiSkillElo(k_student=0.40, k_item=0.15).fit(train_df)
    eval_results = model.evaluate(test_df, n_bins=10)
    topics = sorted(model.topic_items.keys())
    return model, eval_results, topics


def _init_session(model: MultiSkillElo, persona_name: str = "New Student") -> None:
    user_id = "LIVE_SIM_USER"
    st.session_state["sim_user_id"] = user_id
    st.session_state["persona"] = persona_name
    st.session_state["attempted_ids"] = set()
    st.session_state["history"] = []
    if hasattr(model, "student_topic_ratings") and isinstance(model.student_topic_ratings, dict):
        model.student_topic_ratings.pop(user_id, None)
    if hasattr(model, "student_ratings") and isinstance(model.student_ratings, dict):
        model.student_ratings.pop(user_id, None)
    model.initialize_student_profile(user_id, PERSONA_RATINGS[persona_name])


def _render_mastery_chart(model: MultiSkillElo, user_id: str, topics: list[str]) -> go.Figure:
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
        title="Live Mastery % Across All Topics",
        xaxis=dict(title="Mastery (%)", range=[0, 100]),
        yaxis=dict(title="Topic"),
        height=320,
        margin=dict(l=20, r=20, t=45, b=30),
    )
    return fig


def _render_calibration_chart(eval_results: dict[str, object]) -> go.Figure:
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
    fig.add_trace(
        go.Scatter(
            x=eval_results.get("base_cal_pred", []),
            y=eval_results.get("base_cal_true", []),
            mode="lines+markers",
            name="Topic Accuracy Baseline",
            line=dict(color="#E07A5F", width=2),
            marker=dict(size=7),
        )
    )
    fig.update_layout(
        title="Probability Calibration Curve (10 Bins)",
        xaxis=dict(title="Predicted Success Probability", range=[0, 1]),
        yaxis=dict(title="Observed Accuracy", range=[0, 1]),
        height=440,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _record_attempt(
    model: MultiSkillElo,
    user_id: str,
    topic: str,
    rec: dict[str, object],
    correct: int,
) -> None:
    problem_id = str(rec.get("problem_id", ""))
    if not problem_id or problem_id == "N/A":
        return
    prior_mastery = float(model.get_mastery_pct(user_id, topic))
    model.update(user_id, problem_id, topic, correct)
    new_mastery = float(model.get_mastery_pct(user_id, topic))
    st.session_state["attempted_ids"].add(problem_id)
    st.session_state["history"].append(
        {
            "Step": len(st.session_state["history"]) + 1,
            "Topic": topic,
            "Question ID": problem_id,
            "Difficulty Tier": str(rec.get("difficulty_tier", "unknown")),
            "Predicted Success": f"{float(rec.get('predicted_success', 0.0)) * 100:.1f}%",
            "Outcome": "Correct" if correct == 1 else "Wrong",
            "Mastery Change": f"{prior_mastery:.1f}% -> {new_mastery:.1f}%",
        }
    )


def main() -> None:
    st.set_page_config(page_title="ApexEye", layout="wide")
    st.title("ApexEye — Adaptive Mastery & Next-Question Recommender")
    st.caption("Multi-Skill Elo Knowledge Tracing with 70-75% Optimal Challenge Zone Selection")

    model, eval_results, topics = load_and_train()

    if "sim_user_id" not in st.session_state:
        _init_session(model, "New Student")

    tab1, tab2 = st.tabs(["Live Learner Simulator", "Validation & Calibration"])

    with tab1:
        st.subheader("Learner Persona Presets")
        p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([1, 1, 1, 1, 2])
        if p_col1.button("Fast Learner", width="stretch"):
            _init_session(model, "Fast Learner")
            st.rerun()
        if p_col2.button("Struggling Learner", width="stretch"):
            _init_session(model, "Struggling Learner")
            st.rerun()
        if p_col3.button("New Student", width="stretch"):
            _init_session(model, "New Student")
            st.rerun()
        if p_col4.button("Reset Session", width="stretch"):
            _init_session(model, str(st.session_state.get("persona", "New Student")))
            st.rerun()
        p_col5.info(
            f"Active Persona: **{st.session_state['persona']}** | Attempts: **{len(st.session_state['history'])}**"
        )

        if not topics:
            st.warning("No topics available from the trained model.")
            return

        selected_topic = st.selectbox("Select Topic", topics)
        user_id = str(st.session_state["sim_user_id"])
        candidate_items = model.topic_items.get(selected_topic, [])

        rec = recommend_next_question(
            model=model,
            user_id=user_id,
            skill_id=selected_topic,
            candidate_items=candidate_items,
            attempted_ids=st.session_state["attempted_ids"],
            target_prob=0.72,
        )

        st.subheader("Recommended Next Question")
        problem_id_str = str(rec.get("problem_id", "N/A"))
        can_answer = bool(problem_id_str) and problem_id_str != "N/A"
        pred_success_pct = f"{float(rec.get('predicted_success', 0.0)) * 100:.1f}%" if can_answer else "N/A"
        mastery_pct_val = f"{float(rec.get('mastery_pct', model.get_mastery_pct(user_id, selected_topic))):.1f}%"
        diff_tier = str(rec.get("difficulty_tier", "N/A")).title()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Question ID", problem_id_str)
        c2.metric("Predicted Success %", pred_success_pct)
        c3.metric("Topic Mastery %", mastery_pct_val)
        c4.metric("Difficulty Tier", diff_tier)

        st.success(str(rec.get("explanation", "")))

        act1, act2, _ = st.columns([1, 1, 2])
        if act1.button(
            "Simulate: Answered Correct",
            type="primary",
            disabled=not can_answer,
            width="stretch",
        ):
            _record_attempt(model, user_id, selected_topic, rec, 1)
            st.rerun()

        if act2.button(
            "Simulate: Answered Wrong",
            disabled=not can_answer,
            width="stretch",
        ):
            _record_attempt(model, user_id, selected_topic, rec, 0)
            st.rerun()

        left_col, right_col = st.columns([1, 1])
        with left_col:
            st.plotly_chart(_render_mastery_chart(model, user_id, topics), width="stretch")
        with right_col:
            st.markdown("**Session Interaction History**")
            if st.session_state["history"]:
                history_df = pd.DataFrame(st.session_state["history"]).iloc[::-1]
                st.dataframe(history_df, width="stretch", hide_index=True)
            else:
                st.caption("No interactions simulated yet. Click one of the simulation buttons above.")

    with tab2:
        st.subheader("Held-Out Test Sequence Evaluation (80/20 Student Split)")
        metrics_df = eval_results.get("metrics_table")
        if isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
            st.dataframe(metrics_df, width="stretch", hide_index=True)
            st.plotly_chart(_render_calibration_chart(eval_results), width="stretch")
        else:
            st.warning("Not enough held-out test interactions to compute validation metrics.")


if __name__ == "__main__":
    main()