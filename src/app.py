from __future__ import annotations

from pathlib import Path
from io import BytesIO
from copy import deepcopy
import hashlib
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.data_loader import inspect_data_quality, load_interactions, split_by_student
from src.model import MultiSkillElo
from src.recommender import recommend_next_question


PERSONA_RATINGS = {
    "Fast Learner": 1.35,
    "Struggling Learner": -1.25,
    "New Student": 0.0,
}


@st.cache_resource(show_spinner="Preparing learner model…")
def load_and_train(
    data_bytes: bytes | None = None,
) -> tuple[MultiSkillElo, dict[str, object], list[str], int, bool, dict[str, object]]:
    df = load_interactions(BytesIO(data_bytes)) if data_bytes else load_interactions()
    quality_report = inspect_data_quality(df)
    train_df, test_df = split_by_student(df, test_size=0.2, seed=42)
    model = MultiSkillElo(k_student=0.40, k_item=0.15).fit(train_df)
    eval_results = model.evaluate(test_df, n_bins=10)
    topics = sorted(model.topic_items.keys())
    has_question_text = "question_text" in df.columns and df["question_text"].str.strip().ne("").any()
    return model, eval_results, topics, len(df), bool(has_question_text), quality_report


def _init_session(model: MultiSkillElo, persona_name: str = "New Student") -> None:
    if persona_name not in PERSONA_RATINGS:
        persona_name = "New Student"
    user_id = "LIVE_SIM_USER"
    session_model = deepcopy(model)
    st.session_state["sim_user_id"] = user_id
    st.session_state["persona"] = persona_name
    st.session_state["sim_model"] = session_model
    st.session_state["attempted_ids"] = set()
    st.session_state["history"] = []
    session_model.student_ratings.pop(user_id, None)
    session_model.initialize_student_profile(user_id, PERSONA_RATINGS[persona_name])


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
        title="Estimated Mastery % Across All Topics (Model Estimate)",
        xaxis=dict(title="Estimated Mastery (%)", range=[0, 100]),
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
            name="Adaptive Topic Baseline",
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
            "Outcome": "Simulated: Correct" if correct == 1 else "Simulated: Wrong",
            "Estimated Mastery Change": f"{prior_mastery:.1f}% -> {new_mastery:.1f}%",
            "Mastery Before": prior_mastery,
            "Mastery After": new_mastery,
            "Prediction": float(rec.get("predicted_success", 0.0)),
            "Correct": correct,
        }
    )


def _render_learning_curve(history: list[dict[str, object]]) -> go.Figure:
    fig = go.Figure()
    if history:
        history_df = pd.DataFrame(history)
        for topic, rows in history_df.groupby("Topic", sort=False):
            fig.add_trace(go.Scatter(
                x=rows["Step"], y=rows["Mastery After"], mode="lines+markers", name=str(topic)
            ))
    fig.update_layout(
        title="Learning curve — estimated mastery after each answer",
        xaxis_title="Attempt",
        yaxis=dict(title="Estimated mastery (%)", range=[0, 100]),
        height=340,
        margin=dict(l=20, r=20, t=50, b=35),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _render_prediction_curve(history: list[dict[str, object]]) -> go.Figure:
    fig = go.Figure()
    if history:
        history_df = pd.DataFrame(history)
        colors = ["#2E86AB" if int(v) else "#E07A5F" for v in history_df["Correct"]]
        fig.add_trace(go.Scatter(
            x=history_df["Step"], y=history_df["Prediction"], mode="lines+markers",
            marker=dict(color=colors, size=10), name="Predicted success",
            customdata=history_df["Outcome"],
            hovertemplate="Attempt %{x}<br>Predicted %{y:.1%}<br>Outcome %{customdata}<extra></extra>",
        ))
    fig.add_hline(y=0.72, line_dash="dash", line_color="gray", annotation_text="72% target")
    fig.update_layout(
        title="Prediction and outcome by attempt",
        xaxis_title="Attempt", yaxis=dict(title="Predicted success", range=[0, 1], tickformat=".0%"),
        height=340, margin=dict(l=20, r=20, t=50, b=35), showlegend=False,
    )
    return fig


def main() -> None:
    st.set_page_config(page_title="ApexEye", layout="wide")
    st.markdown(
        """
        <style>
        .stApp { background: #f5f8fc; }
        [data-testid="stHeader"] { background: rgba(245, 248, 252, 0.85); }
        [data-testid="stSidebar"] { background: #edf3f8; }
        .block-container { padding-top: 2rem; padding-bottom: 3rem; }
        .apex-hero {
            padding: 1.5rem 1.8rem; margin: 0 0 1rem 0; border-radius: 18px;
            color: white; background: linear-gradient(120deg, #102b46 0%, #176b78 100%);
            box-shadow: 0 10px 28px rgba(16, 43, 70, .14);
        }
        .apex-kicker { color: #9ee2dc; font-size: .75rem; font-weight: 700;
            letter-spacing: .14em; text-transform: uppercase; }
        .apex-hero h1 { color: white; margin: .35rem 0 .3rem 0; font-size: 2.1rem; }
        .apex-hero p { color: #dbeaf1; margin: 0; font-size: 1rem; }
        div[data-testid="stMetric"] {
            background: white; padding: 1rem 1.1rem; border: 1px solid #e3eaf1;
            border-radius: 14px; box-shadow: 0 3px 12px rgba(16, 43, 70, .04);
        }
        div[data-testid="stMetricLabel"] p { color: #526579; }
        .stButton > button { border-radius: 10px; font-weight: 600; }
        div[data-testid="stTabs"] button { font-weight: 650; }
        </style>
        <div class="apex-hero">
          <div class="apex-kicker">Adaptive practice · Elo knowledge tracing</div>
          <h1>ApexEye</h1>
          <p>Find the next useful question for every learner, one response at a time.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    with st.sidebar:
        st.header("Your data")
        st.caption("Upload interaction history or explore with the built-in demo dataset.")
        interaction_file = st.file_uploader(
            "Upload interaction CSV (optional)", type=["csv"],
            help="Use columns user_id, problem_id, skill_id, correct. question_text is optional.",
        )
        with st.expander("CSV format", expanded=False):
            st.caption("Required columns: user_id, problem_id, skill_id, correct. Add question_text to preview prompts.")
            st.code(
                "user_id,problem_id,skill_id,correct\n"
                "student_1,q1,Algebra,1\n"
                "student_1,q2,Algebra,0\n"
                "student_2,q1,Algebra,1",
                language="csv",
            )
        data_bytes = interaction_file.getvalue() if interaction_file else None
        dataset_key = hashlib.sha256(data_bytes).hexdigest() if data_bytes is not None else "demo"
        if st.button("Reload model", width="stretch"):
            load_and_train.clear()
            st.session_state.pop("active_dataset_key", None)
            st.rerun()

    try:
        model, eval_results, topics, row_count, has_question_text, quality_report = load_and_train(data_bytes)
    except ValueError as exc:
        st.error(f"Uploaded CSV validation failed: {exc}")
        st.info("Fix the CSV columns or remove the uploaded file in the sidebar to return to generated demo data.")
        return
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not parse the uploaded CSV file: {exc}")
        st.info("Ensure the file is a valid UTF-8 CSV or remove it in the sidebar to return to generated demo data.")
        return

    if data_bytes:
        st.success(f"Using uploaded data · {row_count:,} valid interactions · 80/20 learner split")
    else:
        st.info(f"Exploring with generated demo data · {row_count:,} interactions · not real learner evidence")

    quality_warnings = quality_report.get("warnings")
    if isinstance(quality_warnings, list):
        for warning_msg in quality_warnings:
            st.warning(str(warning_msg))

    if "sim_user_id" not in st.session_state or st.session_state.get("active_dataset_key") != dataset_key:
        current_persona = str(st.session_state.get("persona", "New Student"))
        _init_session(model, current_persona)
        st.session_state["active_dataset_key"] = dataset_key
    base_model = model
    model = st.session_state["sim_model"]

    tab1, tab2 = st.tabs(["▶  Practice simulator", "◉  Model evaluation"])

    with tab1:
        st.subheader("Choose a learner profile")
        st.caption("Switch profiles to see how the same topic leads to a different next-question recommendation.")
        p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([1, 1, 1, 1, 2])
        if p_col1.button("Fast Learner", width="stretch"):
            _init_session(base_model, "Fast Learner")
            st.rerun()
        if p_col2.button("Struggling Learner", width="stretch"):
            _init_session(base_model, "Struggling Learner")
            st.rerun()
        if p_col3.button("New Student", width="stretch"):
            _init_session(base_model, "New Student")
            st.rerun()
        if p_col4.button("Reset Session", width="stretch"):
            _init_session(base_model, str(st.session_state.get("persona", "New Student")))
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

        st.subheader("Recommended next question")
        problem_id_str = str(rec.get("problem_id", "N/A"))
        can_answer = bool(problem_id_str) and problem_id_str != "N/A"
        pred_success_pct = f"{float(rec.get('predicted_success', 0.0)) * 100:.1f}%" if can_answer else "N/A"
        mastery_pct_val = f"{float(rec.get('mastery_pct', model.get_mastery_pct(user_id, selected_topic))):.1f}%"
        diff_tier = str(rec.get("difficulty_tier", "N/A")).title()

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Question ID", problem_id_str)
        c2.metric("Predicted Success %", pred_success_pct)
        c3.metric("Estimated Topic Mastery %", mastery_pct_val)
        c4.metric("Difficulty Tier", diff_tier)

        st.success(str(rec.get("explanation", "")))

        if has_question_text and data_bytes:
            uploaded_df = load_interactions(BytesIO(data_bytes))
            matching = uploaded_df.loc[uploaded_df["problem_id"] == problem_id_str, "question_text"]
            question_text = matching.iloc[0] if not matching.empty else ""
            if question_text.strip():
                st.markdown("**Question preview**")
                st.write(question_text)
                st.caption(
                    "Question text is shown for context only. This app does not include an answer key "
                    "and does not grade question text; use the simulation buttons below to step the model."
                )
            else:
                st.caption("No question text is available for this item. This app does not grade question text.")
        else:
            st.caption("This demo dataset contains item IDs, not question text. Upload a question_text column to preview prompts (not graded).")

        st.caption("**Simulated response controls** (model demo only — not graded):")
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

        st.subheader("Session curves (estimated mastery & simulated outcomes)")
        st.caption(
            "These curves plot model-generated mastery estimates and predicted success across simulated answers "
            "in this browser session — they are model estimates, not measured learning outcomes."
        )
        curve_left, curve_right = st.columns(2)
        curve_left.plotly_chart(_render_learning_curve(st.session_state["history"]), width="stretch")
        curve_right.plotly_chart(_render_prediction_curve(st.session_state["history"]), width="stretch")

    with tab2:
        st.subheader("Held-out student evaluation")
        st.caption(
            "Measures next-response prediction and probability calibration on held-out learners (80/20 student split). "
            "Both Multi-Skill Elo KT and the Adaptive Topic Baseline start from the training-set topic prior and update "
            "sequentially from the same observed responses. These metrics evaluate predictive fit, not causal learning gains."
        )
        metrics_df = eval_results.get("metrics_table")
        stage_df = eval_results.get("stage_metrics_table")
        if isinstance(metrics_df, pd.DataFrame) and not metrics_df.empty:
            st.markdown("**Overall Held-Out Performance**")
            st.dataframe(metrics_df, width="stretch", hide_index=True)

            if isinstance(stage_df, pd.DataFrame) and not stage_df.empty:
                st.markdown("**Cold-Start & Sequence Adaptation by Attempt Range**")
                st.caption(
                    "Attempt 1 measures cold-start prediction before any learner-specific history; "
                    "later ranges measure how quickly each model adapts as more responses are observed."
                )
                st.dataframe(stage_df, width="stretch", hide_index=True)

            st.plotly_chart(_render_calibration_chart(eval_results), width="stretch")
        else:
            eval_msg = str(
                eval_results.get("eval_status")
                or "Not enough held-out test interactions to compute validation metrics."
            )
            st.warning(eval_msg)


if __name__ == "__main__":
    main()
