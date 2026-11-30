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

from src.data_loader import (
    align_interactions_to_question_bank,
    get_builtin_dataset_path,
    inspect_data_quality,
    load_interactions,
    load_question_bank,
    split_by_student,
)
from src.doc_practice import (
    build_practice_model,
    check_objective_answer,
    detect_questions_from_units,
    has_checkable_answer_key,
    parse_choices,
)
from src.doc_preview import extract_document_preview
from src.model import MultiSkillElo
from src.recommender import recommend_next_question


PERSONA_RATINGS = {
    "Fast Learner": 2.30,
    "Average Learner": 1.15,
    "Struggling Learner": -0.15,
}


@st.cache_resource(show_spinner="Preparing learner model…")
def load_and_train(
    data_bytes: bytes | None = None,
    topic_mapping_items: tuple[tuple[str, str], ...] = (),
) -> tuple[MultiSkillElo, dict[str, object], list[str], int, bool, dict[str, object], dict[str, object]]:
    df = load_interactions(BytesIO(data_bytes)) if data_bytes else load_interactions()
    qb_df = load_question_bank()
    alignment_report: dict[str, object] = {}
    if qb_df is not None:
        df, alignment_report = align_interactions_to_question_bank(df, qb_df, dict(topic_mapping_items))
        topics = [str(t) for t in alignment_report.get("canonical_topics", [])]  # type: ignore[union-attr]
    else:
        topics = []

    quality_report = inspect_data_quality(df)
    train_df, test_df = split_by_student(df, test_size=0.2, seed=42)
    model = MultiSkillElo(k_student=0.40, k_item=0.15).fit(train_df)
    if not topics:
        topics = sorted(model.topic_items.keys())
    eval_results = model.evaluate(test_df, n_bins=10)
    has_question_text = "question_text" in df.columns and df["question_text"].str.strip().ne("").any()
    return model, eval_results, topics, len(df), bool(has_question_text), quality_report, alignment_report


@st.cache_data(show_spinner="Extracting document preview…")
def parse_uploaded_file(filename: str, data_bytes: bytes) -> dict[str, object]:
    return extract_document_preview(filename, data_bytes)


def _render_document_preview(doc_preview: dict[str, object]) -> None:
    filename = str(doc_preview.get("filename", "uploaded_file"))
    file_type = str(doc_preview.get("file_type", "FILE"))
    status = str(doc_preview.get("status", "ok"))
    message = str(doc_preview.get("message", ""))
    interaction_note = str(doc_preview.get("interaction_note", ""))
    sections = doc_preview.get("sections", [])
    preview_df = doc_preview.get("preview_df")

    with st.expander(f"Document preview — {filename} ({file_type})", expanded=True):
        st.caption(
            "Read-only document preview. The recommender has not generated or graded questions "
            "from this file; the built-in demo model remains active below."
        )
        if status == "error":
            st.error(message)
        elif status == "warning":
            st.warning(message)
        elif message:
            st.info(message)

        if interaction_note:
            st.caption(f"Schema check (not used as interaction history): {interaction_note}")

        if isinstance(preview_df, pd.DataFrame):
            if preview_df.empty:
                st.caption("The CSV has headers but 0 data rows.")
            else:
                st.dataframe(preview_df, width="stretch", hide_index=True)

        if isinstance(sections, list) and sections:
            for label, content in sections:
                st.markdown(f"**{label}**")
                st.text(str(content))


def _init_session(model: MultiSkillElo, persona_name: str = "Average Learner") -> None:
    if persona_name not in PERSONA_RATINGS:
        persona_name = "Average Learner"
    user_id = "LIVE_SIM_USER"
    session_model = deepcopy(model)
    st.session_state["sim_user_id"] = user_id
    st.session_state["persona"] = persona_name
    st.session_state["sim_model"] = session_model
    st.session_state["attempted_ids"] = set()
    st.session_state["history"] = []
    session_model.student_ratings.pop(user_id, None)
    session_model.initialize_student_profile(user_id, PERSONA_RATINGS[persona_name])


def _inject_custom_styles() -> None:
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
        xaxis=dict(title="Estimated Mastery (%)", range=[0, 100], gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="Topic"),
        height=320,
        margin=dict(l=20, r=20, t=45, b=30),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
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
        xaxis=dict(title="Predicted Success Probability", range=[0, 1], gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="Observed Accuracy", range=[0, 1], gridcolor="rgba(128,128,128,0.18)"),
        height=430,
        margin=dict(l=20, r=20, t=55, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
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
            "Difficulty": str(rec.get("difficulty_tier", "medium")).title(),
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
        xaxis=dict(title="Attempt", gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="Estimated mastery (%)", range=[0, 100], gridcolor="rgba(128,128,128,0.18)"),
        height=340,
        margin=dict(l=20, r=20, t=50, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


def _render_prediction_curve(history: list[dict[str, object]]) -> go.Figure:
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
        xaxis=dict(title="Attempt", gridcolor="rgba(128,128,128,0.18)"),
        yaxis=dict(title="Predicted success", range=[0, 1], tickformat=".0%", gridcolor="rgba(128,128,128,0.18)"),
        height=340,
        margin=dict(l=20, r=20, t=50, b=35),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    return fig


def _init_doc_practice_session(questions: list[dict[str, object]], persona_name: str = "Average Learner") -> None:
    if persona_name not in PERSONA_RATINGS:
        persona_name = "Average Learner"
    doc_user_id = "DOC_PRACTICE_USER"
    practice_model = build_practice_model(questions)
    practice_model.initialize_student_profile(doc_user_id, PERSONA_RATINGS[persona_name])
    st.session_state["doc_sim_user_id"] = doc_user_id
    st.session_state["doc_persona"] = persona_name
    st.session_state["doc_sim_model"] = practice_model
    st.session_state["doc_attempted_ids"] = set()
    st.session_state["doc_history"] = []
    st.session_state["doc_last_feedback"] = None


def _normalize_edited_questions(edited_df: pd.DataFrame) -> list[dict[str, object]]:
    cleaned: list[dict[str, object]] = []
    for idx, row in enumerate(edited_df.to_dict(orient="records"), start=1):
        prompt = str(row.get("prompt", "") or "").strip()
        if not prompt:
            continue
        qid = str(row.get("question_id", "") or "").strip() or f"DOC_Q{idx:02d}"
        topic = str(row.get("topic", "") or "").strip() or "General"
        q_type = str(row.get("question_type", "open_ended") or "open_ended").strip()
        if q_type not in {"multiple_choice", "true_false", "open_ended"}:
            q_type = "open_ended"
        try:
            beta = float(row.get("estimated_difficulty", 0.0) or 0.0)
        except (TypeError, ValueError):
            beta = 0.0
        beta = round(max(-4.0, min(4.0, beta)), 2)
        tier = "easy" if beta <= -0.4 else ("medium" if beta <= 0.45 else "hard")
        cleaned.append(
            {
                "question_id": qid,
                "source_ref": str(row.get("source_ref", "") or "Manual").strip() or "Manual",
                "prompt": prompt,
                "question_type": q_type,
                "choices": str(row.get("choices", "") or "").strip(),
                "answer_key": str(row.get("answer_key", "") or "").strip(),
                "topic": topic,
                "estimated_difficulty": beta,
                "difficulty_tier": tier,
                "tag_confidence": str(row.get("tag_confidence", "Manual") or "Manual").strip(),
            }
        )
    return cleaned


def _record_doc_attempt(
    doc_model: MultiSkillElo,
    doc_user_id: str,
    topic: str,
    question: dict[str, object],
    rec: dict[str, object],
    correct: int,
    method_label: str,
) -> None:
    qid = str(question.get("question_id", ""))
    prior_mastery = float(doc_model.get_mastery_pct(doc_user_id, topic))
    doc_model.update(doc_user_id, qid, topic, correct)
    new_mastery = float(doc_model.get_mastery_pct(doc_user_id, topic))
    st.session_state["doc_attempted_ids"].add(qid)
    st.session_state["doc_history"].append(
        {
            "Step": len(st.session_state["doc_history"]) + 1,
            "Question ID": qid,
            "Source": str(question.get("source_ref", "")),
            "Topic": topic,
            "Est. Difficulty": str(question.get("difficulty_tier", "medium")).title(),
            "Check Method": method_label,
            "Outcome": "Correct" if correct == 1 else "Incorrect",
            "Estimated Mastery Change": f"{prior_mastery:.1f}% -> {new_mastery:.1f}%",
        }
    )


def _render_document_practice_tab(doc_preview: dict[str, object], raw_bytes: bytes | None) -> None:
    filename = str(doc_preview.get("filename", "document"))
    status = str(doc_preview.get("status", "error"))
    message = str(doc_preview.get("message", ""))
    units = doc_preview.get("units", [])

    st.subheader(f"Document-to-Practice Question Bank — {filename}")
    st.caption(
        "Practice results here reflect your session on document-derived questions and are kept separate "
        "from held-out model validation metrics. Difficulty values are heuristic estimates based on "
        "content and structure, not observed student performance, and do not prove learning gains."
    )

    if status == "error" or not isinstance(units, list) or len(units) == 0:
        if status == "error":
            st.error(message)
        else:
            st.warning(message or "No extractable text was available to detect questions.")
        st.info(
            "If this is a scanned PDF or legacy .doc/.ppt file, run OCR or convert to .docx/.pptx first. "
            "The built-in demo simulator remains available in the next tab."
        )
        return

    doc_key = hashlib.sha256(raw_bytes).hexdigest() if raw_bytes is not None else filename
    if st.session_state.get("active_doc_key") != doc_key:
        detected = detect_questions_from_units(units)
        st.session_state["active_doc_key"] = doc_key
        st.session_state["doc_questions"] = detected
        _init_doc_practice_session(detected, str(st.session_state.get("doc_persona", "Average Learner")))

    questions: list[dict[str, object]] = st.session_state.get("doc_questions", [])
    with st.expander("1. Review, Edit, Add, or Remove Detected Questions", expanded=(len(questions) == 0)):
        st.caption(
            "Edit topics, estimated difficulties (logit scale -2.0 to +2.0), choices (separated by `|`), "
            "or answer keys below. Leave `answer_key` blank for open-ended or unkeyed items to use self-marking."
        )
        bank_columns = [
            "question_id",
            "source_ref",
            "topic",
            "question_type",
            "estimated_difficulty",
            "tag_confidence",
            "prompt",
            "choices",
            "answer_key",
        ]
        bank_df = (
            pd.DataFrame(questions)[bank_columns]
            if questions
            else pd.DataFrame(columns=bank_columns)
        )
        edited_df = st.data_editor(
            bank_df,
            num_rows="dynamic",
            width="stretch",
            hide_index=True,
            key=f"doc_bank_editor_{doc_key}",
            column_config={
                "question_type": st.column_config.SelectboxColumn(
                    "question_type",
                    options=["multiple_choice", "true_false", "open_ended"],
                    required=True,
                ),
                "estimated_difficulty": st.column_config.NumberColumn(
                    "estimated_difficulty",
                    min_value=-4.0,
                    max_value=4.0,
                    step=0.1,
                ),
            },
        )
        if st.button("Apply Question Bank Changes & Restart Practice", key="doc_apply_bank", type="primary"):
            updated_questions = _normalize_edited_questions(edited_df)
            st.session_state["doc_questions"] = updated_questions
            _init_doc_practice_session(updated_questions, str(st.session_state.get("doc_persona", "Average Learner")))
            st.rerun()

    questions = st.session_state.get("doc_questions", [])
    if not questions:
        st.warning(
            "No questions were automatically detected in this document. "
            "Expand section 1 above to add questions manually, or upload a document with numbered/question-mark prompts."
        )
        return

    if "doc_sim_model" not in st.session_state:
        _init_doc_practice_session(questions, str(st.session_state.get("doc_persona", "Average Learner")))

    doc_model: MultiSkillElo = st.session_state["doc_sim_model"]
    doc_user_id = str(st.session_state["doc_sim_user_id"])
    doc_topics = sorted(doc_model.topic_items.keys())
    if not doc_topics:
        st.warning("Add at least one valid question with a topic to start adaptive practice.")
        return

    st.subheader("2. Adaptive Practice")
    p1, p2, p3, p4, p5 = st.columns([1, 1, 1, 1, 2])
    if p1.button("Fast Learner", key="doc_btn_fast", width="stretch"):
        _init_doc_practice_session(questions, "Fast Learner")
        st.rerun()
    if p2.button("Average Learner", key="doc_btn_avg", width="stretch"):
        _init_doc_practice_session(questions, "Average Learner")
        st.rerun()
    if p3.button("Struggling Learner", key="doc_btn_struggling", width="stretch"):
        _init_doc_practice_session(questions, "Struggling Learner")
        st.rerun()
    if p4.button("Reset Practice", key="doc_btn_reset", width="stretch"):
        _init_doc_practice_session(questions, str(st.session_state.get("doc_persona", "Average Learner")))
        st.rerun()
    p5.info(
        f"Persona: **{st.session_state['doc_persona']}** | Completed: **{len(st.session_state['doc_history'])}**"
    )

    if st.session_state.get("doc_last_feedback"):
        fb_ok, fb_text = st.session_state["doc_last_feedback"]
        if fb_ok:
            st.success(fb_text)
        else:
            st.warning(fb_text)

    doc_topic = st.selectbox("Practice Topic", doc_topics, key="doc_topic_select")
    candidate_items = doc_model.topic_items.get(doc_topic, [])
    rec = recommend_next_question(
        model=doc_model,
        user_id=doc_user_id,
        skill_id=doc_topic,
        candidate_items=candidate_items,
        attempted_ids=st.session_state["doc_attempted_ids"],
        target_prob=0.72,
    )

    rec_qid = str(rec.get("problem_id", "N/A"))
    q_lookup = {str(q["question_id"]): q for q in questions}
    current_q = q_lookup.get(rec_qid)

    if current_q is None:
        st.warning("No matching question found for this topic.")
        return

    est_mastery = float(rec.get("mastery_pct", doc_model.get_mastery_pct(doc_user_id, doc_topic)))
    pred_success = float(rec.get("predicted_success", 0.5)) * 100.0
    diff_tier = str(rec.get("difficulty_tier", "medium")).title()

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Question", f"{rec_qid} ({current_q.get('source_ref', '')})")
    m2.metric("Predicted Success %", f"{pred_success:.1f}%")
    m3.metric("Estimated Topic Mastery %", f"{est_mastery:.1f}%")
    m4.metric("Est. Difficulty", diff_tier)

    st.info(
        f"**Why this question was selected:** For **{doc_topic}**, your current learner estimate is "
        f"**{est_mastery:.1f}%**. Question **{rec_qid}** (from **{current_q.get('source_ref', '')}**) has an "
        f"**estimated** difficulty of **{diff_tier}**, giving a **{pred_success:.1f}%** "
        f"predicted success probability—the closest match to the **72%** optimal challenge zone."
    )

    st.markdown(f"### {current_q.get('prompt', '')}")

    if has_checkable_answer_key(current_q):
        q_type = str(current_q.get("question_type", "multiple_choice"))
        choices = parse_choices(str(current_q.get("choices", "")), q_type)
        selected = st.radio("Select your answer:", choices, key=f"doc_radio_{rec_qid}_{len(st.session_state['doc_history'])}")
        if st.button("Check Answer & Continue", type="primary", key="doc_check_btn"):
            correct_val, feedback_msg = check_objective_answer(current_q, str(selected))
            st.session_state["doc_last_feedback"] = (correct_val == 1, f"{rec_qid}: {feedback_msg}")
            _record_doc_attempt(doc_model, doc_user_id, doc_topic, current_q, rec, correct_val, "Answer key")
            st.rerun()
    else:
        q_type = str(current_q.get("question_type", "open_ended"))
        choices = parse_choices(str(current_q.get("choices", "")), q_type)
        if choices:
            st.markdown("\n".join(f"- {ch}" for ch in choices))
        st.caption(
            "No usable answer key was provided for this item (or it is open-ended, which this app does not auto-grade). "
            "Use the optional scratchpad below and self-mark your result to update your topic estimate."
        )
        st.text_area(
            "Optional response notes (not auto-graded)",
            key=f"doc_notes_{rec_qid}_{len(st.session_state['doc_history'])}",
            height=90,
        )
        b1, b2, _ = st.columns([1, 1, 2])
        if b1.button("Self-mark: Correct", type="primary", key="doc_self_correct", width="stretch"):
            st.session_state["doc_last_feedback"] = (True, f"{rec_qid}: Marked as Correct (self-marked).")
            _record_doc_attempt(doc_model, doc_user_id, doc_topic, current_q, rec, 1, "Self-marked")
            st.rerun()
        if b2.button("Self-mark: Incorrect", key="doc_self_wrong", width="stretch"):
            st.session_state["doc_last_feedback"] = (False, f"{rec_qid}: Marked as Incorrect (self-marked).")
            _record_doc_attempt(doc_model, doc_user_id, doc_topic, current_q, rec, 0, "Self-marked")
            st.rerun()

    left_c, right_c = st.columns([1, 1])
    with left_c:
        st.plotly_chart(_render_mastery_chart(doc_model, doc_user_id, doc_topics), width="stretch")
    with right_c:
        st.markdown("**Document Practice History**")
        if st.session_state["doc_history"]:
            st.dataframe(pd.DataFrame(st.session_state["doc_history"]).iloc[::-1], width="stretch", hide_index=True)
        else:
            st.caption("No practice questions answered yet.")


def main() -> None:
    st.set_page_config(page_title="ApexEye", layout="wide")
    _inject_custom_styles()
    st.title("ApexEye — Adaptive Mastery & Next-Question Recommender")
    st.caption("Topic-level Elo knowledge tracing · 70–75% optimal challenge zone selection")

    with st.sidebar:
        st.header("Data Source")
        data_source = st.radio(
            "Choose dataset",
            ["Built-in dataset", "My own dataset"],
            key="data_source_choice",
        )
        interaction_bytes: bytes | None = None
        raw_doc_bytes: bytes | None = None
        doc_preview: dict[str, object] | None = None

        if data_source == "My own dataset":
            uploaded_file = st.file_uploader(
                "Upload CSV, PDF, Word, or PowerPoint",
                type=["csv", "pdf", "pptx", "docx", "ppt", "doc"],
                key="custom_file_uploader",
                help=(
                    "Interaction CSVs (user_id/student_id, problem_id/question_id, skill_id/topic, correct) train the model. "
                    "PDF, Word (.docx), and PowerPoint (.pptx) files open as an editable Document Practice bank while keeping the built-in dataset active."
                ),
            )
            if uploaded_file is not None:
                raw_bytes = uploaded_file.getvalue()
                if Path(uploaded_file.name).suffix.lower() == ".csv":
                    interaction_bytes = raw_bytes
                else:
                    raw_doc_bytes = raw_bytes
                    doc_preview = parse_uploaded_file(uploaded_file.name, raw_bytes)
            else:
                st.caption("No file uploaded yet — using the built-in dataset until you upload one.")

        dataset_key = (
            f"custom:{hashlib.sha256(interaction_bytes).hexdigest()}"
            if interaction_bytes is not None
            else "builtin"
        )
        if st.button("Reload model", width="stretch"):
            load_and_train.clear()
            st.session_state.pop("active_dataset_key", None)
            st.rerun()

    topic_mapping: dict[str, str] = st.session_state.setdefault("qb_topic_mapping", {})
    mapping_items = tuple(sorted(topic_mapping.items()))
    dataset_key = f"{dataset_key}:map={hashlib.sha256(str(mapping_items).encode('utf-8')).hexdigest()[:12]}"

    try:
        model, eval_results, topics, row_count, has_question_text, quality_report, alignment_report = load_and_train(
            interaction_bytes, mapping_items
        )
    except ValueError as exc:
        st.error(f"Uploaded CSV validation failed: {exc}")
        st.info("Fix the CSV columns, upload a different CSV, or switch to **Built-in dataset** in the sidebar.")
        return
    except (pd.errors.EmptyDataError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        st.error(f"Could not parse the uploaded CSV file: {exc}")
        st.info("Ensure the file is a valid UTF-8 CSV or switch to **Built-in dataset** in the sidebar.")
        return

    builtin_path = get_builtin_dataset_path()
    if interaction_bytes is not None:
        st.info(f"Using your uploaded CSV · {row_count:,} valid rows · 80/20 student-level split")
    elif builtin_path is not None:
        st.info(f"Using built-in dataset (`{builtin_path.name}`) · {row_count:,} valid rows · 80/20 student-level split")
    else:
        st.info(f"Using generated demo data · {row_count:,} interactions. This is not real learner evidence.")

    unmatched_qids = alignment_report.get("unmatched_question_ids", [])
    unmatched_topics = alignment_report.get("unmatched_raw_topics", [])
    excluded_rows = int(alignment_report.get("excluded_rows", 0) or 0)  # type: ignore[arg-type]
    if isinstance(unmatched_qids, list) and unmatched_qids:
        sample_qids = ", ".join(str(q) for q in unmatched_qids[:5])
        suffix = ", ..." if len(unmatched_qids) > 5 else ""
        st.warning(
            f"{len(unmatched_qids)} interaction question(s) did not match `questions_bank.csv` "
            f"(e.g., {sample_qids}{suffix}). {excluded_rows:,} unmatched row(s) are currently excluded."
        )
        if isinstance(unmatched_topics, list) and unmatched_topics:
            with st.expander("Map unmatched interaction topics to canonical question bank topics", expanded=True):
                st.caption(
                    "Unmatched questions are excluded by default rather than guessing. "
                    "Map any unmatched topic below to a canonical topic from `questions_bank.csv`, or keep it excluded."
                )
                options = ["Exclude (do not use)", *topics]
                updated_mapping = dict(topic_mapping)
                changed = False
                for raw_t in unmatched_topics:
                    raw_t_str = str(raw_t)
                    cur_val = updated_mapping.get(raw_t_str, "__EXCLUDE__")
                    default_opt = cur_val if cur_val in topics else "Exclude (do not use)"
                    chosen = st.selectbox(
                        f"Unmatched topic `{raw_t_str}`",
                        options,
                        index=options.index(default_opt),
                        key=f"qb_map_{raw_t_str}",
                    )
                    new_val = chosen if chosen in topics else "__EXCLUDE__"
                    if updated_mapping.get(raw_t_str) != new_val:
                        updated_mapping[raw_t_str] = new_val
                        changed = True
                if changed:
                    st.session_state["qb_topic_mapping"] = updated_mapping
                    st.rerun()

    if doc_preview is not None:
        _render_document_preview(doc_preview)

    quality_warnings = quality_report.get("warnings")
    if isinstance(quality_warnings, list):
        for warning_msg in quality_warnings:
            st.warning(str(warning_msg))

    if "sim_user_id" not in st.session_state or st.session_state.get("active_dataset_key") != dataset_key:
        current_persona = str(st.session_state.get("persona", "Average Learner"))
        _init_session(model, current_persona)
        st.session_state["active_dataset_key"] = dataset_key
    base_model = model
    model = st.session_state["sim_model"]

    has_document_upload = (
        doc_preview is not None
        and not bool(doc_preview.get("is_interaction_csv"))
        and str(doc_preview.get("file_type", "")) in {"PDF", "DOCX", "PPTX", "DOC", "PPT"}
    )

    if has_document_upload and doc_preview is not None:
        tab_doc, tab1, tab2 = st.tabs(
            ["Document Practice", "Live Learner Simulator", "Validation & Calibration"]
        )
        with tab_doc:
            _render_document_practice_tab(doc_preview, raw_doc_bytes)
    else:
        tab1, tab2 = st.tabs(["Live Learner Simulator", "Validation & Calibration"])

    with tab1:
        st.subheader("Learner Persona Presets")
        p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([1, 1, 1, 1, 2])
        if p_col1.button("Fast Learner", width="stretch"):
            _init_session(base_model, "Fast Learner")
            st.rerun()
        if p_col2.button("Average Learner", width="stretch"):
            _init_session(base_model, "Average Learner")
            st.rerun()
        if p_col3.button("Struggling Learner", width="stretch"):
            _init_session(base_model, "Struggling Learner")
            st.rerun()
        if p_col4.button("Reset Session", width="stretch"):
            _init_session(base_model, str(st.session_state.get("persona", "Average Learner")))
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

        with st.container(border=True):
            st.subheader("Recommended Next Question")
            problem_id_str = str(rec.get("problem_id", "N/A"))
            can_answer = bool(problem_id_str) and problem_id_str != "N/A"
            if not can_answer:
                st.warning(
                    f"No usable questions are available for canonical topic '{selected_topic}' in the active dataset. "
                    "Recommendations are strictly restricted to the selected canonical topic."
                )
            pred_success_pct = f"{float(rec.get('predicted_success', 0.0)) * 100:.1f}%" if can_answer else "N/A"
            mastery_pct_val = f"{float(rec.get('mastery_pct', model.get_mastery_pct(user_id, selected_topic))):.1f}%"
            diff_tier = str(rec.get("difficulty_tier", "N/A")).title()

            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Question ID", problem_id_str)
            c2.metric("Predicted Success %", pred_success_pct)
            c3.metric("Estimated Topic Mastery %", mastery_pct_val)
            c4.metric("Difficulty Tier", diff_tier)

            st.success(str(rec.get("explanation", "")))

            if has_question_text and interaction_bytes:
                uploaded_df = load_interactions(BytesIO(interaction_bytes))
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
                st.caption("This dataset contains item IDs, not question text. Upload a question_text column to preview prompts (not graded).")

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
            with st.container(border=True):
                st.plotly_chart(_render_mastery_chart(model, user_id, topics), width="stretch")
        with right_col:
            with st.container(border=True):
                st.markdown("**Session Interaction History**")
                if st.session_state["history"]:
                    history_df = pd.DataFrame(st.session_state["history"]).iloc[::-1]
                    st.dataframe(history_df, width="stretch", hide_index=True)
                else:
                    st.caption("No interactions simulated yet. Click one of the simulation buttons above.")

        with st.container(border=True):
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
            elo_row = metrics_df.loc[metrics_df["Model"] == "Multi-Skill Elo KT"]
            base_row = metrics_df.loc[metrics_df["Model"] == "Adaptive Topic Baseline"]
            if not elo_row.empty and not base_row.empty:
                k1, k2, k3 = st.columns(3)
                elo_auc = float(elo_row["ROC-AUC"].iloc[0])
                base_auc = float(base_row["ROC-AUC"].iloc[0])
                elo_acc = float(elo_row["Accuracy"].iloc[0])
                base_acc = float(base_row["Accuracy"].iloc[0])
                elo_brier = float(elo_row["Brier Score"].iloc[0])
                base_brier = float(base_row["Brier Score"].iloc[0])
                k1.metric("Multi-Skill Elo ROC-AUC", f"{elo_auc:.4f}", f"{elo_auc - base_auc:+.4f} vs baseline")
                k2.metric("Multi-Skill Elo Accuracy", f"{elo_acc:.1%}", f"{(elo_acc - base_acc) * 100:+.1f} pp vs baseline")
                k3.metric("Multi-Skill Elo Brier Score", f"{elo_brier:.4f}", f"{elo_brier - base_brier:+.4f} vs baseline", delta_color="inverse")

            with st.container(border=True):
                st.markdown("**Overall Held-Out Performance**")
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
                st.plotly_chart(_render_calibration_chart(eval_results), width="stretch")
        else:
            eval_msg = str(
                eval_results.get("eval_status")
                or "Not enough held-out test interactions to compute validation metrics."
            )
            st.warning(eval_msg)


if __name__ == "__main__":
    main()
