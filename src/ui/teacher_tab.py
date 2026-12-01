"""Teacher Backend Dashboard: Class Mastery Heatmap, Subjective Grading Queue, and Item Calibration."""

from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.model import MultiSkillElo
from src.store import (
    add_subjective_question,
    grade_subjective_submission,
    list_practice_events,
    list_subjective_questions,
    list_subjective_submissions,
    record_practice_event,
    reset_demo_activity,
)


def render_teacher_tab(
    model: MultiSkillElo,
    topics: list[str],
    teacher_username: str,
    caller_role: str,
) -> None:
    st.subheader("Teacher Dashboard & Subjective Grading Backend")
    st.caption(
        "Monitor class-wide topic mastery estimates, grade subjective responses with partial credit (0.0–1.0), "
        "and inspect item difficulty calibration."
    )

    pending = list_subjective_submissions(status="pending")
    all_subs = list_subjective_submissions()
    events = list_practice_events()

    m1, m2, m3, m4, m5 = st.columns([1, 1, 1, 1, 1])
    m1.metric("Pending Subjective Reviews", len(pending))
    m2.metric("Total Subjective Submissions", len(all_subs))
    m3.metric("Logged Practice Events", len(events))
    m4.metric("Active Canonical Topics", len(topics))
    if m5.button("Reset Demo Activity", key="teacher_reset_demo_btn", width="stretch"):
        reset_demo_activity()
        st.success("Cleared demo submissions and practice events.")
        st.rerun()

    with st.container(border=True):
        st.markdown("**1. Subjective Grading Queue**")
        if not pending:
            st.info("No pending subjective submissions right now. Students can submit written answers in the Simulator tab.")
        else:
            for sub in pending:
                sub_id = int(sub["id"])  # type: ignore[arg-type]
                with st.expander(
                    f"#{sub_id} · Student `{sub['student_id']}` · {sub['topic']} · `{sub['question_id']}` ({sub['submitted_at']})",
                    expanded=True,
                ):
                    st.markdown(f"**Prompt:** {sub['prompt']}")
                    st.caption(f"**Rubric:** {sub['rubric']}")
                    st.markdown("**Student Answer:**")
                    st.write(str(sub["answer_text"]))

                    c_score, c_fb = st.columns([1, 2])
                    score_choice = c_score.radio(
                        "Score (partial credit supported)",
                        [1.0, 0.5, 0.0],
                        format_func=lambda v: "1.0 (Correct)" if v == 1.0 else ("0.5 (Partial)" if v == 0.5 else "0.0 (Incorrect)"),
                        key=f"grade_score_{sub_id}",
                    )
                    feedback = c_fb.text_input(
                        "Teacher feedback (optional)",
                        key=f"grade_fb_{sub_id}",
                        placeholder="Brief explanation for the learner...",
                    )
                    if st.button("Submit Grade & Update Mastery", key=f"grade_btn_{sub_id}", type="primary"):
                        graded = grade_subjective_submission(
                            submission_id=sub_id,
                            score=float(score_choice),
                            teacher_feedback=feedback,
                            graded_by=teacher_username,
                            caller_role=caller_role,
                        )
                        if graded is not None:
                            stu_id = str(graded["student_id"])
                            q_id = str(graded["question_id"])
                            q_topic = str(graded["topic"])
                            pred_p = model.predict_proba(stu_id, q_id, q_topic)
                            sim_model: MultiSkillElo | None = st.session_state.get("sim_model")
                            if sim_model is not None and str(st.session_state.get("sim_user_id", "")) == stu_id:
                                sim_model.update(stu_id, q_id, q_topic, float(score_choice))
                                mastery_after = sim_model.get_mastery_pct(stu_id, q_topic)
                            else:
                                mastery_after = model.get_mastery_pct(stu_id, q_topic)
                            record_practice_event(
                                student_id=stu_id,
                                question_id=q_id,
                                topic=q_topic,
                                question_type="subjective",
                                score=float(score_choice),
                                predicted_success=pred_p,
                                mastery_after=mastery_after,
                            )
                        st.success(f"Submission #{sub_id} graded ({score_choice:.1f}).")
                        st.rerun()

    with st.container(border=True):
        st.markdown("**2. Class Mastery Heatmap (Sampled Learners + Live Session)**")
        sample_students = sorted(model.student_ratings.keys())[:15]
        if sample_students and topics:
            z_rows = [[round(model.get_mastery_pct(stu, t), 1) for t in topics] for stu in sample_students]
            fig = go.Figure(
                go.Heatmap(
                    z=z_rows,
                    x=topics,
                    y=sample_students,
                    colorscale="Blues",
                    zmin=0,
                    zmax=100,
                    colorbar=dict(title="Est. Mastery %"),
                )
            )
            fig.update_layout(
                height=360,
                margin=dict(l=20, r=20, t=30, b=30),
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("No learner profiles available yet.")

    with st.container(border=True):
        st.markdown("**3. Recent Student Practice & Graded Activity**")
        if events:
            ev_df = pd.DataFrame(events).head(25)[
                ["created_at", "student_id", "topic", "question_id", "question_type", "score", "mastery_after"]
            ]
            st.dataframe(ev_df, width="stretch", hide_index=True)
        else:
            st.caption("No live practice events recorded yet.")

    with st.container(border=True):
        st.markdown("**4. Add Subjective Question to Bank**")
        with st.form("add_subj_form", clear_on_submit=True):
            f1, f2, f3 = st.columns([1, 1, 1])
            new_qid = f1.text_input("Question ID", placeholder="SUBJ_ALG_02")
            new_topic = f2.selectbox("Canonical Topic", topics if topics else ["General"])
            new_diff = f3.slider("Estimated Difficulty (logit)", -2.0, 2.0, 0.0, 0.1)
            new_prompt = st.text_area("Subjective Prompt", height=80)
            new_rubric = st.text_input("Grading Rubric")
            submitted = st.form_submit_button("Add Subjective Question", type="primary")
            if submitted:
                if not new_qid.strip() or not new_prompt.strip():
                    st.error("Question ID and Prompt are required.")
                else:
                    add_subjective_question(new_qid, new_topic, new_prompt, new_rubric or "Teacher rubric", new_diff)
                    st.success(f"Added subjective question `{new_qid.strip()}` under `{new_topic}`.")
                    st.rerun()

        existing_subj = list_subjective_questions()
        if existing_subj:
            st.caption(f"Currently {len(existing_subj)} subjective question(s) in the SQLite bank.")
            st.dataframe(pd.DataFrame(existing_subj), width="stretch", hide_index=True)
