"""Live Learner Simulator tab renderer (MCQ simulator, Smart Study Mode, and Subjective submissions)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from src.doc_practice import check_objective_answer, has_checkable_answer_key, parse_choices
from src.model import MultiSkillElo
from src.recommender import recommend_next_question, recommend_next_topic_and_question
from src.store import (
    list_subjective_questions,
    list_subjective_submissions,
    record_practice_event,
    submit_subjective_answer,
)
from src.ui.charts import (
    render_learning_curve,
    render_mastery_chart,
    render_prediction_curve,
)


def _record_attempt(
    model: MultiSkillElo,
    user_id: str,
    topic: str,
    rec: dict[str, object],
    correct: float | int,
) -> None:
    problem_id = str(rec.get("problem_id", ""))
    if not problem_id or problem_id == "N/A":
        return
    prior_mastery = float(model.get_mastery_pct(user_id, topic))
    pred = float(rec.get("predicted_success", 0.0))
    model.update(user_id, problem_id, topic, correct)
    new_mastery = float(model.get_mastery_pct(user_id, topic))
    st.session_state["attempted_ids"].add(problem_id)
    st.session_state["history"].append(
        {
            "Step": len(st.session_state["history"]) + 1,
            "Topic": topic,
            "Question ID": problem_id,
            "Difficulty": str(rec.get("difficulty_tier", "medium")).title(),
            "Predicted Success": f"{pred * 100:.1f}%",
            "Outcome": "Simulated: Correct" if float(correct) >= 0.5 else "Simulated: Wrong",
            "Estimated Mastery Change": f"{prior_mastery:.1f}% -> {new_mastery:.1f}%",
            "Mastery Before": prior_mastery,
            "Mastery After": new_mastery,
            "Prediction": pred,
            "Correct": float(correct),
        }
    )
    record_practice_event(
        student_id=user_id,
        question_id=problem_id,
        topic=topic,
        question_type="mcq",
        score=float(correct),
        predicted_success=pred,
        mastery_after=new_mastery,
    )


def render_simulator_tab(
    base_model: MultiSkillElo,
    model: MultiSkillElo,
    topics: list[str],
    question_text_map: dict[str, str],
    question_bank_map: dict[str, dict[str, object]],
    persona_ratings: dict[str, float],
    init_session_fn,
) -> None:
    st.subheader("Learner Persona Presets")
    p_col1, p_col2, p_col3, p_col4, p_col5 = st.columns([1, 1, 1, 1, 2])
    if p_col1.button("Fast Learner", width="stretch"):
        init_session_fn(base_model, "Fast Learner")
        st.rerun()
    if p_col2.button("Average Learner", width="stretch"):
        init_session_fn(base_model, "Average Learner")
        st.rerun()
    if p_col3.button("Struggling Learner", width="stretch"):
        init_session_fn(base_model, "Struggling Learner")
        st.rerun()
    if p_col4.button("Reset Session", width="stretch"):
        init_session_fn(base_model, str(st.session_state.get("persona", "Average Learner")))
        st.rerun()
    p_col5.info(
        f"Active Persona: **{st.session_state['persona']}** | Attempts: **{len(st.session_state['history'])}**"
    )

    if not topics:
        st.warning("No topics available from the trained model.")
        return

    user_id = str(st.session_state["sim_user_id"])
    smart_label = "Auto-select (Smart Study Mode — weakest topic)"
    topic_options = [smart_label, *topics]
    topic_choice = st.selectbox("Select Topic", topic_options)

    if topic_choice == smart_label:
        rec = recommend_next_topic_and_question(
            model=model,
            user_id=user_id,
            topics=topics,
            attempted_ids=st.session_state["attempted_ids"],
            target_prob=0.72,
        )
        selected_topic = str(rec.get("skill_id", topics[0]))
    else:
        selected_topic = topic_choice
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

        if st.session_state.get("sim_last_feedback"):
            fb_ok, fb_text = st.session_state["sim_last_feedback"]
            if fb_ok:
                st.success(fb_text)
            else:
                st.warning(fb_text)

        q_meta = question_bank_map.get(problem_id_str, {})
        source_ref = str(q_meta.get("source_ref", "")).strip()
        if source_ref:
            st.caption(f"Source: **{source_ref}**")
        q_text = str(q_meta.get("question_text") or question_text_map.get(problem_id_str, "")).strip()
        if q_text:
            st.markdown(f"#### {q_text}")
        else:
            st.caption("This dataset contains item IDs, not question text. Upload a `question_text` column to preview prompts.")

        q_type = str(q_meta.get("question_type", "multiple_choice")) if q_meta else ""
        choices = parse_choices(str(q_meta.get("choices", "")), q_type) if q_meta else []
        step_idx = len(st.session_state["history"])

        if q_meta and has_checkable_answer_key(q_meta):
            selected_ans = st.radio(
                "Submit your answer:",
                choices,
                index=None,
                key=f"sim_radio_{problem_id_str}_{step_idx}",
            )
            if st.button(
                "Check Answer & Update Mastery",
                type="primary",
                key="sim_check_btn",
                disabled=(not can_answer) or (selected_ans is None),
            ):
                score_val, fb_msg = check_objective_answer(q_meta, str(selected_ans))
                st.session_state["sim_last_feedback"] = (score_val == 1, f"{problem_id_str}: {fb_msg}")
                _record_attempt(model, user_id, selected_topic, rec, score_val)
                st.rerun()
        elif q_meta and choices:
            selected_ans = st.radio(
                "Select an option (no answer key in document — self-mark below):",
                choices,
                index=None,
                key=f"sim_radio_unkeyed_{problem_id_str}_{step_idx}",
            )
            st.caption(
                "No answer key was found for this question, so correctness cannot be auto-checked. "
                "Select your answer above and self-mark below."
            )
            sm1, sm2, _ = st.columns([1, 1, 2])
            if sm1.button(
                "Self-mark: Correct",
                type="primary",
                key="sim_unkeyed_correct",
                disabled=(not can_answer) or (selected_ans is None),
                width="stretch",
            ):
                st.session_state["sim_last_feedback"] = (
                    True,
                    f"{problem_id_str}: Recorded '{selected_ans}' as Correct (self-marked).",
                )
                _record_attempt(model, user_id, selected_topic, rec, 1)
                st.rerun()
            if sm2.button(
                "Self-mark: Incorrect",
                key="sim_unkeyed_wrong",
                disabled=(not can_answer) or (selected_ans is None),
                width="stretch",
            ):
                st.session_state["sim_last_feedback"] = (
                    False,
                    f"{problem_id_str}: Recorded '{selected_ans}' as Incorrect (self-marked).",
                )
                _record_attempt(model, user_id, selected_topic, rec, 0)
                st.rerun()
        elif q_meta and q_text:
            theory_key = f"sim_theory_saved_{problem_id_str}_{step_idx}"
            theory_resp = st.text_area(
                "Your theory / written answer",
                key=f"sim_theory_input_{problem_id_str}_{step_idx}",
                height=100,
                placeholder="Write your explanation or solution here...",
            )
            if st.button("Save & Submit Answer", key="sim_theory_submit_btn", disabled=not can_answer):
                if not theory_resp.strip():
                    st.error("Please enter a written answer before submitting.")
                else:
                    st.session_state[theory_key] = theory_resp.strip()
            if st.session_state.get(theory_key):
                st.info(f"**Submitted answer:** {st.session_state[theory_key]}")
            st.caption(
                "Open-ended theory answers are not auto-graded. Submit your response above, then self-mark below."
            )
            tm1, tm2, _ = st.columns([1, 1, 2])
            if tm1.button("Self-mark: Correct", type="primary", key="sim_theory_correct", disabled=not can_answer, width="stretch"):
                st.session_state["sim_last_feedback"] = (True, f"{problem_id_str}: Theory response marked Correct (self-marked).")
                _record_attempt(model, user_id, selected_topic, rec, 1)
                st.rerun()
            if tm2.button("Self-mark: Incorrect", key="sim_theory_wrong", disabled=not can_answer, width="stretch"):
                st.session_state["sim_last_feedback"] = (False, f"{problem_id_str}: Theory response marked Incorrect (self-marked).")
                _record_attempt(model, user_id, selected_topic, rec, 0)
                st.rerun()

        st.caption("**Demo simulation controls** (step the Elo model directly without answering):")
        act1, act2, _ = st.columns([1, 1, 2])
        if act1.button(
            "Simulate: Answered Correct",
            type="secondary" if q_meta else "primary",
            disabled=not can_answer,
            width="stretch",
        ):
            st.session_state["sim_last_feedback"] = None
            _record_attempt(model, user_id, selected_topic, rec, 1)
            st.rerun()

        if act2.button(
            "Simulate: Answered Wrong",
            disabled=not can_answer,
            width="stretch",
        ):
            st.session_state["sim_last_feedback"] = None
            _record_attempt(model, user_id, selected_topic, rec, 0)
            st.rerun()

    if st.session_state.get("doc_sim_questions") is not None and source_ref:
        from src.ui.doc_practice_tab import _normalize_edited_questions
        with st.expander("Review / Edit Extracted Document Questions", expanded=False):
            st.caption("Fix any missing choices, topics, or answer keys below and click Apply.")
            doc_qs = st.session_state["doc_sim_questions"]
            cols = ["question_id", "source_ref", "topic", "question_type", "estimated_difficulty", "prompt", "choices", "answer_key"]
            edited_df = st.data_editor(
                pd.DataFrame(doc_qs)[cols] if doc_qs else pd.DataFrame(columns=cols),
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                key="sim_doc_bank_editor",
            )
            if st.button("Apply Question Bank Edits", key="sim_doc_apply_btn", type="primary"):
                st.session_state["doc_sim_questions"] = _normalize_edited_questions(edited_df)
                st.session_state.pop("active_dataset_key", None)
                st.rerun()

    with st.expander("Subjective Question Practice (Submit to Teacher Grading Queue)", expanded=False):
        subj_questions = list_subjective_questions(topic=selected_topic)
        if not subj_questions:
            st.caption(f"No subjective questions found for `{selected_topic}`. Teachers can add one in the Teacher Dashboard tab.")
        else:
            q_labels = {f"{q['question_id']} — {str(q['prompt'])[:70]}...": q for q in subj_questions}
            chosen_label = st.selectbox("Choose subjective question", list(q_labels.keys()), key="subj_q_select")
            chosen_subj = q_labels[chosen_label]
            st.markdown(f"**Prompt:** {chosen_subj['prompt']}")
            st.caption(f"**Grading Rubric:** {chosen_subj['rubric']}")
            subj_answer = st.text_area("Your written response", key="subj_answer_input", height=100)
            if st.button("Submit Written Answer for Teacher Review", key="subj_submit_btn", type="primary"):
                if not subj_answer.strip():
                    st.error("Please enter a written response before submitting.")
                else:
                    sub_id = submit_subjective_answer(
                        student_id=user_id,
                        question_id=str(chosen_subj["question_id"]),
                        topic=str(chosen_subj["topic"]),
                        prompt=str(chosen_subj["prompt"]),
                        rubric=str(chosen_subj["rubric"]),
                        answer_text=subj_answer,
                    )
                    st.success(f"Submitted response #{sub_id} to the Teacher Grading Queue.")

        my_subs = list_subjective_submissions(student_id=user_id)
        if my_subs:
            st.markdown("**Your Subjective Submissions & Teacher Grades**")
            sub_df = pd.DataFrame(my_subs)[["id", "question_id", "topic", "status", "score", "teacher_feedback", "submitted_at"]]
            st.dataframe(sub_df, width="stretch", hide_index=True)

    left_col, right_col = st.columns([1, 1])
    with left_col:
        with st.container(border=True):
            st.plotly_chart(render_mastery_chart(model, user_id, topics), width="stretch")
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
        curve_left.plotly_chart(render_learning_curve(st.session_state["history"]), width="stretch")
        curve_right.plotly_chart(render_prediction_curve(st.session_state["history"]), width="stretch")
