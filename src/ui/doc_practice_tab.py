"""Document Preview and Document-to-Practice tab renderers."""

from __future__ import annotations

import hashlib

import pandas as pd
import streamlit as st

from src.doc_practice import (
    build_practice_model,
    check_objective_answer,
    detect_questions_from_units,
    has_checkable_answer_key,
    parse_choices,
)
from src.model import MultiSkillElo
from src.recommender import recommend_next_question, recommend_next_topic_and_question
from src.ui.charts import render_mastery_chart


_MAX_INITIAL_SECTIONS = 3
_MAX_CHARS_PER_SECTION = 400


def render_document_preview(doc_preview: dict[str, object]) -> None:
    filename = str(doc_preview.get("filename", "uploaded_file"))
    file_type = str(doc_preview.get("file_type", "FILE"))
    status = str(doc_preview.get("status", "ok"))
    message = str(doc_preview.get("message", ""))
    interaction_note = str(doc_preview.get("interaction_note", ""))
    sections = doc_preview.get("sections", [])
    preview_df = doc_preview.get("preview_df")

    is_long_doc = isinstance(sections, list) and (
        len(sections) > _MAX_INITIAL_SECTIONS
        or any(len(str(content)) > _MAX_CHARS_PER_SECTION for _, content in sections)
    )

    with st.expander(f"Document preview — {filename} ({file_type})", expanded=not is_long_doc):
        st.caption(
            "Read-only document preview. The recommender has not generated or graded questions "
            "from this file; the active interaction model remains below."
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
            toggle_key = f"doc_preview_show_all_{filename}"
            show_all = bool(st.session_state.get(toggle_key, False))
            displayed_sections = sections if (show_all or not is_long_doc) else sections[:_MAX_INITIAL_SECTIONS]

            for label, content in displayed_sections:
                content_str = str(content)
                if not show_all and is_long_doc and len(content_str) > _MAX_CHARS_PER_SECTION:
                    content_str = content_str[:_MAX_CHARS_PER_SECTION].rstrip() + "…"
                st.markdown(f"**{label}**")
                st.text(content_str)

            if is_long_doc:
                if not show_all:
                    st.caption(f"Showing initial preview ({len(displayed_sections)} of {len(sections)} section(s)).")
                    if st.button("Show more", key=f"doc_preview_more_{filename}"):
                        st.session_state[toggle_key] = True
                        st.rerun()
                else:
                    if st.button("Show less", key=f"doc_preview_less_{filename}"):
                        st.session_state[toggle_key] = False
                        st.rerun()


def _init_doc_practice_session(
    questions: list[dict[str, object]],
    persona_ratings: dict[str, float],
    persona_name: str = "Average Learner",
) -> None:
    if persona_name not in persona_ratings:
        persona_name = "Average Learner"
    doc_user_id = "DOC_PRACTICE_USER"
    practice_model = build_practice_model(questions)
    practice_model.initialize_student_profile(doc_user_id, persona_ratings[persona_name])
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


def render_document_practice_tab(
    doc_preview: dict[str, object],
    raw_bytes: bytes | None,
    persona_ratings: dict[str, float],
) -> None:
    filename = str(doc_preview.get("filename", "document"))
    status = str(doc_preview.get("status", "error"))
    message = str(doc_preview.get("message", ""))
    units = doc_preview.get("units", [])

    st.subheader(f"Document-to-Practice (Separate Practice Mode) — {filename}")
    st.caption(
        "Standalone practice mode: uses its own session-local learner estimate isolated from the interaction-trained model "
        "and held-out validation metrics. Difficulty values are heuristic estimates based on content and structure, "
        "not observed student performance, and do not prove learning gains."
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
        _init_doc_practice_session(
            detected,
            persona_ratings,
            str(st.session_state.get("doc_persona", "Average Learner")),
        )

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
            _init_doc_practice_session(
                updated_questions,
                persona_ratings,
                str(st.session_state.get("doc_persona", "Average Learner")),
            )
            st.rerun()

    questions = st.session_state.get("doc_questions", [])
    if not questions:
        st.warning(
            "No questions were automatically detected in this document. "
            "Expand section 1 above to add questions manually, or upload a document with numbered/question-mark prompts."
        )
        return

    if "doc_sim_model" not in st.session_state:
        _init_doc_practice_session(
            questions,
            persona_ratings,
            str(st.session_state.get("doc_persona", "Average Learner")),
        )

    doc_model: MultiSkillElo = st.session_state["doc_sim_model"]
    doc_user_id = str(st.session_state["doc_sim_user_id"])
    doc_topics = sorted(doc_model.topic_items.keys())
    if not doc_topics:
        st.warning("Add at least one valid question with a topic to start adaptive practice.")
        return

    st.subheader("2. Adaptive Practice")
    p1, p2, p3, p4, p5 = st.columns([1, 1, 1, 1, 2])
    if p1.button("Fast Learner", key="doc_btn_fast", width="stretch"):
        _init_doc_practice_session(questions, persona_ratings, "Fast Learner")
        st.rerun()
    if p2.button("Average Learner", key="doc_btn_avg", width="stretch"):
        _init_doc_practice_session(questions, persona_ratings, "Average Learner")
        st.rerun()
    if p3.button("Struggling Learner", key="doc_btn_struggling", width="stretch"):
        _init_doc_practice_session(questions, persona_ratings, "Struggling Learner")
        st.rerun()
    if p4.button("Reset Practice", key="doc_btn_reset", width="stretch"):
        _init_doc_practice_session(
            questions,
            persona_ratings,
            str(st.session_state.get("doc_persona", "Average Learner")),
        )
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

    whole_doc_label = "All topics (whole document)"
    doc_pool_choice = st.selectbox("Practice Topic", [whole_doc_label, *doc_topics], key="doc_topic_select")
    attempted_set = set(st.session_state["doc_attempted_ids"])
    if doc_pool_choice == whole_doc_label:
        all_pool = [qid for t in doc_topics for qid in doc_model.topic_items.get(t, [])]
        remaining_all = [qid for qid in all_pool if qid not in attempted_set]
        if not remaining_all:
            st.success("Question bank complete! You have answered all questions in this document. Click **Reset Practice** above to start a new round.")
            left_c, right_c = st.columns([1, 1])
            with left_c:
                st.plotly_chart(render_mastery_chart(doc_model, doc_user_id, doc_topics), width="stretch")
            with right_c:
                st.markdown("**Document Practice History**")
                if st.session_state["doc_history"]:
                    st.dataframe(pd.DataFrame(st.session_state["doc_history"]).iloc[::-1], width="stretch", hide_index=True)
            return
        rec = recommend_next_topic_and_question(
            model=doc_model,
            user_id=doc_user_id,
            topics=doc_topics,
            attempted_ids=attempted_set,
            target_prob=0.72,
        )
        doc_topic = str(rec.get("skill_id", doc_topics[0]))
    else:
        doc_topic = doc_pool_choice
        candidate_items = doc_model.topic_items.get(doc_topic, [])
        if not [qid for qid in candidate_items if qid not in attempted_set]:
            st.success(f"All questions in **{doc_topic}** are complete! Switch to **All topics (whole document)** or click **Reset Practice**.")
            return
        rec = recommend_next_question(
            model=doc_model,
            user_id=doc_user_id,
            skill_id=doc_topic,
            candidate_items=candidate_items,
            attempted_ids=attempted_set,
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
        selected = st.radio(
            "Select your answer:",
            choices,
            index=None,
            key=f"doc_radio_{rec_qid}_{len(st.session_state['doc_history'])}",
        )
        if st.button("Check Answer & Continue", type="primary", key="doc_check_btn", disabled=selected is None):
            correct_val, feedback_msg = check_objective_answer(current_q, str(selected))
            st.session_state["doc_last_feedback"] = (correct_val == 1, f"{rec_qid}: {feedback_msg}")
            _record_doc_attempt(doc_model, doc_user_id, doc_topic, current_q, correct_val, "Answer key")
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
            _record_doc_attempt(doc_model, doc_user_id, doc_topic, current_q, 1, "Self-marked")
            st.rerun()
        if b2.button("Self-mark: Incorrect", key="doc_self_wrong", width="stretch"):
            st.session_state["doc_last_feedback"] = (False, f"{rec_qid}: Marked as Incorrect (self-marked).")
            _record_doc_attempt(doc_model, doc_user_id, doc_topic, current_q, 0, "Self-marked")
            st.rerun()

    left_c, right_c = st.columns([1, 1])
    with left_c:
        st.plotly_chart(render_mastery_chart(doc_model, doc_user_id, doc_topics), width="stretch")
    with right_c:
        st.markdown("**Document Practice History**")
        if st.session_state["doc_history"]:
            st.dataframe(pd.DataFrame(st.session_state["doc_history"]).iloc[::-1], width="stretch", hide_index=True)
        else:
            st.caption("No practice questions answered yet.")
