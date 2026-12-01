"""Interactive Streamlit dashboard for ApexEye."""

from __future__ import annotations

from copy import deepcopy
import hashlib
from io import BytesIO
from pathlib import Path
import sys

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import pandas as pd
import streamlit as st

from src.data_loader import (
    align_interactions_to_question_bank,
    get_builtin_dataset_path,
    inspect_data_quality,
    load_interactions,
    load_question_bank,
    split_by_student,
)
from src.doc_practice import build_practice_model, detect_questions_from_units
from src.doc_preview import extract_document_preview
from src.model import MultiSkillElo
from src.store import (
    authenticate_user,
    init_db,
    list_practice_events,
    register_user,
    verify_teacher_access_code,
)
from src.ui.charts import inject_custom_styles
from src.ui.doc_practice_tab import render_document_preview
from src.ui.simulator_tab import render_simulator_tab
from src.ui.teacher_tab import render_teacher_tab
from src.ui.validation_tab import render_validation_tab

PERSONA_RATINGS = {
    "Fast Learner": 2.30,
    "Average Learner": 1.15,
    "Struggling Learner": -0.15,
}


@st.cache_resource(show_spinner="Preparing learner model…")
def load_and_train(
    data_bytes: bytes | None = None,
    topic_mapping_items: tuple[tuple[str, str], ...] = (),
) -> tuple[
    MultiSkillElo,
    dict[str, object],
    list[str],
    int,
    dict[str, str],
    dict[str, dict[str, object]],
    dict[str, object],
    dict[str, object],
]:
    df = load_interactions(BytesIO(data_bytes)) if data_bytes else load_interactions()
    qb_df = load_question_bank()
    alignment_report: dict[str, object] = {}
    question_bank_map: dict[str, dict[str, object]] = {}
    if qb_df is not None:
        for row in qb_df.to_dict(orient="records"):
            question_bank_map[str(row["question_id"])] = row
        match_rate = float(df["problem_id"].isin(set(qb_df["question_id"])).mean()) if not df.empty else 0.0
        if data_bytes is None or match_rate > 0.5:
            df, alignment_report = align_interactions_to_question_bank(df, qb_df, dict(topic_mapping_items))
            topics = [str(t) for t in alignment_report.get("canonical_topics", [])]  # type: ignore[union-attr]
        else:
            # Uploaded external datasets (e.g., ASSISTments) train directly on their own items and skills.
            topics = []
    else:
        topics = []

    if {"choices", "answer_key"}.issubset(df.columns):
        for row in df.drop_duplicates(subset=["problem_id"]).to_dict(orient="records"):
            pid = str(row["problem_id"])
            if str(row.get("choices", "")).strip() or str(row.get("answer_key", "")).strip():
                question_bank_map[pid] = {
                    "question_id": pid,
                    "topic": str(row.get("skill_id", "")),
                    "question_type": str(row.get("question_type", "") or "multiple_choice"),
                    "question_text": str(row.get("question_text", "")),
                    "choices": str(row.get("choices", "")),
                    "answer_key": str(row.get("answer_key", "")),
                }

    quality_report = inspect_data_quality(df)
    train_df, test_df = split_by_student(df, test_size=0.2, seed=42)
    model = MultiSkillElo(k_student=0.40, k_item=0.15).fit(train_df)
    if not topics:
        topics = sorted(model.topic_items.keys())
    eval_results = model.evaluate(test_df, n_bins=10)

    question_text_map: dict[str, str] = {}
    if "question_text" in df.columns:
        non_empty = df.loc[df["question_text"].astype(str).str.strip().ne(""), ["problem_id", "question_text"]]
        question_text_map = dict(
            zip(non_empty["problem_id"].astype(str), non_empty["question_text"].astype(str))
        )
    return (
        model,
        eval_results,
        topics,
        len(df),
        question_text_map,
        question_bank_map,
        quality_report,
        alignment_report,
    )


@st.cache_data(show_spinner="Extracting document preview…")
def parse_uploaded_file(filename: str, data_bytes: bytes) -> dict[str, object]:
    return extract_document_preview(filename, data_bytes)


def _init_session(model: MultiSkillElo, persona_name: str = "Average Learner") -> None:
    if persona_name not in PERSONA_RATINGS:
        persona_name = "Average Learner"
    auth_user = st.session_state.get("auth_user")
    user_id = str(auth_user["username"]) if isinstance(auth_user, dict) and auth_user.get("role") == "student" else "LIVE_SIM_USER"
    session_model = deepcopy(model)
    st.session_state["sim_user_id"] = user_id
    st.session_state["persona"] = persona_name
    st.session_state["sim_model"] = session_model
    st.session_state["attempted_ids"] = set()
    st.session_state["history"] = []
    session_model.student_ratings.pop(user_id, None)
    session_model.initialize_student_profile(user_id, PERSONA_RATINGS[persona_name])
    if user_id != "LIVE_SIM_USER":
        # Replay persisted teacher-graded subjective scores so mastery persists across sign-ins.
        for ev in reversed(list_practice_events(student_id=user_id)):
            if str(ev.get("question_type")) == "subjective":
                session_model.update(
                    user_id,
                    str(ev["question_id"]),
                    str(ev["topic"]),
                    float(ev["score"]),  # type: ignore[arg-type]
                )


def _get_configured_teacher_code() -> str | None:
    try:
        secret_val = st.secrets.get("TEACHER_ACCESS_CODE")
        if secret_val:
            return str(secret_val)
    except Exception:
        pass
    return None


def _render_sidebar_auth() -> None:
    st.header("Account & Role")
    auth_user = st.session_state.get("auth_user")
    if isinstance(auth_user, dict):
        st.success(f"Signed in as **{auth_user['display_name']}** (`{auth_user['role']}`)")
        if st.button("Sign out", key="auth_logout_btn", width="stretch"):
            st.session_state.pop("auth_user", None)
            st.session_state.pop("sim_user_id", None)
            st.rerun()
        return

    st.caption(
        "Demo-only local SQLite auth (`student_demo` / `student123`). "
        "Do not enter real PII without managed storage and a retention policy."
    )
    if st.button("Demo Student", key="demo_student_btn", width="stretch"):
        st.session_state["auth_user"] = {"username": "student_demo", "role": "student", "display_name": "Demo Student"}
        st.session_state.pop("sim_user_id", None)
        st.rerun()

    with st.expander("Student Sign in / Register", expanded=False):
        mode = st.radio("Mode", ["Sign in", "Register"], horizontal=True, key="auth_mode")
        u_in = st.text_input("Username", key="auth_username")
        p_in = st.text_input("Password", type="password", key="auth_password")
        if mode == "Sign in":
            if st.button("Sign in", key="auth_submit_btn", width="stretch"):
                user = authenticate_user(u_in, p_in)
                if user is None:
                    st.error("Invalid username or password.")
                else:
                    st.session_state["auth_user"] = user
                    st.session_state.pop("sim_user_id", None)
                    st.rerun()
        else:
            name_in = st.text_input("Display name (optional)", key="auth_display_name")
            if st.button("Create student account", key="auth_register_btn", width="stretch"):
                ok, msg = register_user(u_in, p_in, "student", name_in)
                if ok:
                    st.success(msg)
                else:
                    st.error(msg)

    with st.expander("Teacher Access (Restricted)", expanded=False):
        st.caption(
            "Teacher accounts and dashboards require a configured `TEACHER_ACCESS_CODE` "
            "(in `st.secrets` or `APEXEYE_TEACHER_CODE` env var). Public teacher credentials are not shipped."
        )
        t_code = st.text_input("Teacher access code", type="password", key="teacher_access_code_input")
        t_user = st.text_input("Teacher username", value="instructor", key="teacher_username_input")
        if st.button("Unlock Teacher Dashboard", key="teacher_unlock_btn", width="stretch"):
            if verify_teacher_access_code(t_code, _get_configured_teacher_code()):
                clean_t = t_user.strip() or "instructor"
                st.session_state["auth_user"] = {"username": clean_t, "role": "teacher", "display_name": clean_t}
                st.rerun()
            else:
                st.error("Invalid or unconfigured teacher access code.")


def main() -> None:
    st.set_page_config(page_title="ApexEye", layout="wide")
    inject_custom_styles()
    init_db()

    st.title("ApexEye — Adaptive Mastery & Next-Question Recommender")
    st.caption("Topic-level Elo knowledge tracing · 70–75% optimal challenge zone selection")

    with st.sidebar:
        _render_sidebar_auth()
        st.divider()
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
        (
            model,
            eval_results,
            topics,
            row_count,
            question_text_map,
            question_bank_map,
            quality_report,
            alignment_report,
        ) = load_and_train(interaction_bytes, mapping_items)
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
        render_document_preview(doc_preview)
        units = doc_preview.get("units", [])
        if isinstance(units, list) and units and raw_doc_bytes is not None:
            doc_hash = hashlib.sha256(raw_doc_bytes).hexdigest()
            if st.session_state.get("doc_sim_hash") != doc_hash:
                st.session_state["doc_sim_hash"] = doc_hash
                st.session_state["doc_sim_questions"] = detect_questions_from_units(units)
            doc_questions: list[dict[str, object]] = st.session_state.get("doc_sim_questions", [])
            if doc_questions:
                model = build_practice_model(doc_questions)
                topics = sorted(model.topic_items.keys())
                question_bank_map = {
                    str(q["question_id"]): {
                        "question_id": str(q["question_id"]),
                        "topic": str(q.get("topic", "General")),
                        "question_type": str(q.get("question_type", "open_ended")),
                        "question_text": str(q.get("prompt", "")),
                        "choices": str(q.get("choices", "")),
                        "answer_key": str(q.get("answer_key", "")),
                        "source_ref": str(q.get("source_ref", "")),
                    }
                    for q in doc_questions
                }
                question_text_map = {
                    qid: str(meta["question_text"]) for qid, meta in question_bank_map.items()
                }
                dataset_key = f"doc:{doc_hash}"
                st.success(
                    f"Loaded {len(doc_questions)} question(s) from `{doc_preview.get('filename', 'document')}` "
                    "into **Live Learner Simulator** (heuristic difficulty estimates; Validation & Calibration "
                    "still reflects the interaction dataset)."
                )
            else:
                st.warning(
                    f"No questions were automatically detected in `{doc_preview.get('filename', 'document')}`. "
                    "Keeping the active interaction dataset in Live Learner Simulator."
                )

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

    auth_user = st.session_state.get("auth_user")
    is_teacher = isinstance(auth_user, dict) and auth_user.get("role") == "teacher"
    teacher_username = str(auth_user["username"]) if is_teacher and isinstance(auth_user, dict) else "teacher_demo"

    if is_teacher and isinstance(auth_user, dict):
        (tab_teacher,) = st.tabs(["Teacher Dashboard"])
        with tab_teacher:
            render_teacher_tab(
                model=model,
                topics=topics,
                teacher_username=teacher_username,
                caller_role=str(auth_user["role"]),
            )
        return

    tab1, tab2 = st.tabs(["Live Learner Simulator", "Validation & Calibration"])

    with tab1:
        render_simulator_tab(
            base_model=base_model,
            model=model,
            topics=topics,
            question_text_map=question_text_map,
            question_bank_map=question_bank_map,
            persona_ratings=PERSONA_RATINGS,
            init_session_fn=_init_session,
        )

    with tab2:
        render_validation_tab(eval_results)


if __name__ == "__main__":
    main()
