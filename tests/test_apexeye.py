"""Automated pytest suite for ApexEye."""

from __future__ import annotations

from io import BytesIO
from pathlib import Path

from docx import Document
import pandas as pd
from pptx import Presentation
from pypdf import PdfWriter
import pytest
from streamlit.testing.v1 import AppTest

from src.data_loader import (
    align_interactions_to_question_bank,
    convert_elo_difficulty_to_logit,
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
)
from src.doc_preview import extract_document_preview
from src.model import MultiSkillElo, SimpleBKT
from src.recommender import recommend_next_question, recommend_next_topic_and_question
from src.store import (
    add_subjective_question,
    authenticate_user,
    grade_subjective_submission,
    init_db,
    list_practice_events,
    list_subjective_questions,
    list_subjective_submissions,
    record_practice_event,
    register_user,
    submit_subjective_answer,
)


def test_schema_validation_and_elo_conversion() -> None:
    with pytest.raises(ValueError, match="learner ID"):
        load_interactions(BytesIO(b"question_id,tags,correct\nQ1,Algebra,1\n"))

    df = load_interactions(
        BytesIO(
            b"student_id,question_id,topic,question_difficulty,correct,timestamp,question_text,choices,answer_key\n"
            b"S1,Q1,Algebra,1000,1,2026-11-01 09:00:00,Solve x+1=2,A. 1 | B. 2,A\n"
            b"S2,Q2,Probability,1173.7178,0,2026-11-01 09:05:00,Coin flip P(H)?,A. 0.5 | B. 0.25,A\n"
        )
    )
    assert len(df) == 2
    assert df["choices"].iloc[0] == "A. 1 | B. 2"
    assert df["answer_key"].iloc[0] == "A"
    assert df["item_difficulty_prior"].iloc[0] == pytest.approx(0.0, abs=1e-3)
    assert df["item_difficulty_prior"].iloc[1] == pytest.approx(1.0, abs=1e-2)
    assert convert_elo_difficulty_to_logit(pd.Series([1000.0])).iloc[0] == pytest.approx(0.0, abs=1e-4)


def test_question_bank_alignment_and_data_quality() -> None:
    qb = load_question_bank()
    assert qb is not None
    canonical = sorted(qb["topic"].unique().tolist())
    assert canonical == [
        "Algebra",
        "Data Structures",
        "Probability",
        "Ratio & Proportions",
        "Time, Speed & Distance",
    ]

    custom = pd.DataFrame(
        [
            {"user_id": "U1", "problem_id": "ALG_001", "skill_id": "WrongTopic", "correct": 1},
            {"user_id": "U2", "problem_id": "UNKNOWN_X", "skill_id": "Prob", "correct": 0},
        ]
    )
    aligned, rep = align_interactions_to_question_bank(custom, qb)
    assert len(aligned) == 1
    assert aligned.iloc[0]["skill_id"] == "Algebra"
    assert rep["excluded_rows"] == 1

    mapped, rep_m = align_interactions_to_question_bank(custom, qb, {"Prob": "Probability"})
    assert len(mapped) == 2
    assert mapped.iloc[1]["skill_id"] == "Probability"
    assert rep_m["excluded_rows"] == 0

    q_rep = inspect_data_quality(custom.iloc[:1])
    assert any("Insufficient learner count" in w for w in q_rep["warnings"])  # type: ignore[operator]


def test_model_bkt_ece_and_partial_credit() -> None:
    df = load_interactions()
    tr, te = split_by_student(df, test_size=0.2, seed=42)
    m = MultiSkillElo().fit(tr)
    res = m.evaluate(te, n_bins=10)
    metrics_df = res["metrics_table"]
    assert isinstance(metrics_df, pd.DataFrame)
    assert set(metrics_df["Model"]) == {
        "Static Topic Baseline",
        "Adaptive Topic Baseline",
        "Item-Difficulty Baseline",
        "BKT Baseline",
        "Multi-Skill Elo KT",
    }
    assert {"ROC-AUC", "Accuracy", "Brier Score", "ECE", "Log-Loss"}.issubset(metrics_df.columns)
    elo_auc = float(metrics_df.loc[metrics_df["Model"] == "Multi-Skill Elo KT", "ROC-AUC"].iloc[0])
    static_auc = float(metrics_df.loc[metrics_df["Model"] == "Static Topic Baseline", "ROC-AUC"].iloc[0])
    assert elo_auc > static_auc + 0.15
    assert "Item-Difficulty Baseline" in set(res["stage_metrics_table"]["Model"])
    assert "Item-Difficulty Baseline" in set(res["topic_metrics_table"]["Model"])

    bkt = SimpleBKT()
    p0 = bkt.predict_proba(0.5)
    p1 = bkt.update(0.5, 1)
    assert p1 > 0.5 and 0.0 < p0 < 1.0

    # Partial credit update
    before = m.get_student_rating("PARTIAL_U", "Algebra")
    m.update("PARTIAL_U", "ALG_001", "Algebra", 0.5)
    after = m.get_student_rating("PARTIAL_U", "Algebra")
    assert before != after


def test_smart_study_mode_and_empty_topic_guard() -> None:
    df = load_interactions()
    tr, _ = split_by_student(df, test_size=0.2, seed=42)
    m = MultiSkillElo().fit(tr)
    m.set_student_rating("U_SMART", "Algebra", -1.5)
    m.set_student_rating("U_SMART", "Data Structures", 1.5)
    rec = recommend_next_topic_and_question(m, "U_SMART", ["Algebra", "Data Structures"], set())
    assert rec["skill_id"] == "Algebra"

    rec_empty = recommend_next_question(m, "U_SMART", "EmptyTopic", [], set())
    assert rec_empty["problem_id"] == "N/A"


def test_document_preview_and_practice() -> None:
    d = Document()
    d.add_paragraph("1. Solve the linear equation 2x + 4 = 10.")
    d.add_paragraph("A. 2")
    d.add_paragraph("B. 3")
    d.add_paragraph("Answer: B")
    buf = BytesIO()
    d.save(buf)
    prev = extract_document_preview("q.docx", buf.getvalue())
    assert prev["status"] == "ok"
    qs = detect_questions_from_units(prev["units"])  # type: ignore[arg-type]
    assert len(qs) == 1 and has_checkable_answer_key(qs[0])
    score, _ = check_objective_answer(qs[0], "B. 3")
    assert score == 1
    pm = build_practice_model(qs)
    assert "Algebra" in pm.topic_items

    pdf_buf = BytesIO()
    w = PdfWriter()
    w.add_blank_page(width=100, height=100)
    w.write(pdf_buf)
    pdf_prev = extract_document_preview("scan.pdf", pdf_buf.getvalue())
    assert "OCR" in str(pdf_prev["message"])

    ppt = Presentation()
    s = ppt.slides.add_slide(ppt.slide_layouts[1])
    s.shapes.title.text = "Q1. What is a stack?"
    ppt_buf = BytesIO()
    ppt.save(ppt_buf)
    ppt_prev = extract_document_preview("deck.pptx", ppt_buf.getvalue())
    assert ppt_prev["status"] == "ok"


def test_sqlite_store_auth_and_subjective_flow(tmp_path: Path) -> None:
    db = tmp_path / "test.db"
    init_db(db)
    assert authenticate_user("student_demo", "student123", db) is not None
    assert authenticate_user("teacher_demo", "teacher123", db) is None
    assert authenticate_user("student_demo", "wrong", db) is None

    # Teacher self-registration must fail without valid access code; password >= 8 chars
    ok_short, _ = register_user("alice", "short", "student", "Alice", db)
    assert not ok_short
    ok_t_fail, _ = register_user("bad_teacher", "password123", "teacher", "Bad", db)
    assert not ok_t_fail
    ok_t_pass, _ = register_user(
        "real_teacher", "password123", "teacher", "Prof", db,
        teacher_code="SECRET_123", configured_teacher_code="SECRET_123",
    )
    assert ok_t_pass

    ok, _ = register_user("alice", "password123", "student", "Alice", db)
    assert ok
    assert authenticate_user("alice", "password123", db) is not None

    add_subjective_question("SUBJ_T1", "Algebra", "Explain x+1=2", "x=1", 0.0, db)
    assert any(q["question_id"] == "SUBJ_T1" for q in list_subjective_questions("Algebra", db))

    sub_id = submit_subjective_answer("alice", "SUBJ_T1", "Algebra", "Explain x+1=2", "x=1", "Subtract 1", db)
    assert len(list_subjective_submissions("pending", db_path=db)) == 1
    with pytest.raises(PermissionError):
        grade_subjective_submission(sub_id, 1.0, "Nope", "alice", caller_role="student", db_path=db)
    graded = grade_subjective_submission(sub_id, 0.5, "Good start", "real_teacher", caller_role="teacher", db_path=db)
    assert graded is not None and graded["score"] == 0.5
    # Regrading an already-graded submission returns None
    assert grade_subjective_submission(sub_id, 1.0, "Regrade", "real_teacher", caller_role="teacher", db_path=db) is None

    record_practice_event("alice", "ALG_001", "Algebra", "mcq", 1.0, 0.72, 65.0, db)
    assert len(list_practice_events("alice", db)) == 1

    from src.store import reset_demo_activity
    reset_demo_activity(db)
    assert len(list_subjective_submissions(db_path=db)) == 0
    assert len(list_practice_events(db_path=db)) == 0


def test_document_worksheet_edge_cases_and_docx_tables() -> None:
    # [P1] inline choices, [P2] numbered lecture notes ignored, [P3] consecutive '?' split, [P10] DOCX tables
    d = Document()
    d.add_paragraph("Lecture notes:")
    d.add_paragraph("1. Divide the array into halves.")
    d.add_paragraph("2. Merge the sorted subarrays.")
    d.add_paragraph("Review questions:")
    d.add_paragraph("1. Solve 3x = 12. A. 2 B. 4 C. 6 D. 8 Answer: B")
    d.add_paragraph("2. What is 5 + 7? (a) 10 (b) 11 (c) 12 (d) 13 Answer: C")
    d.add_paragraph("What is a derivative?")
    d.add_paragraph("What does the integral of x dx equal?")
    tbl = d.add_table(rows=1, cols=1)
    tbl.cell(0, 0).text = "3. Define a linked list?"
    buf = BytesIO()
    d.save(buf)

    prev = extract_document_preview("worksheet.docx", buf.getvalue())
    assert prev["status"] == "ok"
    qs = detect_questions_from_units(prev["units"])  # type: ignore[arg-type]
    prompts = [str(q["prompt"]) for q in qs]
    assert not any("Divide the array" in p for p in prompts), prompts
    assert not any("Merge the sorted" in p for p in prompts), prompts
    assert len(qs) == 5, prompts
    assert has_checkable_answer_key(qs[0]) and qs[0]["answer_key"] == "B"
    assert has_checkable_answer_key(qs[1]) and qs[1]["answer_key"] == "C"
    assert any("Define a linked list" in p for p in prompts)

    # PPTX-style no-space numbering ("30.Second..."), A]/B] bracket choices, and "Any Doubts???" filler
    pptx_units = [
        ("Slide 36", "30.Second & fourth Saturdays and every Sunday is a holiday. How many working days?\nA] 24    B] 23\nC] 22    D] 25"),
        ("Slide 37", "37\nAny Doubts???"),
    ]
    pptx_qs = detect_questions_from_units(pptx_units)
    assert len(pptx_qs) == 1, pptx_qs
    assert pptx_qs[0]["question_type"] == "multiple_choice"
    assert "A. 24" in str(pptx_qs[0]["choices"]) and "B. 23" in str(pptx_qs[0]["choices"])

    # Instant theory evaluation with transparent rubric
    from src.doc_practice import evaluate_theory_response
    theory_q = {"prompt": "Explain why binary search has O(log n) time complexity.", "answer_key": "halves sorted array"}
    sc_hi, fb_hi, crit = evaluate_theory_response(
        theory_q,
        "Binary search repeatedly halves the sorted array at each step, giving logarithmic O(log n) time.",
    )
    assert sc_hi == 1.0 and "Complete" in fb_hi and "Rubric:" in crit
    sc_lo, _, _ = evaluate_theory_response(theory_q, "ok")
    assert sc_lo == 0.0


def test_streamlit_app_smoke() -> None:
    app_path = Path(__file__).resolve().parent.parent / "src" / "app.py"
    at = AppTest.from_file(str(app_path)).run(timeout=30)
    assert not at.exception, at.exception
    next(b for b in at.button if b.label == "Simulate: Answered Correct").click().run(timeout=30)
    assert not at.exception, at.exception
    assert len(at.session_state["history"]) == 1

    # Demo Student sees only Live Learner Simulator + Validation & Calibration
    next(b for b in at.button if b.label == "Demo Student").click().run(timeout=30)
    assert not at.exception, at.exception
    assert [t.label for t in at.tabs] == ["Live Learner Simulator", "Validation & Calibration"]

    # Teacher Dashboard is unlocked only with configured APEXEYE_TEACHER_CODE
    import os
    next(b for b in at.button if b.label == "Sign out").click().run(timeout=30)
    os.environ["APEXEYE_TEACHER_CODE"] = "TEST_CODE_99"
    try:
        next(ti for ti in at.text_input if ti.label == "Teacher access code").set_value("TEST_CODE_99")
        next(b for b in at.button if b.label == "Unlock Teacher Dashboard").click().run(timeout=30)
        assert not at.exception, at.exception
        assert [t.label for t in at.tabs] == ["Teacher Dashboard"]
    finally:
        os.environ.pop("APEXEYE_TEACHER_CODE", None)
