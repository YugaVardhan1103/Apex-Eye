"""Demo-only SQLite persistence backend for auth, subjective grading, and class analytics.

Note: Local SQLite storage (`data/apexeye.db`) is intended for local/hackathon demos only.
For production deployments with real student data, use managed durable storage (e.g., PostgreSQL
or Supabase) with encryption at rest and an explicit data-retention policy.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timezone
import hashlib
import hmac
import os
from pathlib import Path
import secrets
import sqlite3
from typing import Iterator

DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent / "data" / "apexeye.db"
_INITIALIZED_DBS: set[str] = set()

_SEED_SUBJECTIVE_QUESTIONS: list[tuple[str, str, str, str, float]] = [
    (
        "SUBJ_ALG_01",
        "Algebra",
        "Explain step-by-step how to solve 3(x - 4) + 2 = 17, and verify your solution.",
        "Award 1.0 for expanding 3x - 12 + 2 = 17, isolating x = 9, and verifying 3(5)+2=17; 0.5 for correct method with minor arithmetic slip.",
        0.10,
    ),
    (
        "SUBJ_DSA_01",
        "Data Structures",
        "Compare a hash table and a balanced binary search tree (BST) for lookup, insertion, and ordered traversal.",
        "Award 1.0 for noting O(1) average hash lookup vs O(log n) BST lookup and BST's O(n) sorted in-order traversal; 0.5 for covering only one operation.",
        0.35,
    ),
    (
        "SUBJ_PRB_01",
        "Probability",
        "A bag has 3 red and 2 blue marbles. Two are drawn without replacement. Explain how to find P(both red).",
        "Award 1.0 for conditional multiplication (3/5)*(2/4) = 3/10 = 0.30; 0.5 for recognizing without-replacement denominator change.",
        0.15,
    ),
    (
        "SUBJ_RAT_01",
        "Ratio & Proportions",
        "If a recipe uses flour and sugar in a 5:2 ratio and you have 350g of flour, show how to compute the sugar needed.",
        "Award 1.0 for setting up 5/2 = 350/x and solving x = 140g; 0.5 for correct proportion setup with arithmetic error.",
        -0.20,
    ),
    (
        "SUBJ_TSD_01",
        "Time, Speed & Distance",
        "A train travels 120 km at 60 km/h and returns 120 km at 40 km/h. Explain why the average speed is not 50 km/h and find it.",
        "Award 1.0 for total distance / total time = 240 / (2 + 3) = 48 km/h and noting more time is spent at the slower speed; 0.5 for partial setup.",
        0.45,
    ),
]


@contextmanager
def _connect(db_path: Path | None = None) -> Iterator[sqlite3.Connection]:
    path = db_path or DEFAULT_DB_PATH
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def _hash_password(password: str, salt: str | None = None) -> str:
    used_salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), used_salt.encode("utf-8"), 100_000).hex()
    return f"{used_salt}${digest}"


def _verify_password(password: str, stored_hash: str) -> bool:
    if "$" not in stored_hash:
        return False
    salt, expected = stored_hash.split("$", 1)
    candidate = _hash_password(password, salt).split("$", 1)[1]
    return hmac.compare_digest(candidate, expected)


def _now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def init_db(db_path: Path | None = None) -> None:
    """Create SQLite tables and seed demo student account and subjective questions once per path."""
    resolved = str((db_path or DEFAULT_DB_PATH).resolve())
    if resolved in _INITIALIZED_DBS and Path(resolved).exists():
        return
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                username TEXT PRIMARY KEY,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL CHECK(role IN ('student', 'teacher')),
                display_name TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS subjective_questions (
                question_id TEXT PRIMARY KEY,
                topic TEXT NOT NULL,
                prompt TEXT NOT NULL,
                rubric TEXT NOT NULL,
                estimated_difficulty REAL NOT NULL DEFAULT 0.0,
                created_at TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS subjective_submissions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                prompt TEXT NOT NULL,
                rubric TEXT NOT NULL,
                answer_text TEXT NOT NULL,
                submitted_at TEXT NOT NULL,
                status TEXT NOT NULL DEFAULT 'pending',
                score REAL,
                teacher_feedback TEXT DEFAULT '',
                graded_by TEXT DEFAULT '',
                graded_at TEXT DEFAULT ''
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS practice_events (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                student_id TEXT NOT NULL,
                question_id TEXT NOT NULL,
                topic TEXT NOT NULL,
                question_type TEXT NOT NULL,
                score REAL NOT NULL,
                predicted_success REAL NOT NULL,
                mastery_after REAL NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )

        now = _now_iso()
        # Purge any legacy shipped teacher_demo account from existing DBs; never ship public teacher credentials.
        conn.execute("DELETE FROM users WHERE username = 'teacher_demo'")
        has_demo = conn.execute("SELECT 1 FROM users WHERE username = 'student_demo'").fetchone()
        if has_demo is None:
            conn.execute(
                "INSERT INTO users (username, password_hash, role, display_name, created_at) VALUES (?, ?, ?, ?, ?)",
                ("student_demo", _hash_password("student123"), "student", "Demo Student", now),
            )
        conn.executemany(
            """
            INSERT OR IGNORE INTO subjective_questions
            (question_id, topic, prompt, rubric, estimated_difficulty, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [(qid, topic, prompt, rubric, diff, now) for qid, topic, prompt, rubric, diff in _SEED_SUBJECTIVE_QUESTIONS],
        )
    _INITIALIZED_DBS.add(resolved)


def authenticate_user(username: str, password: str, db_path: Path | None = None) -> dict[str, str] | None:
    init_db(db_path)
    clean_user = username.strip()
    if not clean_user or not password:
        return None
    with _connect(db_path) as conn:
        row = conn.execute(
            "SELECT username, password_hash, role, display_name FROM users WHERE username = ?",
            (clean_user,),
        ).fetchone()
    if row is None or not _verify_password(password, str(row["password_hash"])):
        return None
    return {
        "username": str(row["username"]),
        "role": str(row["role"]),
        "display_name": str(row["display_name"]),
    }


def verify_teacher_access_code(provided_code: str, configured_code: str | None = None) -> bool:
    """Verify an invite/access code before granting teacher registration or access."""
    expected = (configured_code if configured_code is not None else os.environ.get("APEXEYE_TEACHER_CODE", "")).strip()
    if not expected:
        return False
    return hmac.compare_digest(provided_code.strip(), expected)


def register_user(
    username: str,
    password: str,
    role: str = "student",
    display_name: str = "",
    db_path: Path | None = None,
    teacher_code: str = "",
    configured_teacher_code: str | None = None,
) -> tuple[bool, str]:
    init_db(db_path)
    clean_user = username.strip()
    if len(clean_user) < 3:
        return False, "Username must be at least 3 characters."
    if len(password) < 8:
        return False, "Password must be at least 8 characters."
    if role not in {"student", "teacher"}:
        return False, "Role must be 'student' or 'teacher'."
    if role == "teacher" and not verify_teacher_access_code(teacher_code, configured_teacher_code):
        return False, "Teacher account creation is restricted and requires a valid APEXEYE_TEACHER_CODE."
    clean_name = display_name.strip() or clean_user
    with _connect(db_path) as conn:
        existing = conn.execute("SELECT 1 FROM users WHERE username = ?", (clean_user,)).fetchone()
        if existing is not None:
            return False, f"Username '{clean_user}' is already taken."
        conn.execute(
            "INSERT INTO users (username, password_hash, role, display_name, created_at) VALUES (?, ?, ?, ?, ?)",
            (clean_user, _hash_password(password), role, clean_name, _now_iso()),
        )
        conn.commit()
    return True, f"Account '{clean_user}' created as {role}."


def list_subjective_questions(topic: str | None = None, db_path: Path | None = None) -> list[dict[str, object]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        if topic:
            rows = conn.execute(
                "SELECT question_id, topic, prompt, rubric, estimated_difficulty FROM subjective_questions WHERE topic = ? ORDER BY question_id",
                (topic,),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT question_id, topic, prompt, rubric, estimated_difficulty FROM subjective_questions ORDER BY topic, question_id"
            ).fetchall()
    return [dict(r) for r in rows]


def add_subjective_question(
    question_id: str,
    topic: str,
    prompt: str,
    rubric: str,
    estimated_difficulty: float = 0.0,
    db_path: Path | None = None,
) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT OR REPLACE INTO subjective_questions
            (question_id, topic, prompt, rubric, estimated_difficulty, created_at)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                question_id.strip(),
                topic.strip(),
                prompt.strip(),
                rubric.strip(),
                float(estimated_difficulty),
                _now_iso(),
            ),
        )
        conn.commit()


def submit_subjective_answer(
    student_id: str,
    question_id: str,
    topic: str,
    prompt: str,
    rubric: str,
    answer_text: str,
    db_path: Path | None = None,
) -> int:
    init_db(db_path)
    with _connect(db_path) as conn:
        cur = conn.execute(
            """
            INSERT INTO subjective_submissions
            (student_id, question_id, topic, prompt, rubric, answer_text, submitted_at, status)
            VALUES (?, ?, ?, ?, ?, ?, ?, 'pending')
            """,
            (student_id, question_id, topic, prompt, rubric, answer_text.strip(), _now_iso()),
        )
        conn.commit()
        return int(cur.lastrowid or 0)


def list_subjective_submissions(
    status: str | None = None,
    student_id: str | None = None,
    db_path: Path | None = None,
) -> list[dict[str, object]]:
    init_db(db_path)
    clauses: list[str] = []
    params: list[object] = []
    if status:
        clauses.append("status = ?")
        params.append(status)
    if student_id:
        clauses.append("student_id = ?")
        params.append(student_id)
    where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect(db_path) as conn:
        rows = conn.execute(
            f"SELECT * FROM subjective_submissions {where} ORDER BY id DESC",
            tuple(params),
        ).fetchall()
    return [dict(r) for r in rows]


def grade_subjective_submission(
    submission_id: int,
    score: float,
    teacher_feedback: str,
    graded_by: str,
    caller_role: str,
    db_path: Path | None = None,
) -> dict[str, object] | None:
    if caller_role != "teacher":
        raise PermissionError("Only teacher accounts may grade subjective submissions.")
    init_db(db_path)
    clamped_score = max(0.0, min(1.0, float(score)))
    with _connect(db_path) as conn:
        existing = conn.execute(
            "SELECT status FROM subjective_submissions WHERE id = ?",
            (int(submission_id),),
        ).fetchone()
        if existing is None or str(existing["status"]) != "pending":
            return None
        conn.execute(
            """
            UPDATE subjective_submissions
            SET status = 'graded', score = ?, teacher_feedback = ?, graded_by = ?, graded_at = ?
            WHERE id = ? AND status = 'pending'
            """,
            (clamped_score, teacher_feedback.strip(), graded_by.strip(), _now_iso(), int(submission_id)),
        )
        row = conn.execute("SELECT * FROM subjective_submissions WHERE id = ?", (int(submission_id),)).fetchone()
    return dict(row) if row is not None else None


def record_practice_event(
    student_id: str,
    question_id: str,
    topic: str,
    question_type: str,
    score: float,
    predicted_success: float,
    mastery_after: float,
    db_path: Path | None = None,
) -> None:
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute(
            """
            INSERT INTO practice_events
            (student_id, question_id, topic, question_type, score, predicted_success, mastery_after, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                student_id,
                question_id,
                topic,
                question_type,
                float(score),
                float(predicted_success),
                float(mastery_after),
                _now_iso(),
            ),
        )
        conn.commit()


def list_practice_events(student_id: str | None = None, db_path: Path | None = None) -> list[dict[str, object]]:
    init_db(db_path)
    with _connect(db_path) as conn:
        if student_id:
            rows = conn.execute(
                "SELECT * FROM practice_events WHERE student_id = ? ORDER BY id DESC",
                (student_id,),
            ).fetchall()
        else:
            rows = conn.execute("SELECT * FROM practice_events ORDER BY id DESC").fetchall()
    return [dict(r) for r in rows]


def reset_demo_activity(db_path: Path | None = None) -> None:
    """Clear subjective submissions and practice events for a fresh demo run."""
    init_db(db_path)
    with _connect(db_path) as conn:
        conn.execute("DELETE FROM subjective_submissions")
        conn.execute("DELETE FROM practice_events")
        conn.commit()
