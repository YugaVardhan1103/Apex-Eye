"""Dataset loaders for ASSISTments 2009-2010, EdNet KT1, and synthetic fallback."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


REQUIRED_COLUMNS = ["student_id", "question_id", "skills", "correct", "timestamp"]


def generate_synthetic_data(
    n_students: int = 80,
    n_questions: int = 120,
    n_skills: int = 6,
    interactions_per_student: int = 40,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate a synthetic student-question interaction dataset."""
    rng = np.random.default_rng(seed)
    skill_names = [f"skill_{i + 1}" for i in range(n_skills)]

    question_skills = {}
    question_diff = {}
    for q_idx in range(n_questions):
        q_id = f"Q{q_idx + 1:03d}"
        k = int(rng.choice([1, 2], p=[0.65, 0.35]))
        chosen = rng.choice(skill_names, size=k, replace=False).tolist()
        question_skills[q_id] = chosen
        question_diff[q_id] = float(rng.normal(0.0, 1.0))

    rows = []
    for s_idx in range(n_students):
        s_id = f"S{s_idx + 1:03d}"
        mastery = {sk: float(rng.normal(0.0, 0.9)) for sk in skill_names}
        q_choices = rng.choice(list(question_skills.keys()), size=interactions_per_student, replace=False)

        for step, q_id in enumerate(q_choices):
            skills = question_skills[q_id]
            avg_mastery = float(np.mean([mastery[sk] for sk in skills]))
            logit = avg_mastery - question_diff[q_id]
            prob = 1.0 / (1.0 + np.exp(-logit))
            correct = int(rng.random() < prob)

            rows.append(
                {
                    "student_id": s_id,
                    "question_id": q_id,
                    "skills": "|".join(skills),
                    "correct": correct,
                    "timestamp": step,
                }
            )

            for sk in skills:
                mastery[sk] += 0.08 if correct else 0.02

    return pd.DataFrame(rows, columns=REQUIRED_COLUMNS)


def load_assistments(path: str | Path) -> pd.DataFrame:
    """Load and normalize ASSISTments 2009-2010 CSV data."""
    df = pd.read_csv(path, low_memory=False)
    df = df.dropna(subset=["user_id", "problem_id", "correct"])

    skill_col = "skill_name" if "skill_name" in df.columns else "skill_id"
    if skill_col in df.columns:
        skills = df[skill_col].fillna("general").astype(str)
    else:
        skills = pd.Series(["general"] * len(df), index=df.index)

    order_col = "order_id" if "order_id" in df.columns else None
    timestamps = df[order_col] if order_col else np.arange(len(df))

    normalized = pd.DataFrame(
        {
            "student_id": df["user_id"].astype(str),
            "question_id": df["problem_id"].astype(str),
            "skills": skills,
            "correct": df["correct"].astype(int).clip(0, 1),
            "timestamp": timestamps,
        }
    )
    return normalized.sort_values(["student_id", "timestamp"]).reset_index(drop=True)


def load_ednet_kt1(path: str | Path) -> pd.DataFrame:
    """Load and normalize EdNet KT1 CSV data."""
    df = pd.read_csv(path, low_memory=False)
    required = {"question_id", "correct"}
    if not required.issubset(df.columns):
        raise ValueError(f"EdNet KT1 CSV must contain columns: {sorted(required)}")

    student_col = "student_id" if "student_id" in df.columns else "user_id"
    students = df[student_col].astype(str) if student_col in df.columns else "ednet_user"
    skills = df["tags"].fillna("general").astype(str) if "tags" in df.columns else "general"
    timestamps = df["timestamp"] if "timestamp" in df.columns else np.arange(len(df))

    normalized = pd.DataFrame(
        {
            "student_id": students,
            "question_id": df["question_id"].astype(str),
            "skills": skills,
            "correct": df["correct"].astype(int).clip(0, 1),
            "timestamp": timestamps,
        }
    )
    return normalized.sort_values(["student_id", "timestamp"]).reset_index(drop=True)


def load_dataset(source: str = "synthetic", path: str | Path | None = None) -> pd.DataFrame:
    """Load a supported dataset or fall back to synthetic data."""
    source_key = source.strip().lower()
    if source_key == "assistments" and path is not None:
        return load_assistments(path)
    if source_key == "ednet" and path is not None:
        return load_ednet_kt1(path)
    return generate_synthetic_data()
