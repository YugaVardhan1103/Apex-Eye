"""Data loading, normalization, synthetic fallback, and student-level splitting."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


STANDARD_COLUMNS = ["user_id", "problem_id", "skill_id", "correct"]
MAX_ROWS = 75000
SYNTHETIC_TOPICS = [
    "Algebra",
    "Probability & Statistics",
    "Algorithms & Complexity",
    "Data Structures",
]


def generate_synthetic_data(
    n_students: int = 250,
    items_per_topic: int = 25,
    min_interactions: int = 24,
    max_interactions: int = 44,
    seed: int = 42,
) -> pd.DataFrame:
    """Generate synthetic student-item interactions across 4 math/CS topics."""
    rng = np.random.default_rng(seed)

    catalog: list[tuple[str, str, float]] = []
    for t_idx, topic in enumerate(SYNTHETIC_TOPICS):
        difficulties = np.linspace(-1.6, 1.6, items_per_topic) + rng.normal(0.0, 0.2, items_per_topic)
        for i_idx, diff in enumerate(difficulties):
            problem_id = f"Q_{t_idx + 1}_{i_idx + 1:02d}"
            catalog.append((problem_id, topic, float(diff)))

    rows: list[dict[str, object]] = []
    for s_idx in range(n_students):
        user_id = f"STU_{s_idx + 1:04d}"
        base_ability = float(rng.normal(0.0, 0.9))
        abilities = {
            topic: base_ability + float(rng.normal(0.0, 0.45))
            for topic in SYNTHETIC_TOPICS
        }
        n_steps = int(rng.integers(min_interactions, max_interactions + 1))
        chosen_indices = rng.choice(len(catalog), size=min(n_steps, len(catalog)), replace=False)

        for idx in chosen_indices:
            problem_id, skill_id, beta = catalog[int(idx)]
            theta = abilities[skill_id]
            logit = float(np.clip(theta - beta, -20.0, 20.0))
            prob = 1.0 / (1.0 + np.exp(-logit))
            correct = int(rng.random() < prob)
            rows.append(
                {
                    "user_id": user_id,
                    "problem_id": problem_id,
                    "skill_id": skill_id,
                    "correct": correct,
                }
            )
            abilities[skill_id] += 0.06 if correct else 0.015

    return pd.DataFrame(rows, columns=STANDARD_COLUMNS)


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize ASSISTments 2009-2010 or EdNet KT1 DataFrames to standard columns."""
    cols = set(df.columns)

    text_col = next((name for name in ("question_text", "question", "prompt", "item_text") if name in cols), None)

    if {"user_id", "problem_id", "skill_id", "correct"}.issubset(cols):
        skill_series = df["skill_id"]
        if "skill_name" in cols:
            skill_series = df["skill_name"].fillna(df["skill_id"])
        order_col = "order_id" if "order_id" in cols else ("timestamp" if "timestamp" in cols else None)
        out = pd.DataFrame(
            {
                "user_id": df["user_id"],
                "problem_id": df["problem_id"],
                "skill_id": skill_series,
                "correct": df["correct"],
                "_order": df[order_col] if order_col else np.arange(len(df)),
            }
        )
    elif {"question_id", "correct"}.issubset(cols):
        user_col = "user_id" if "user_id" in cols else ("student_id" if "student_id" in cols else None)
        skill_col = "tags" if "tags" in cols else ("skill_id" if "skill_id" in cols else None)
        order_col = "timestamp" if "timestamp" in cols else None
        out = pd.DataFrame(
            {
                "user_id": df[user_col] if user_col else "ednet_user_1",
                "problem_id": df["question_id"],
                "skill_id": df[skill_col] if skill_col else np.nan,
                "correct": df["correct"],
                "_order": df[order_col] if order_col else np.arange(len(df)),
            }
        )
    else:
        raise ValueError(
            "Unsupported CSV schema. Expected ASSISTments (user_id, problem_id, skill_id, correct) "
            "or EdNet KT1 (question_id, tags/skill_id, correct)."
        )

    out = out.dropna(subset=["user_id", "problem_id", "skill_id", "correct"]).copy()
    out["skill_id"] = out["skill_id"].astype(str).str.strip()
    out = out[out["skill_id"] != ""]
    out["correct"] = pd.to_numeric(out["correct"], errors="coerce")
    out = out.dropna(subset=["correct"])
    out["correct"] = (out["correct"] >= 0.5).astype(int)
    out["user_id"] = out["user_id"].astype(str)
    out["problem_id"] = out["problem_id"].astype(str)
    if text_col:
        out["question_text"] = df.loc[out.index, text_col].fillna("").astype(str)

    out = out.sort_values(["user_id", "_order"], kind="mergesort").drop(columns=["_order"])
    if len(out) > MAX_ROWS:
        out = out.iloc[:MAX_ROWS].copy()
    return out.reset_index(drop=True)


def load_interactions(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load interaction CSV or fall back to realistic synthetic data."""
    if csv_path is None or str(csv_path).strip() == "":
        return generate_synthetic_data()
    if hasattr(csv_path, "read"):
        df = pd.read_csv(csv_path, low_memory=False)
    else:
        df = pd.read_csv(csv_path, low_memory=False)
    return _normalize_dataframe(df)


def split_by_student(
    df: pd.DataFrame,
    test_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Perform a strict student-level train/test split by user_id."""
    unique_users = df["user_id"].unique()
    if len(unique_users) < 2:
        return df.copy(), df.iloc[0:0].copy()

    rng = np.random.default_rng(seed)
    shuffled = np.asarray(unique_users, dtype=object).copy()
    rng.shuffle(shuffled)

    n_test = max(1, int(round(len(shuffled) * test_size)))
    n_test = min(n_test, len(shuffled) - 1)
    test_users = set(shuffled[:n_test])

    is_test = df["user_id"].isin(test_users)
    train_df = df[~is_test].reset_index(drop=True)
    test_df = df[is_test].reset_index(drop=True)
    return train_df, test_df
