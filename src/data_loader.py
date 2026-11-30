"""Data loading, normalization, synthetic fallback, and student-level splitting."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pandas as pd


STANDARD_COLUMNS = ["user_id", "problem_id", "skill_id", "correct"]
MAX_ROWS = 75000
DEFAULT_LOCAL_CSV = Path(__file__).resolve().parent.parent / "data" / "student_interactions.csv"
DOWNLOADS_DEFAULT_CSV = Path("C:/Users/yugav/Downloads/student_interactions.csv")
ELO_400_SCALE = 400.0 / float(np.log(10.0))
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


def convert_elo_difficulty_to_logit(series: pd.Series) -> pd.Series:
    """Convert 400-point Elo item difficulties (centered at 1000) to the model's logit scale.

    For datasets using standard 400-point Elo ratings (e.g., 700-1450), converts via:
        beta = (difficulty - 1000.0) / (400.0 / ln(10))
    If all non-null values already fall within [-6.0, 6.0], treats them as logit-scale.
    """
    numeric = pd.to_numeric(series, errors="coerce")
    valid = numeric.dropna()
    if valid.empty:
        return pd.Series(np.nan, index=series.index, dtype=float)
    if valid.abs().max() <= 6.0:
        return numeric.clip(-6.0, 6.0).astype(float)
    converted = (numeric - 1000.0) / ELO_400_SCALE
    return converted.clip(-6.0, 6.0).astype(float)


def _validate_schema(df: pd.DataFrame) -> tuple[str, str, str, str, str | None]:
    """Validate required interaction columns and resolve standard column mappings."""
    if len(df.columns) == 0:
        raise ValueError(
            "The CSV file has no header columns. Expected columns for learner ID "
            "(`user_id` or `student_id`), item ID (`problem_id` or `question_id`), "
            "skill/topic (`skill_id`, `topic`, `skill_name`, or `tags`), and correctness (`correct`)."
        )

    cols = set(df.columns)
    user_col = next((c for c in ("user_id", "student_id") if c in cols), None)
    item_col = next((c for c in ("problem_id", "question_id") if c in cols), None)
    skill_col = next((c for c in ("skill_id", "topic", "tags", "skill_name") if c in cols), None)
    correct_col = "correct" if "correct" in cols else None
    order_col = next((c for c in ("order_id", "timestamp") if c in cols), None)

    missing: list[str] = []
    if user_col is None:
        missing.append(
            "learner ID (`user_id` or `student_id` — required for student-level evaluation)"
        )
    if item_col is None:
        missing.append("item ID (`problem_id` or `question_id`)")
    if skill_col is None:
        missing.append("skill/topic (`skill_id`, `topic`, `skill_name`, or `tags`)")
    if correct_col is None:
        missing.append("correctness (`correct`)")

    if missing:
        found_cols = ", ".join(str(c) for c in df.columns)
        raise ValueError(
            "Invalid CSV schema — missing required "
            + "; ".join(missing)
            + f". Found columns: [{found_cols}]."
        )

    assert user_col is not None and item_col is not None and skill_col is not None and correct_col is not None
    return user_col, item_col, skill_col, correct_col, order_col


def _normalize_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate and normalize ASSISTments 2009-2010 or EdNet KT1 DataFrames."""
    df = df.rename(columns=lambda c: str(c).strip())
    user_col, item_col, skill_col, correct_col, order_col = _validate_schema(df)

    cols = set(df.columns)
    text_col = next((name for name in ("question_text", "question", "prompt", "item_text") if name in cols), None)

    skill_series = df[skill_col]
    if skill_col == "skill_id" and "skill_name" in cols:
        skill_series = df["skill_name"].fillna(df["skill_id"])

    if order_col == "timestamp":
        numeric_ts = pd.to_numeric(df["timestamp"], errors="coerce")
        if numeric_ts.notna().all():
            order_series = numeric_ts
        else:
            parsed_ts = pd.to_datetime(df["timestamp"], errors="coerce")
            order_series = parsed_ts.fillna(pd.Timestamp.min)
    elif order_col is not None:
        order_series = df[order_col]
    else:
        order_series = np.arange(len(df))

    out = pd.DataFrame(
        {
            "user_id": df[user_col],
            "problem_id": df[item_col],
            "skill_id": skill_series,
            "correct": df[correct_col],
            "_order": order_series,
        }
    )

    out = out.dropna(subset=["user_id", "problem_id", "skill_id", "correct"]).copy()
    out["user_id"] = out["user_id"].astype(str).str.strip()
    out["problem_id"] = out["problem_id"].astype(str).str.strip()
    out["skill_id"] = out["skill_id"].astype(str).str.strip()
    out = out[
        (out["user_id"] != "") & (out["problem_id"] != "") & (out["skill_id"] != "")
    ]
    out["correct"] = pd.to_numeric(out["correct"], errors="coerce")
    out = out.dropna(subset=["correct"])
    out["correct"] = (out["correct"] >= 0.5).astype(int)

    if out.empty:
        raise ValueError(
            "No valid interaction rows remained after cleaning. Ensure rows have non-empty "
            "learner ID, item ID, skill/topic, and numeric correctness (0/1)."
        )

    if text_col:
        out["question_text"] = df.loc[out.index, text_col].fillna("").astype(str)
    if "question_difficulty" in cols:
        out["item_difficulty_prior"] = convert_elo_difficulty_to_logit(
            df.loc[out.index, "question_difficulty"]
        )
    if "learner_profile" in cols:
        out["learner_profile"] = df.loc[out.index, "learner_profile"].fillna("").astype(str)
    if "response_time_sec" in cols:
        out["response_time_sec"] = pd.to_numeric(
            df.loc[out.index, "response_time_sec"], errors="coerce"
        )

    out = out.sort_values(["user_id", "_order"], kind="mergesort").drop(columns=["_order"])
    if len(out) > MAX_ROWS:
        out = out.iloc[:MAX_ROWS].copy()
    return out.reset_index(drop=True)


def get_builtin_dataset_path() -> Path | None:
    """Return the path to the built-in student_interactions.csv if available locally."""
    if DEFAULT_LOCAL_CSV.exists():
        return DEFAULT_LOCAL_CSV
    if DOWNLOADS_DEFAULT_CSV.exists():
        return DOWNLOADS_DEFAULT_CSV
    return None


def load_interactions(csv_path: str | Path | None = None) -> pd.DataFrame:
    """Load interaction CSV, built-in student_interactions.csv, or synthetic fallback."""
    if csv_path is None or str(csv_path).strip() == "":
        builtin_path = get_builtin_dataset_path()
        if builtin_path is not None:
            df = pd.read_csv(builtin_path, low_memory=False)
            return _normalize_dataframe(df)
        return generate_synthetic_data()
    df = pd.read_csv(csv_path, low_memory=False)
    return _normalize_dataframe(df)


def inspect_data_quality(df: pd.DataFrame) -> dict[str, object]:
    """Inspect cleaned interactions for data-quality issues without blocking small valid datasets."""
    n_rows = int(len(df))
    n_users = int(df["user_id"].nunique()) if n_rows else 0
    n_topics = int(df["skill_id"].nunique()) if n_rows else 0
    n_outcomes = int(df["correct"].nunique()) if n_rows else 0

    item_skill_counts = (
        df.groupby("problem_id")["skill_id"].nunique() if n_rows else pd.Series(dtype=int)
    )
    conflicting_items = [
        str(idx) for idx in item_skill_counts[item_skill_counts > 1].index.tolist()
    ]

    warnings: list[str] = []
    if n_users < 2:
        warnings.append(
            f"Insufficient learner count ({n_users} learner): at least 2 learners are required "
            "for a student-level train/test split, so held-out evaluation is disabled."
        )
    if n_rows < 10 or n_topics < 2:
        warnings.append(
            f"Small dataset ({n_rows} usable row(s), {n_topics} topic(s)): the simulator remains "
            "usable, but held-out evaluation may be limited or unavailable."
        )
    if n_outcomes < 2:
        warnings.append(
            "No outcome variation: all usable interactions share the same correctness value. "
            "ROC-AUC and calibration metrics are disabled."
        )
    if conflicting_items:
        sample = ", ".join(conflicting_items[:5])
        suffix = ", ..." if len(conflicting_items) > 5 else ""
        warnings.append(
            f"Conflicting item-skill mappings: {len(conflicting_items)} item(s) appear under "
            f"multiple skills (e.g. {sample}{suffix}). Item difficulty estimates may be noisy."
        )

    return {
        "n_rows": n_rows,
        "n_users": n_users,
        "n_topics": n_topics,
        "n_outcomes": n_outcomes,
        "conflicting_items": conflicting_items,
        "warnings": warnings,
    }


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
