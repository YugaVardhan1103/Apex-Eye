"""Next-question recommender targeting ~70-75% predicted success probability."""

from __future__ import annotations

import pandas as pd
from src.model import MultiSkillElo


def recommend_next_questions(
    model: MultiSkillElo,
    student_id: str,
    candidate_questions: list[str] | None = None,
    attempted_questions: set[str] | None = None,
    target_prob: float = 0.725,
    top_k: int = 5,
) -> pd.DataFrame:
    """Rank candidate questions by proximity to the target success probability."""
    attempted = attempted_questions or set()
    pool = candidate_questions if candidate_questions is not None else list(model.question_skills.keys())

    rows = []
    for q_id in pool:
        if q_id in attempted:
            continue
        skills = model.question_skills.get(q_id, ["general"])
        pred_prob = model.predict_proba(student_id, q_id, skills)
        rows.append(
            {
                "question_id": q_id,
                "skills": "|".join(skills),
                "difficulty": round(model.question_difficulty[q_id], 3),
                "predicted_success_prob": round(pred_prob, 4),
                "distance_to_target": round(abs(pred_prob - target_prob), 4),
                "in_target_band_70_75": 0.70 <= pred_prob <= 0.75,
            }
        )

    if not rows:
        return pd.DataFrame(
            columns=[
                "question_id",
                "skills",
                "difficulty",
                "predicted_success_prob",
                "distance_to_target",
                "in_target_band_70_75",
            ]
        )

    recs = pd.DataFrame(rows).sort_values(["distance_to_target", "question_id"]).head(top_k)
    return recs.reset_index(drop=True)
