"""Adaptive next-question recommender targeting the 70-75% learning zone."""

from __future__ import annotations

import numpy as np
from src.model import MultiSkillElo


def _classify_difficulty_tier(beta: float, topic_betas: list[float]) -> str:
    if len(topic_betas) >= 3:
        q33, q67 = np.percentile(topic_betas, [33.3, 66.7])
        if beta <= q33:
            return "foundational"
        if beta <= q67:
            return "medium-difficulty"
        return "hard"
    if beta < -0.5:
        return "foundational"
    if beta <= 0.5:
        return "medium-difficulty"
    return "hard"


def recommend_next_question(
    model: MultiSkillElo,
    user_id: str,
    skill_id: str,
    candidate_items: list[str],
    attempted_ids: set[str] | list[str],
    target_prob: float = 0.72,
) -> dict[str, object]:
    """Select the unattempted question closest to target_prob (default 0.72)."""
    attempted_set = set(attempted_ids)
    mastery_pct = model.get_mastery_pct(user_id, skill_id)

    if not candidate_items:
        return {
            "problem_id": "N/A",
            "skill_id": skill_id,
            "predicted_success": 0.5,
            "mastery_pct": round(mastery_pct, 1),
            "difficulty_tier": "medium-difficulty",
            "explanation": f"No candidate items are available for {skill_id}.",
        }

    unattempted = [item for item in candidate_items if item not in attempted_set]
    exhausted = len(unattempted) == 0
    pool = candidate_items if exhausted else unattempted

    topic_betas = [model.get_item_difficulty(item) for item in candidate_items]

    best_item = pool[0]
    best_prob = model.predict_proba(user_id, best_item, skill_id)
    best_dist = abs(best_prob - target_prob)

    for item in pool[1:]:
        prob = model.predict_proba(user_id, item, skill_id)
        dist = abs(prob - target_prob)
        if dist < best_dist:
            best_item = item
            best_prob = prob
            best_dist = dist

    best_beta = model.get_item_difficulty(best_item)
    tier = _classify_difficulty_tier(best_beta, topic_betas)
    pred_pct = best_prob * 100.0
    target_pct = target_prob * 100.0

    recycle_note = (
        " All unique items in this topic were completed, so this item was recycled from the topic pool."
        if exhausted
        else ""
    )
    explanation = (
        f"Selected {best_item} ({tier}) for {skill_id}: with your current mastery at "
        f"{mastery_pct:.1f}%, your predicted success probability is {pred_pct:.1f}%, "
        f"which is the closest match to the optimal {target_pct:.0f}% (70-75%) learning zone."
        f"{recycle_note}"
    )

    return {
        "problem_id": best_item,
        "skill_id": skill_id,
        "predicted_success": float(best_prob),
        "mastery_pct": round(mastery_pct, 1),
        "difficulty_tier": tier,
        "explanation": explanation,
    }
