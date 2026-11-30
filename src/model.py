"""Multi-Skill Elo knowledge tracing model and evaluation utilities."""

from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score


def parse_skills(skills_value: str) -> list[str]:
    """Split a pipe- or semicolon-delimited skill string into a list."""
    if not skills_value:
        return ["general"]
    sep = "|" if "|" in skills_value else ";"
    parts = [s.strip() for s in str(skills_value).split(sep) if s.strip()]
    return parts or ["general"]


class MultiSkillElo:
    """Multi-Skill Elo model tracking student skill mastery and question difficulty."""

    def __init__(
        self,
        initial_rating: float = 0.0,
        k_student: float = 0.35,
        k_question: float = 0.15,
    ) -> None:
        self.initial_rating = initial_rating
        self.k_student = k_student
        self.k_question = k_question
        self.student_skills: dict[str, dict[str, float]] = defaultdict(
            lambda: defaultdict(lambda: self.initial_rating)
        )
        self.question_difficulty: dict[str, float] = defaultdict(lambda: self.initial_rating)
        self.question_skills: dict[str, list[str]] = {}

    def predict_proba(self, student_id: str, question_id: str, skills: list[str] | None = None) -> float:
        """Predict probability of a correct response."""
        skill_list = skills or self.question_skills.get(question_id, ["general"])
        mastery = np.mean([self.student_skills[student_id][sk] for sk in skill_list])
        difficulty = self.question_difficulty[question_id]
        logit = float(mastery - difficulty)
        return float(1.0 / (1.0 + np.exp(-logit)))

    def update(self, student_id: str, question_id: str, skills: list[str], correct: int) -> float:
        """Predict, then update student skill mastery and question difficulty."""
        self.question_skills[question_id] = skills
        pred = self.predict_proba(student_id, question_id, skills)
        error = float(correct) - pred

        skill_step = (self.k_student * error) / max(len(skills), 1)
        for sk in skills:
            self.student_skills[student_id][sk] += skill_step

        self.question_difficulty[question_id] -= self.k_question * error
        return pred

    def fit_and_predict(self, df: pd.DataFrame) -> pd.DataFrame:
        """Run online Multi-Skill Elo over chronologically ordered interactions."""
        preds = []
        for row in df.itertuples(index=False):
            skills = parse_skills(row.skills)
            pred = self.update(
                student_id=str(row.student_id),
                question_id=str(row.question_id),
                skills=skills,
                correct=int(row.correct),
            )
            preds.append(pred)

        result = df.copy()
        result["pred_prob"] = preds
        return result


def evaluate_predictions(y_true: np.ndarray | pd.Series, y_prob: np.ndarray | pd.Series, n_bins: int = 8) -> dict:
    """Compute ROC-AUC, Accuracy, Brier Score, and calibration curve data."""
    y_true_arr = np.asarray(y_true, dtype=int)
    y_prob_arr = np.asarray(y_prob, dtype=float)
    y_pred_arr = (y_prob_arr >= 0.5).astype(int)

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if len(np.unique(y_true_arr)) > 1 else float("nan")
    acc = float(accuracy_score(y_true_arr, y_pred_arr))
    brier = float(brier_score_loss(y_true_arr, y_prob_arr))
    prob_true, prob_pred = calibration_curve(y_true_arr, y_prob_arr, n_bins=n_bins, strategy="uniform")

    return {
        "roc_auc": roc_auc,
        "accuracy": acc,
        "brier_score": brier,
        "calibration_true": prob_true,
        "calibration_pred": prob_pred,
    }
