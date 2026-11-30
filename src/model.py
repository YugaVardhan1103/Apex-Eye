"""Multi-Skill Elo knowledge tracing engine and held-out evaluation."""

from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score


def _sigmoid(x: float) -> float:
    clipped = float(np.clip(x, -20.0, 20.0))
    return float(1.0 / (1.0 + np.exp(-clipped)))


def _prob_to_logit(p: float) -> float:
    p_clipped = float(np.clip(p, 0.02, 0.98))
    return float(np.log(p_clipped / (1.0 - p_clipped)))


class MultiSkillElo:
    """Dynamic Multi-Skill Elo knowledge tracing model."""

    def __init__(self, k_student: float = 0.40, k_item: float = 0.15) -> None:
        self.k_student = float(k_student)
        self.k_item = float(k_item)
        self.global_accuracy: float = 0.65
        self.global_prior_theta: float = 0.0
        self.topic_accuracy: dict[str, float] = {}
        self.topic_prior_theta: dict[str, float] = {}
        self.student_ratings: dict[str, dict[str, float]] = {}
        self.item_difficulties: dict[str, float] = {}
        self.item_skills: dict[str, str] = {}
        self.topic_items: dict[str, list[str]] = defaultdict(list)

    def _get_prior_theta(self, skill_id: str) -> float:
        return self.topic_prior_theta.get(skill_id, self.global_prior_theta)

    def get_student_rating(self, user_id: str, skill_id: str) -> float:
        user_map = self.student_ratings.get(user_id)
        if user_map is not None and skill_id in user_map:
            return float(user_map[skill_id])
        return self._get_prior_theta(skill_id)

    def set_student_rating(self, user_id: str, skill_id: str, rating: float) -> None:
        if user_id not in self.student_ratings:
            self.student_ratings[user_id] = {}
        self.student_ratings[user_id][skill_id] = float(rating)

    def initialize_student_profile(self, user_id: str, base_rating: float) -> None:
        self.student_ratings[user_id] = {
            skill_id: float(base_rating) for skill_id in self.topic_items.keys()
        }

    def get_item_difficulty(self, problem_id: str) -> float:
        return float(self.item_difficulties.get(problem_id, 0.0))

    def get_mastery_pct(self, user_id: str, skill_id: str) -> float:
        theta = self.get_student_rating(user_id, skill_id)
        return float(_sigmoid(theta) * 100.0)

    def predict_proba(self, user_id: str, problem_id: str, skill_id: str) -> float:
        theta = self.get_student_rating(user_id, skill_id)
        beta = self.get_item_difficulty(problem_id)
        return _sigmoid(theta - beta)

    def update(self, user_id: str, problem_id: str, skill_id: str, correct: int) -> float:
        if problem_id not in self.item_skills:
            self.item_skills[problem_id] = skill_id
            if problem_id not in self.topic_items[skill_id]:
                self.topic_items[skill_id].append(problem_id)

        theta = self.get_student_rating(user_id, skill_id)
        beta = self.get_item_difficulty(problem_id)
        pred = _sigmoid(theta - beta)
        error = float(correct) - pred

        new_theta = float(np.clip(theta + self.k_student * error, -6.0, 6.0))
        new_beta = float(np.clip(beta - self.k_item * error, -6.0, 6.0))

        self.set_student_rating(user_id, skill_id, new_theta)
        self.item_difficulties[problem_id] = new_beta
        return pred

    def fit(self, train_df: pd.DataFrame) -> "MultiSkillElo":
        if train_df.empty:
            return self

        self.global_accuracy = float(train_df["correct"].mean())
        self.global_prior_theta = _prob_to_logit(self.global_accuracy)

        topic_means = train_df.groupby("skill_id")["correct"].mean()
        self.topic_accuracy = {str(k): float(v) for k, v in topic_means.items()}
        self.topic_prior_theta = {
            str(k): _prob_to_logit(float(v)) - self.global_prior_theta
            for k, v in topic_means.items()
        }

        self.student_ratings.clear()
        self.item_difficulties.clear()
        self.item_skills.clear()
        self.topic_items.clear()

        for row in train_df.itertuples(index=False):
            self.update(
                user_id=str(row.user_id),
                problem_id=str(row.problem_id),
                skill_id=str(row.skill_id),
                correct=int(row.correct),
            )

        return self

    def evaluate(self, test_df: pd.DataFrame, n_bins: int = 10) -> dict[str, object]:
        if test_df.empty:
            return {
                "metrics_table": pd.DataFrame(),
                "y_true": np.array([], dtype=int),
                "y_prob_elo": np.array([], dtype=float),
                "y_prob_baseline": np.array([], dtype=float),
                "elo_cal_true": np.array([], dtype=float),
                "elo_cal_pred": np.array([], dtype=float),
                "base_cal_true": np.array([], dtype=float),
                "base_cal_pred": np.array([], dtype=float),
            }

        sim_student_ratings: dict[str, dict[str, float]] = {}
        y_true: list[int] = []
        y_prob_elo: list[float] = []
        y_prob_base: list[float] = []

        for row in test_df.itertuples(index=False):
            user_id = str(row.user_id)
            problem_id = str(row.problem_id)
            skill_id = str(row.skill_id)
            correct = int(row.correct)

            if user_id not in sim_student_ratings:
                sim_student_ratings[user_id] = {}
            theta = sim_student_ratings[user_id].get(skill_id, self._get_prior_theta(skill_id))
            beta = self.get_item_difficulty(problem_id)

            pred_elo = _sigmoid(theta - beta)
            pred_base = self.topic_accuracy.get(skill_id, self.global_accuracy)

            y_true.append(correct)
            y_prob_elo.append(pred_elo)
            y_prob_base.append(pred_base)

            error = float(correct) - pred_elo
            sim_student_ratings[user_id][skill_id] = float(
                np.clip(theta + self.k_student * error, -6.0, 6.0)
            )

        y_true_arr = np.asarray(y_true, dtype=int)
        y_elo_arr = np.asarray(y_prob_elo, dtype=float)
        y_base_arr = np.asarray(y_prob_base, dtype=float)

        def _compute_scores(probs: np.ndarray) -> tuple[float, float, float]:
            auc = (
                float(roc_auc_score(y_true_arr, probs))
                if len(np.unique(y_true_arr)) > 1
                else float("nan")
            )
            acc = float(accuracy_score(y_true_arr, (probs >= 0.5).astype(int)))
            brier = float(brier_score_loss(y_true_arr, probs))
            return auc, acc, brier

        elo_auc, elo_acc, elo_brier = _compute_scores(y_elo_arr)
        base_auc, base_acc, base_brier = _compute_scores(y_base_arr)

        metrics_table = pd.DataFrame(
            [
                {
                    "Model": "Topic Accuracy Baseline",
                    "ROC-AUC": round(base_auc, 4),
                    "Accuracy": round(base_acc, 4),
                    "Brier Score": round(base_brier, 4),
                },
                {
                    "Model": "Multi-Skill Elo KT",
                    "ROC-AUC": round(elo_auc, 4),
                    "Accuracy": round(elo_acc, 4),
                    "Brier Score": round(elo_brier, 4),
                },
            ]
        )

        elo_cal_true, elo_cal_pred = calibration_curve(
            y_true_arr, y_elo_arr, n_bins=n_bins, strategy="uniform"
        )
        base_cal_true, base_cal_pred = calibration_curve(
            y_true_arr, y_base_arr, n_bins=n_bins, strategy="uniform"
        )

        return {
            "metrics_table": metrics_table,
            "y_true": y_true_arr,
            "y_prob_elo": y_elo_arr,
            "y_prob_baseline": y_base_arr,
            "elo_cal_true": elo_cal_true,
            "elo_cal_pred": elo_cal_pred,
            "base_cal_true": base_cal_true,
            "base_cal_pred": base_cal_pred,
        }
