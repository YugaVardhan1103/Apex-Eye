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
    """Dynamic Multi-Skill Elo knowledge tracing model.

    Rating & Prior Convention (Absolute Ability):
        All learner skill ratings (``theta``), priors (``global_prior_theta``,
        ``topic_prior_theta``), and item difficulties (``beta``) live on the
        same **absolute logit scale** (clamped to ``[-6.0, 6.0]``):

        * ``theta = 0.0`` corresponds to 50% baseline mastery against a
          reference item of difficulty ``beta = 0.0``.
        * Topic priors are absolute log-odds of empirical topic accuracy
          (``logit(topic_accuracy)``), not offsets relative to the global mean.
        * Next-answer probability is ``sigmoid(theta - beta)``.
        * Topic mastery percentage is ``sigmoid(theta) * 100``.
    """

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
        self.student_ratings[user_id][skill_id] = float(np.clip(rating, -6.0, 6.0))

    def initialize_student_profile(self, user_id: str, base_rating: float) -> None:
        """Initialize all known topics for ``user_id`` at an absolute ``base_rating``."""
        clamped = float(np.clip(base_rating, -6.0, 6.0))
        self.student_ratings[user_id] = {
            skill_id: clamped for skill_id in self.topic_items.keys()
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
        self.global_prior_theta = float(np.clip(_prob_to_logit(self.global_accuracy), -6.0, 6.0))

        topic_means = train_df.groupby("skill_id")["correct"].mean()
        self.topic_accuracy = {str(k): float(v) for k, v in topic_means.items()}
        # Store absolute topic priors (logit of topic accuracy) so priors,
        # predictions (theta - beta), and mastery (sigmoid(theta)) share one scale.
        self.topic_prior_theta = {
            str(k): float(np.clip(_prob_to_logit(float(v)), -6.0, 6.0))
            for k, v in topic_means.items()
        }

        self.student_ratings.clear()
        self.item_difficulties.clear()
        self.item_skills.clear()
        self.topic_items.clear()

        has_diff_prior = "item_difficulty_prior" in train_df.columns
        for row in train_df.itertuples(index=False):
            problem_id = str(row.problem_id)
            if has_diff_prior and problem_id not in self.item_difficulties:
                raw_prior = getattr(row, "item_difficulty_prior", float("nan"))
                if raw_prior is not None and not np.isnan(float(raw_prior)):
                    self.item_difficulties[problem_id] = float(np.clip(float(raw_prior), -6.0, 6.0))
            self.update(
                user_id=str(row.user_id),
                problem_id=problem_id,
                skill_id=str(row.skill_id),
                correct=int(row.correct),
            )

        return self

    def evaluate(self, test_df: pd.DataFrame, n_bins: int = 10) -> dict[str, object]:
        """Evaluate cold-start and sequential adaptation on held-out learners.

        Both Multi-Skill Elo KT and the Adaptive Topic Baseline start from the
        training-set topic prior and update sequentially after each observed
        response from the same held-out learner sequence.
        """
        if test_df.empty:
            return {
                "metrics_table": pd.DataFrame(),
                "stage_metrics_table": pd.DataFrame(),
                "eval_status": "No held-out test interactions are available (at least 2 learners are required for a student-level split).",
                "y_true": np.array([], dtype=int),
                "y_prob_elo": np.array([], dtype=float),
                "y_prob_baseline": np.array([], dtype=float),
                "elo_cal_true": np.array([], dtype=float),
                "elo_cal_pred": np.array([], dtype=float),
                "base_cal_true": np.array([], dtype=float),
                "base_cal_pred": np.array([], dtype=float),
            }

        if test_df["correct"].nunique() < 2:
            return {
                "metrics_table": pd.DataFrame(),
                "stage_metrics_table": pd.DataFrame(),
                "eval_status": "Held-out test interactions have no outcome variation (all 0s or all 1s), so ROC-AUC and calibration metrics cannot be computed.",
                "y_true": np.array([], dtype=int),
                "y_prob_elo": np.array([], dtype=float),
                "y_prob_baseline": np.array([], dtype=float),
                "elo_cal_true": np.array([], dtype=float),
                "elo_cal_pred": np.array([], dtype=float),
                "base_cal_true": np.array([], dtype=float),
                "base_cal_pred": np.array([], dtype=float),
            }

        sim_student_ratings: dict[str, dict[str, float]] = {}
        # Adaptive baseline tracks (correct_count, attempt_count) per (user_id, skill_id)
        # smoothed with a Beta prior centered on the training topic accuracy.
        prior_weight = 2.0
        sim_base_counts: dict[str, dict[str, list[float]]] = {}
        user_attempt_counts: dict[str, int] = defaultdict(int)

        y_true: list[int] = []
        y_prob_elo: list[float] = []
        y_prob_base: list[float] = []
        y_prob_static_base: list[float] = []
        attempt_indices: list[int] = []

        for row in test_df.itertuples(index=False):
            user_id = str(row.user_id)
            problem_id = str(row.problem_id)
            skill_id = str(row.skill_id)
            correct = int(row.correct)

            user_attempt_counts[user_id] += 1
            attempt_indices.append(user_attempt_counts[user_id])

            if user_id not in sim_student_ratings:
                sim_student_ratings[user_id] = {}
                sim_base_counts[user_id] = {}

            theta = sim_student_ratings[user_id].get(skill_id, self._get_prior_theta(skill_id))
            beta = self.get_item_difficulty(problem_id)
            pred_elo = _sigmoid(theta - beta)

            static_prior = self.topic_accuracy.get(skill_id, self.global_accuracy)
            if skill_id not in sim_base_counts[user_id]:
                sim_base_counts[user_id][skill_id] = [0.0, 0.0]
            n_corr, n_att = sim_base_counts[user_id][skill_id]
            pred_base = (static_prior * prior_weight + n_corr) / (prior_weight + n_att)

            y_true.append(correct)
            y_prob_elo.append(pred_elo)
            y_prob_base.append(pred_base)
            y_prob_static_base.append(static_prior)

            # Update both models from the exact same observed response.
            error = float(correct) - pred_elo
            sim_student_ratings[user_id][skill_id] = float(
                np.clip(theta + self.k_student * error, -6.0, 6.0)
            )
            sim_base_counts[user_id][skill_id][0] += float(correct)
            sim_base_counts[user_id][skill_id][1] += 1.0

        y_true_arr = np.asarray(y_true, dtype=int)
        y_elo_arr = np.asarray(y_prob_elo, dtype=float)
        y_base_arr = np.asarray(y_prob_base, dtype=float)
        y_static_arr = np.asarray(y_prob_static_base, dtype=float)
        attempt_arr = np.asarray(attempt_indices, dtype=int)

        def _compute_scores(y_t: np.ndarray, probs: np.ndarray) -> tuple[float, float, float]:
            auc = (
                float(roc_auc_score(y_t, probs))
                if len(np.unique(y_t)) > 1
                else float("nan")
            )
            acc = float(accuracy_score(y_t, (probs >= 0.5).astype(int)))
            brier = float(brier_score_loss(y_t, probs))
            return auc, acc, brier

        static_auc, static_acc, static_brier = _compute_scores(y_true_arr, y_static_arr)
        base_auc, base_acc, base_brier = _compute_scores(y_true_arr, y_base_arr)
        elo_auc, elo_acc, elo_brier = _compute_scores(y_true_arr, y_elo_arr)

        metrics_table = pd.DataFrame(
            [
                {
                    "Model": "Static Topic Baseline",
                    "ROC-AUC": round(static_auc, 4),
                    "Accuracy": round(static_acc, 4),
                    "Brier Score": round(static_brier, 4),
                },
                {
                    "Model": "Adaptive Topic Baseline",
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

        attempt_ranges: list[tuple[str, np.ndarray]] = [
            ("Attempt 1 (Cold-Start)", attempt_arr == 1),
            ("Attempts 2–5", (attempt_arr >= 2) & (attempt_arr <= 5)),
            ("Attempts 6–15", (attempt_arr >= 6) & (attempt_arr <= 15)),
            ("Attempts 16+", attempt_arr >= 16),
        ]
        stage_rows: list[dict[str, object]] = []
        for label, mask in attempt_ranges:
            n_rows = int(mask.sum())
            if n_rows == 0:
                continue
            y_slice = y_true_arr[mask]
            for model_name, probs in (
                ("Adaptive Topic Baseline", y_base_arr[mask]),
                ("Multi-Skill Elo KT", y_elo_arr[mask]),
            ):
                s_auc, s_acc, s_brier = _compute_scores(y_slice, probs)
                stage_rows.append(
                    {
                        "Attempt Range": label,
                        "Interactions": n_rows,
                        "Model": model_name,
                        "ROC-AUC": f"{s_auc:.4f}" if not np.isnan(s_auc) else "N/A (single class)",
                        "Accuracy": f"{s_acc:.4f}",
                        "Brier Score": f"{s_brier:.4f}",
                    }
                )
        stage_metrics_table = pd.DataFrame(stage_rows)

        elo_cal_true, elo_cal_pred = calibration_curve(
            y_true_arr, y_elo_arr, n_bins=n_bins, strategy="uniform"
        )
        base_cal_true, base_cal_pred = calibration_curve(
            y_true_arr, y_base_arr, n_bins=n_bins, strategy="uniform"
        )

        return {
            "metrics_table": metrics_table,
            "stage_metrics_table": stage_metrics_table,
            "eval_status": "",
            "y_true": y_true_arr,
            "y_prob_elo": y_elo_arr,
            "y_prob_baseline": y_base_arr,
            "elo_cal_true": elo_cal_true,
            "elo_cal_pred": elo_cal_pred,
            "base_cal_true": base_cal_true,
            "base_cal_pred": base_cal_pred,
        }
