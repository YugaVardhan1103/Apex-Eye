"""Multi-Skill Elo knowledge tracing engine and held-out evaluation."""

from __future__ import annotations

from collections import defaultdict
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score


def _sigmoid(x: float) -> float:
    clipped = float(np.clip(x, -20.0, 20.0))
    return float(1.0 / (1.0 + np.exp(-clipped)))


def _prob_to_logit(p: float) -> float:
    p_clipped = float(np.clip(p, 0.02, 0.98))
    return float(np.log(p_clipped / (1.0 - p_clipped)))


def _compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
    """Compute weighted Expected Calibration Error (ECE) over uniform [0, 1] bins."""
    if len(y_true) == 0:
        return float("nan")
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n_total = float(len(y_true))
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (y_prob >= lo) & (y_prob <= hi)
        else:
            mask = (y_prob >= lo) & (y_prob < hi)
        count = int(mask.sum())
        if count > 0:
            acc = float(y_true[mask].mean())
            conf = float(y_prob[mask].mean())
            ece += (count / n_total) * abs(acc - conf)
    return float(ece)


class SimpleBKT:
    """Standard 4-parameter Bayesian Knowledge Tracing baseline per topic."""

    def __init__(
        self,
        p_learn: float = 0.12,
        p_guess: float = 0.20,
        p_slip: float = 0.12,
    ) -> None:
        self.p_learn = float(p_learn)
        self.p_guess = float(p_guess)
        self.p_slip = float(p_slip)

    def predict_proba(self, p_mastery: float) -> float:
        p_m = float(np.clip(p_mastery, 0.01, 0.99))
        return float(p_m * (1.0 - self.p_slip) + (1.0 - p_m) * self.p_guess)

    def update(self, p_mastery: float, correct: int) -> float:
        p_m = float(np.clip(p_mastery, 0.01, 0.99))
        if correct == 1:
            num = p_m * (1.0 - self.p_slip)
            den = num + (1.0 - p_m) * self.p_guess
        else:
            num = p_m * self.p_slip
            den = num + (1.0 - p_m) * (1.0 - self.p_guess)
        posterior = num / den if den > 1e-12 else p_m
        next_mastery = posterior + (1.0 - posterior) * self.p_learn
        return float(np.clip(next_mastery, 0.01, 0.99))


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

    def update(self, user_id: str, problem_id: str, skill_id: str, correct: float | int) -> float:
        """Update learner topic rating and item difficulty from binary or partial-credit score in [0, 1]."""
        if problem_id not in self.item_skills:
            self.item_skills[problem_id] = skill_id
            if problem_id not in self.topic_items[skill_id]:
                self.topic_items[skill_id].append(problem_id)

        score = float(np.clip(float(correct), 0.0, 1.0))
        theta = self.get_student_rating(user_id, skill_id)
        beta = self.get_item_difficulty(problem_id)
        pred = _sigmoid(theta - beta)
        error = score - pred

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
                "topic_metrics_table": pd.DataFrame(),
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
                "topic_metrics_table": pd.DataFrame(),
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
        bkt = SimpleBKT()
        sim_bkt_state: dict[str, dict[str, float]] = {}
        topic_attempt_counts: dict[tuple[str, str], int] = defaultdict(int)

        y_true: list[int] = []
        y_prob_elo: list[float] = []
        y_prob_item_base: list[float] = []
        y_prob_bkt: list[float] = []
        y_prob_base: list[float] = []
        y_prob_static_base: list[float] = []
        topic_attempt_indices: list[int] = []
        row_skills: list[str] = []

        for row in test_df.itertuples(index=False):
            user_id = str(row.user_id)
            problem_id = str(row.problem_id)
            skill_id = str(row.skill_id)
            correct = int(row.correct)

            topic_attempt_counts[(user_id, skill_id)] += 1
            topic_attempt_indices.append(topic_attempt_counts[(user_id, skill_id)])
            row_skills.append(skill_id)

            if user_id not in sim_student_ratings:
                sim_student_ratings[user_id] = {}
                sim_base_counts[user_id] = {}
                sim_bkt_state[user_id] = {}

            prior_theta = self._get_prior_theta(skill_id)
            theta = sim_student_ratings[user_id].get(skill_id, prior_theta)
            beta = self.get_item_difficulty(problem_id)
            pred_elo = _sigmoid(theta - beta)
            pred_item_base = _sigmoid(prior_theta - beta)

            static_prior = self.topic_accuracy.get(skill_id, self.global_accuracy)
            if skill_id not in sim_base_counts[user_id]:
                sim_base_counts[user_id][skill_id] = [0.0, 0.0]
            n_corr, n_att = sim_base_counts[user_id][skill_id]
            pred_base = (static_prior * prior_weight + n_corr) / (prior_weight + n_att)

            p_mastery_bkt = sim_bkt_state[user_id].get(skill_id, float(np.clip(static_prior, 0.05, 0.95)))
            pred_bkt = bkt.predict_proba(p_mastery_bkt)

            y_true.append(correct)
            y_prob_elo.append(pred_elo)
            y_prob_item_base.append(pred_item_base)
            y_prob_bkt.append(pred_bkt)
            y_prob_base.append(pred_base)
            y_prob_static_base.append(static_prior)

            # Update all sequential models from the exact same observed response.
            error = float(correct) - pred_elo
            sim_student_ratings[user_id][skill_id] = float(
                np.clip(theta + self.k_student * error, -6.0, 6.0)
            )
            sim_base_counts[user_id][skill_id][0] += float(correct)
            sim_base_counts[user_id][skill_id][1] += 1.0
            sim_bkt_state[user_id][skill_id] = bkt.update(p_mastery_bkt, correct)

        y_true_arr = np.asarray(y_true, dtype=int)
        y_elo_arr = np.asarray(y_prob_elo, dtype=float)
        y_item_arr = np.asarray(y_prob_item_base, dtype=float)
        y_bkt_arr = np.asarray(y_prob_bkt, dtype=float)
        y_base_arr = np.asarray(y_prob_base, dtype=float)
        y_static_arr = np.asarray(y_prob_static_base, dtype=float)
        attempt_arr = np.asarray(topic_attempt_indices, dtype=int)
        skills_arr = np.asarray(row_skills, dtype=object)

        def _compute_scores(y_t: np.ndarray, probs: np.ndarray) -> tuple[float, float, float, float, float]:
            auc = (
                float(roc_auc_score(y_t, probs))
                if len(np.unique(y_t)) > 1
                else float("nan")
            )
            acc = float(accuracy_score(y_t, (probs >= 0.5).astype(int)))
            brier = float(brier_score_loss(y_t, probs))
            ece = _compute_ece(y_t, probs, n_bins=n_bins)
            ll = float(log_loss(y_t, np.clip(probs, 1e-6, 1.0 - 1e-6), labels=[0, 1]))
            return auc, acc, brier, ece, ll

        static_auc, static_acc, static_brier, static_ece, static_ll = _compute_scores(y_true_arr, y_static_arr)
        base_auc, base_acc, base_brier, base_ece, base_ll = _compute_scores(y_true_arr, y_base_arr)
        item_auc, item_acc, item_brier, item_ece, item_ll = _compute_scores(y_true_arr, y_item_arr)
        bkt_auc, bkt_acc, bkt_brier, bkt_ece, bkt_ll = _compute_scores(y_true_arr, y_bkt_arr)
        elo_auc, elo_acc, elo_brier, elo_ece, elo_ll = _compute_scores(y_true_arr, y_elo_arr)

        metrics_table = pd.DataFrame(
            [
                {
                    "Model": "Static Topic Baseline",
                    "ROC-AUC": round(static_auc, 4),
                    "Accuracy": round(static_acc, 4),
                    "Brier Score": round(static_brier, 4),
                    "ECE": round(static_ece, 4),
                    "Log-Loss": round(static_ll, 4),
                },
                {
                    "Model": "Adaptive Topic Baseline",
                    "ROC-AUC": round(base_auc, 4),
                    "Accuracy": round(base_acc, 4),
                    "Brier Score": round(base_brier, 4),
                    "ECE": round(base_ece, 4),
                    "Log-Loss": round(base_ll, 4),
                },
                {
                    "Model": "Item-Difficulty Baseline",
                    "ROC-AUC": round(item_auc, 4),
                    "Accuracy": round(item_acc, 4),
                    "Brier Score": round(item_brier, 4),
                    "ECE": round(item_ece, 4),
                    "Log-Loss": round(item_ll, 4),
                },
                {
                    "Model": "BKT Baseline",
                    "ROC-AUC": round(bkt_auc, 4),
                    "Accuracy": round(bkt_acc, 4),
                    "Brier Score": round(bkt_brier, 4),
                    "ECE": round(bkt_ece, 4),
                    "Log-Loss": round(bkt_ll, 4),
                },
                {
                    "Model": "Multi-Skill Elo KT",
                    "ROC-AUC": round(elo_auc, 4),
                    "Accuracy": round(elo_acc, 4),
                    "Brier Score": round(elo_brier, 4),
                    "ECE": round(elo_ece, 4),
                    "Log-Loss": round(elo_ll, 4),
                },
            ]
        )

        attempt_ranges: list[tuple[str, np.ndarray]] = [
            ("Topic Attempt 1 (Cold-Start)", attempt_arr == 1),
            ("Topic Attempts 2–3", (attempt_arr >= 2) & (attempt_arr <= 3)),
            ("Topic Attempts 4–6", (attempt_arr >= 4) & (attempt_arr <= 6)),
            ("Topic Attempts 7+", attempt_arr >= 7),
        ]
        stage_rows: list[dict[str, object]] = []
        for label, mask in attempt_ranges:
            n_rows = int(mask.sum())
            if n_rows == 0:
                continue
            y_slice = y_true_arr[mask]
            for model_name, probs in (
                ("Adaptive Topic Baseline", y_base_arr[mask]),
                ("Item-Difficulty Baseline", y_item_arr[mask]),
                ("BKT Baseline", y_bkt_arr[mask]),
                ("Multi-Skill Elo KT", y_elo_arr[mask]),
            ):
                s_auc, s_acc, s_brier, s_ece, _ = _compute_scores(y_slice, probs)
                stage_rows.append(
                    {
                        "Within-Topic Attempt Range": label,
                        "Interactions": n_rows,
                        "Model": model_name,
                        "ROC-AUC": f"{s_auc:.4f}" if not np.isnan(s_auc) else "N/A (single class)",
                        "Accuracy": f"{s_acc:.4f}",
                        "Brier Score": f"{s_brier:.4f}",
                        "ECE": f"{s_ece:.4f}",
                    }
                )
        stage_metrics_table = pd.DataFrame(stage_rows)

        topic_rows: list[dict[str, object]] = []
        for topic_name in sorted(set(row_skills)):
            t_mask = skills_arr == topic_name
            n_t = int(t_mask.sum())
            if n_t == 0:
                continue
            y_t_slice = y_true_arr[t_mask]
            for model_name, probs in (
                ("Adaptive Topic Baseline", y_base_arr[t_mask]),
                ("Item-Difficulty Baseline", y_item_arr[t_mask]),
                ("BKT Baseline", y_bkt_arr[t_mask]),
                ("Multi-Skill Elo KT", y_elo_arr[t_mask]),
            ):
                t_auc, t_acc, t_brier, t_ece, _ = _compute_scores(y_t_slice, probs)
                topic_rows.append(
                    {
                        "Topic": topic_name,
                        "Interactions": n_t,
                        "Model": model_name,
                        "ROC-AUC": f"{t_auc:.4f}" if not np.isnan(t_auc) else "N/A (single class)",
                        "Accuracy": f"{t_acc:.4f}",
                        "Brier Score": f"{t_brier:.4f}",
                        "ECE": f"{t_ece:.4f}",
                    }
                )
        topic_metrics_table = pd.DataFrame(topic_rows)

        elo_cal_true, elo_cal_pred = calibration_curve(
            y_true_arr, y_elo_arr, n_bins=n_bins, strategy="uniform"
        )
        bkt_cal_true, bkt_cal_pred = calibration_curve(
            y_true_arr, y_bkt_arr, n_bins=n_bins, strategy="uniform"
        )
        base_cal_true, base_cal_pred = calibration_curve(
            y_true_arr, y_base_arr, n_bins=n_bins, strategy="uniform"
        )

        return {
            "metrics_table": metrics_table,
            "stage_metrics_table": stage_metrics_table,
            "topic_metrics_table": topic_metrics_table,
            "eval_status": "",
            "y_true": y_true_arr,
            "y_prob_elo": y_elo_arr,
            "y_prob_bkt": y_bkt_arr,
            "y_prob_baseline": y_base_arr,
            "elo_cal_true": elo_cal_true,
            "elo_cal_pred": elo_cal_pred,
            "bkt_cal_true": bkt_cal_true,
            "bkt_cal_pred": bkt_cal_pred,
            "base_cal_true": base_cal_true,
            "base_cal_pred": base_cal_pred,
        }
