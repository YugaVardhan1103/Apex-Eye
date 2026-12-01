"""Command-line evaluation entry point for ApexEye held-out sequence scoring."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd

from src.data_loader import load_interactions, split_by_student
from src.model import MultiSkillElo


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Multi-Skill Elo KT on held-out student sequences.")
    parser.add_argument("--csv", type=Path, default=None, help="Single interaction CSV (split 80/20 by student).")
    parser.add_argument("--train", type=Path, default=None, help="Training interaction CSV.")
    parser.add_argument("--test", type=Path, default=None, help="Held-out test interaction CSV.")
    parser.add_argument("--test-size", type=float, default=0.2, help="Student test split fraction (default 0.2).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for student split (default 42).")
    parser.add_argument("--predictions-out", type=Path, default=None, help="Optional output CSV for predictions.")
    args = parser.parse_args()

    if args.train is not None and args.test is not None:
        train_df = load_interactions(args.train)
        test_df = load_interactions(args.test)
    else:
        df = load_interactions(args.csv)
        train_df, test_df = split_by_student(df, test_size=args.test_size, seed=args.seed)

    model = MultiSkillElo(k_student=0.40, k_item=0.15).fit(train_df)
    res = model.evaluate(test_df, n_bins=10)

    metrics_df = res.get("metrics_table")
    if not isinstance(metrics_df, pd.DataFrame) or metrics_df.empty:
        print(res.get("eval_status") or "No held-out metrics available.")
        return

    print("=== Overall Held-Out Predictive Performance ===")
    print(metrics_df.to_string(index=False))

    stage_df = res.get("stage_metrics_table")
    if isinstance(stage_df, pd.DataFrame) and not stage_df.empty:
        print("\n=== Within-Topic Attempt Range ===")
        print(stage_df.to_string(index=False))

    topic_df = res.get("topic_metrics_table")
    if isinstance(topic_df, pd.DataFrame) and not topic_df.empty:
        print("\n=== Per-Topic Held-Out Performance ===")
        print(topic_df.to_string(index=False))

    if args.predictions_out is not None:
        out_df = pd.DataFrame(
            {
                "y_true": res["y_true"],
                "y_prob_elo": res["y_prob_elo"],
                "y_prob_bkt": res["y_prob_bkt"],
                "y_prob_baseline": res["y_prob_baseline"],
            }
        )
        out_df.to_csv(args.predictions_out, index=False)
        print(f"\nSaved {len(out_df)} predictions to {args.predictions_out}")


if __name__ == "__main__":
    main()
