# ApexEye

A small adaptive-practice demo for hackathon problem statement #17. ApexEye uses topic-level Elo knowledge tracing to estimate a learner's current performance and recommend an unattempted item whose predicted success probability is closest to 72%.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

Without an uploaded file, the app uses generated demo interactions. This is useful for exploring the interface, but it is not evidence of real-world learning gains.

## Deploy on Streamlit Community Cloud

1. Push this project to a GitHub repository.
2. In Streamlit Community Cloud, create an app from that repository.
3. Set the app file to `src/app.py` and use the repository root as the working directory.
4. Deploy. Dependencies are listed in `requirements.txt`; no API key or secrets are required.

For reproducible evaluation, commit a small, licensed dataset subset under a project data directory or upload a CSV in the app. Do not commit private student data. The hosted uploader is session-scoped and uploaded data is used in memory.

## Interaction CSV format

Required columns:

| Column | Meaning |
| --- | --- |
| `user_id` | Learner identifier |
| `problem_id` | Stable question/item identifier |
| `skill_id` | Topic or skill label |
| `correct` | 0/1 outcome (values at least 0.5 count as correct) |

Optional `question_text` shows a prompt preview for a recommended item. Input order is used as the learner's sequence when there is no `order_id` or `timestamp`; if either exists, rows are sorted by it within learner. ASSISTments exports often need column-name mapping before upload. EdNet KT1 raw files need preprocessing into the required columns, including a reliable correctness field.

The loader caps data at 75,000 rows to keep the hosted demo responsive. The evaluation uses an 80/20 student-level split and compares Elo with a topic-accuracy baseline. Metrics are predictive checks, not causal evidence that the recommender improves learning.

## What the demo shows

- Fast, struggling, and new learner presets
- Next-item recommendation with predicted success and an explanation
- Estimated topic mastery and session interaction history
- Session learning curves for estimated mastery and predicted success/outcome
- Held-out evaluation with ROC-AUC, accuracy, Brier score, and calibration curves

The simulator's answer buttons inject correct/incorrect outcomes; they do not grade the displayed prompt. A CSV with only item IDs will not contain question content. The displayed mastery score is an Elo-derived estimate, not a validated probability that a learner has mastered a topic.
