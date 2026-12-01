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

## Supported uploads & limitations

The sidebar uploader accepts:
- **Interaction CSV (`.csv`)** with `user_id` (or `student_id`), `problem_id` (or `question_id`), `skill_id` (or `skill_name` / `tags`), and `correct` — used to train and evaluate the Multi-Skill Elo model.
- **General CSV (`.csv`)** without interaction columns — previewed as a read-only table while the built-in demo model remains active.
- **PDF (`.pdf`)** — extracts text page by page (`Page N`) for both **Document preview** and **Document Practice**. Scanned/image-only PDFs without embedded text require external OCR before questions can be detected; encrypted PDFs cannot be read.
- **Word (`.docx`)** — extracts paragraph text (`Paragraph N`) for preview and question detection.
- **PowerPoint (`.pptx`)** — extracts slide text (`Slide N`) for preview and question detection.
- **Legacy Office (`.doc`, `.ppt`)** — accepted as uploads with a notice explaining that they must be converted to `.docx` or `.pptx` before text can be extracted.

### Document-to-Practice limitations
- **Local heuristic parsing (no external API key):** Question detection, topic tagging, and difficulty estimates (`foundational`, `medium-difficulty`, `hard`) are computed locally from document content and structure. Difficulty values are heuristic estimates, not observed student performance, and can be edited before practice.
- **Honest answer checking:** Objective multiple-choice and true/false items are auto-checked only when an explicit answer key is present in the document (or added by the user). Open-ended or unkeyed questions use learner self-marking (`Self-mark: Correct` / `Self-mark: Incorrect`) rather than unreliable free-text grading.
- **Separate from validation:** Document practice updates a session-local learner estimate and is kept separate from held-out student validation metrics; it is not evidence of validated learning gains.

## Interaction CSV format

Required roles (any of the listed column names are accepted):

| Role | Accepted Columns | Meaning |
| --- | --- | --- |
| Learner ID | `user_id` or `student_id` | Learner identifier (required for student-level split) |
| Item ID | `problem_id` or `question_id` | Stable question/item identifier |
| Skill / Topic | `skill_id`, `topic`, `skill_name`, or `tags` | Topic or skill label |
| Outcome | `correct` | 0/1 outcome (values at least 0.5 count as correct) |

Optional columns:
- `timestamp` or `order_id`: sorts each learner's sequence chronologically.
- `question_difficulty`: if provided on a 400-point Elo scale (e.g., `700–1450`), converted to the model's absolute logit scale via `(difficulty - 1000) / (400 / ln(10))` and clamped to `[-6.0, 6.0]` to seed item difficulty priors (values already within `[-6.0, 6.0]` are kept on the logit scale).
- `question_text`: shows a prompt preview for a recommended item (not graded).
- `learner_profile`, `response_time_sec`: preserved as optional metadata only; never used as prediction inputs in held-out evaluation to avoid label leakage.

If a local `data/student_interactions.csv` file is present, ApexEye loads it by default (note that `data/*.csv` is gitignored so private learner data is never committed; on hosted deployments without it, upload your CSV via the sidebar or explore the built-in generated demo). CSVs without `question_text` display question IDs and explicitly note that prompts are not included.

The loader caps data at 75,000 rows to keep the hosted demo responsive. Evaluation uses an 80/20 student-level split and steps sequentially through each held-out learner's interactions, comparing Multi-Skill Elo KT against both a Static Topic Baseline and an Adaptive Topic Baseline that updates from the same observed responses. Results are broken down overall and by attempt range (`Attempt 1` cold-start through `Attempts 16+`) to separate initial prior accuracy from sequence adaptation. All metrics (ROC-AUC, accuracy, Brier score, and calibration curves) measure next-answer prediction and probability calibration, not causal learning gains.

## What the demo shows

- **Role-based accounts (`Demo Student` vs. restricted `Teacher Access`):** One-click `Demo Student` sign-in (`student_demo`/`student123`) or student self-registration backed by **demo-only** local SQLite (`data/apexeye.db`). Public teacher credentials are not shipped; Teacher Dashboard access requires configuring `TEACHER_ACCESS_CODE` in `st.secrets` or `APEXEYE_TEACHER_CODE` as an environment variable. Do not store real student PII in local SQLite without managed durable storage and an explicit data-retention policy.
- **Real question bank & objective answer checking:** `data/questions_bank.csv` contains 150 original items across the 5 canonical topics with prompts, choices, and verified answer keys so students can submit actual answers (while keeping demo simulation controls and subjective self-marking/teacher review for open-ended items).
- **Fast, average, and struggling learner presets** (matching Hard, Medium, and Easy target items) + **Smart Study Mode** (auto-selects the learner's weakest topic).
- **Document Practice (Separate Practice Mode):** Uploaded PDF, DOCX, and PPTX files run in an isolated session-local practice mode separate from the interaction-trained model and held-out validation metrics.
- **Held-out predictive evaluation:** Uses fixed Elo (`k_student=0.40, k_item=0.15`) and BKT (`p_learn=0.12, p_guess=0.20, p_slip=0.12`) parameters on an 80/20 student-level split, reporting overall, within-topic attempt-range, and per-topic ROC-AUC, accuracy, Brier score, **ECE**, **Log-Loss**, and calibration curves. All metrics measure predictive fit and calibration, not causal learning gains.

## Running tests

```bash
python -m pytest -v
```

The simulator's answer buttons inject simulated correct/incorrect outcomes; the app does not grade question text (even when `question_text` is provided, it is displayed for context only since no answer key is included). The displayed **estimated mastery** is a model-generated Elo estimate, not a measured learning outcome or a validated probability that a learner has mastered a topic.
