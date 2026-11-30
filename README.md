# ApexEye

## Overview

**ApexEye** (`apexeye`) is an Illuminati-inspired Adaptive Mastery & Next-Question Recommender built for personalized learning. It models student mastery across multiple skills using **Multi-Skill Elo** knowledge tracing and recommends the next question that targets a **~70–75% predicted success probability** (the Zone of Proximal Development).

## Project Structure

```text
apexeye/
├── .gitignore
├── README.md
├── requirements.txt
└── src/
    ├── __init__.py
    ├── data_loader.py
    ├── model.py
    ├── recommender.py
    └── app.py
```

## Local Setup & Run

```bash
git clone https://github.com/<your-username>/apexeye.git
cd apexeye
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
streamlit run src/app.py
```

On Windows PowerShell:

```powershell
git clone https://github.com/<your-username>/apexeye.git
cd apexeye
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
streamlit run src/app.py
```

## Supported Datasets

- **ASSISTments 2009–2010** (`data/assistments_2009_2010.csv`)
- **EdNet KT1** (`data/ednet_kt1.csv` or user interaction CSVs)
- **Built-in Synthetic Fallback** (generated automatically when no external dataset is provided)

## Evaluation Metrics

Model predictions are evaluated on chronological or held-out student interactions using:

- **ROC-AUC**
- **Accuracy**
- **Brier Score**
- **Calibration Curve** (predicted probability vs. observed accuracy across probability bins)
