# Predictive Maintenance & Failure Analytics System

## Project objective

Build a predictive maintenance system that uses machine sensor readings to
predict the likelihood of machine failure and to support failure analytics.
The system will grow iteratively; machine learning and PostgreSQL components
are planned for future milestones and are **not** implemented yet.

## Dataset

**AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning
Repository:

<https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset>

The raw file must be stored, unmodified, at `data/raw/ai4i2020.csv`.

## Current development milestone (v0.1)

This milestone covers project setup and the initial ETL pipeline only:

- Load the raw AI4I 2020 CSV.
- Validate columns, data types, missing values, and duplicate records.
- Drop rows with missing values (complete-case filtering, no imputation)
  and exact duplicate rows (keeping the first occurrence).
- Remove the `UDI` and `Product ID` identifiers.
- Remove the `TWF`, `HDF`, `PWF`, `OSF`, and `RNF` failure-mode indicators
  because they leak information about the target.
- Keep `Type` and the numerical sensor measurements as features, with
  `Machine failure` as the target.
- Save the cleaned dataset to `data/processed/machine_data_clean.csv`.

The following are intentionally **not** part of this milestone: feature
scaling, encoding, train/test splitting, model training, and PostgreSQL
integration.

## Environment setup

From the project root, create and activate the virtual environment, then
install dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux, activate with:

```bash
source .venv/bin/activate
```

## Dataset acquisition

Download the AI4I 2020 dataset from the UCI link above and place the file at:

```text
data/raw/ai4i2020.csv
```

The ETL script does not modify the raw file.

## Run the ETL pipeline

From the project root, with the virtual environment active:

```powershell
python -m scripts.etl
```

The script logs dataset dimensions, columns and types, the first five
records, data-quality checks, and transformation details. The cleaned output
is written to:

```text
data/processed/machine_data_clean.csv
```

## Project structure

```text
.
├── data/
│   ├── raw/                     # original dataset (not tracked)
│   └── processed/               # ETL output
├── scripts/
│   └── etl.py                   # extract, transform, load pipeline
├── visualizations/
│   ├── eda/                     # reserved for future EDA plots
│   ├── model_evaluation/        # reserved for future evaluation plots
│   └── database_analytics/      # reserved for future database analytics
├── outputs/                     # generated reports (not tracked)
├── models/                      # generated model files (not tracked)
├── main.py                      # future application entry point
├── requirements.txt
├── .gitignore
├── .env.example
└── README.md
```
