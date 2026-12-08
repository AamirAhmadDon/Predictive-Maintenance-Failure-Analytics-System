# Predictive Maintenance & Failure Analytics System

## Project objective

Build a predictive maintenance system that uses machine sensor readings to
estimate the likelihood of machine failure and to support failure analytics.
The project is developed in milestones. The current milestone delivers a
complete ETL pipeline and an exploratory data analysis (EDA) module.
Machine learning and PostgreSQL integration are **not** implemented yet.

## Dataset

**AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning
Repository:

<https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset>

The raw file is stored unmodified at:

```text
data/raw/ai4i2020.csv
```

The raw dataset contains 10,000 records and 14 columns. The ETL pipeline only
reads this file; it never writes to or modifies it.

## Current milestone

This milestone covers:

- A modular ETL pipeline with extraction, validation, cleaning, feature
  selection, loading, logging, and a plain-text quality report.
- A separate EDA module that produces twelve high-resolution visualizations.
- Explicit class-imbalance reporting.
- Focused automated tests using temporary data.

Not part of this milestone:

- One-hot encoding, scaling, normalization, train/test splitting, or model
  training.
- SMOTE, undersampling, oversampling, or any other class balancing.
- PostgreSQL, dashboards, or the final `main.py` orchestrator.

## Project structure

```text
Predictive Maintenance & Failure Analytics System/
|
├── data/
│   ├── raw/
│   │   └── ai4i2020.csv                 # original dataset (read-only input)
│   └── processed/
│       └── machine_data_clean.csv       # ETL output
|
├── scripts/
│   ├── etl.py                           # extract, transform, load pipeline
│   └── eda.py                           # exploratory data analysis
|
├── tests/
│   ├── test_etl.py                      # ETL validation/cleaning/output tests
│   └── test_eda.py                      # EDA loading/visualization tests
|
├── visualizations/
│   ├── eda/                             # generated EDA PNG files
│   ├── model_evaluation/                # reserved for a future milestone
│   └── database_analytics/              # reserved for a future milestone
|
├── outputs/
│   └── etl/
│       └── etl_quality_report.txt       # generated ETL quality report
|
├── models/                              # reserved for future model artifacts
├── main.py                              # placeholder, not an orchestrator yet
├── requirements.txt
├── README.md
├── .gitignore
└── .env.example
```

## Environment setup

From the project root, create and activate a virtual environment, then install
the dependencies:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS/Linux:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

### Dependencies

The current ETL/EDA milestone requires only:

- `pandas`
- `numpy`
- `matplotlib`
- `seaborn`

Machine-learning and PostgreSQL packages are intentionally omitted until they
are needed by their respective milestones.

## Commands

Run the ETL pipeline:

```powershell
python -m scripts.etl
```

Run the EDA module:

```powershell
python -m scripts.eda
```

Run the automated tests:

```powershell
python -m unittest discover -s tests -v
```

Both modules resolve default paths relative to the project root, so they work
when invoked from another working directory as long as the project is on the
Python path (for example, via `PYTHONPATH`). The recommended usage is from the
project root.

## ETL architecture

`scripts/etl.py` is organised around focused functions and exposes
`run_etl()` for programmatic use. The legacy `run_pipeline()` function remains
available as a backward-compatible wrapper, and `transform_data()` remains
callable for callers that only need a cleaned DataFrame.

### 1. Extraction

`extract_data()`:

- Resolves the source path with `pathlib`.
- Checks that the file exists and is readable.
- Reads the CSV with pandas.
- Handles missing files, permission errors, empty files, header-only files,
  malformed CSV data, invalid text encoding, and unreadable files with clear
  exceptions.
- Logs the dataset dimensions, column names, and data types.
- Does not print the full dataset or a large preview.

### 2. Structural and data validation

Validation runs **before** missing rows are dropped, so malformed values are
not hidden by complete-case filtering. Value checks are null-aware: missing
values are allowed at validation time and handled explicitly later.

`validate_data()` checks:

- All 14 expected columns exist.
- Required feature/target columns are not entirely empty.
- Unexpected extra columns are reported as warnings but do not fail the run.
- Numeric columns have numeric dtypes and contain only finite values.
- `Machine failure` contains only `0` and `1`.
- `Type` contains only `L`, `M`, and `H`.
- Numeric measurements are within sensible domain bounds:

  | Column | Accepted range |
  |---|---|
  | `Air temperature [K]` | 250 to 350 K |
  | `Process temperature [K]` | 250 to 400 K |
  | `Rotational speed [rpm]` | 1 to 10,000 rpm |
  | `Torque [Nm]` | 0 to 200 Nm |
  | `Tool wear [min]` | 0 to 10,000 min |

Invalid numeric tokens, invalid target values, invalid machine types, infinite
values, and out-of-range measurements cause a clear failure. Invalid values are
never silently coerced into valid ones.

### 3. Data cleaning

`clean_data()` performs the documented cleaning strategy and returns both the
cleaned DataFrame and a `CleaningStats` summary.

- **Missing values:** per-column counts are logged and written to the quality
  report. Complete-case filtering is applied only to columns required for the
  model output (`Type`, the five sensor measurements, and `Machine failure`).
  No imputation or synthetic values are used. Missing values in excluded
  identifier/failure-mode columns do not remove rows.
- **Safety threshold:** the pipeline aborts if missing-value removal would
  drop more than 5% of records.
- **Minority-class protection:** cleaning aborts if every failure record would
  be removed, or if missing-value handling would retain less than 80% of the
  failure class. Final retention below 95% is logged as a warning.
- **Duplicates:** exact duplicate rows (identical across all raw columns) are
  removed, keeping the first occurrence. The count is reported.
- **Raw data:** the original CSV is read-only and remains unchanged.

### 4. Feature selection and leakage prevention

The processed dataset contains exactly these seven columns:

```python
[
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
]
```

Excluded columns:

- Identifiers: `UDI`, `Product ID`.
- Failure-mode indicators: `TWF`, `HDF`, `PWF`, `OSF`, `RNF`.

The failure-mode columns can leak information about `Machine failure` and are
never included in the model feature set. `Machine failure` is preserved as the
target. No one-hot encoding, scaling, normalization, or train/test splitting is
performed in the ETL stage.

### 5. Loading

`load_data()` writes the processed CSV to:

```text
data/processed/machine_data_clean.csv
```

The output directory is created when needed. The processed file has 10,000
records and 7 columns for the current raw dataset.

### 6. ETL quality report

The pipeline writes a readable report to:

```text
outputs/etl/etl_quality_report.txt
```

The report includes:

- Raw and processed record counts.
- Removed records, split by missing-value removal and duplicates.
- Per-column missing-value counts.
- Duplicate count.
- Validation summary.
- Final feature columns and excluded leakage columns.
- Raw and processed target distributions.
- Target class percentages.
- Minority-to-majority ratio and class-imbalance notes.
- Observed measurement ranges.
- Processed data types.
- Output locations.

## EDA module

`scripts/eda.py` reads the processed dataset and writes visualizations to
`visualizations/eda/`. It uses Matplotlib with the non-interactive Agg backend
and Seaborn, so no plots are displayed during pipeline execution. Every figure
is saved at 200 DPI and closed afterwards.

Run it with:

```powershell
python -m scripts.eda
```

The module exposes `run_eda()`, which returns the list of generated paths and
can be called later from `main.py`.

### Generated visualizations

| # | File | Analysis |
|---|---|---|
| 1 | `01_failure_class_distribution.png` | Machine failure class counts and percentages |
| 2 | `02_machine_type_distribution.png` | Machine type distribution (L, M, H) |
| 3 | `03_air_temperature_distribution.png` | Air temperature distribution with mean and median |
| 4 | `04_process_temperature_distribution.png` | Process temperature distribution |
| 5 | `05_rotational_speed_distribution.png` | Rotational speed distribution |
| 6 | `06_torque_distribution.png` | Torque distribution |
| 7 | `07_tool_wear_distribution.png` | Tool wear distribution |
| 8 | `08_air_vs_process_temperature.png` | Air vs process temperature, colored by failure status |
| 9 | `09_torque_vs_rotational_speed.png` | Torque vs rotational speed, colored by failure status |
| 10 | `10_tool_wear_vs_failure.png` | Tool wear grouped by failure status |
| 11 | `11_feature_correlation_heatmap.png` | Pearson correlations for numeric features and target |
| 12 | `12_numeric_distributions_by_failure.png` | Numeric feature distributions grouped by failure status |

The visualizations are exploratory. Correlation and group differences do not
imply causation.

## Class imbalance findings

The current processed dataset has the following target distribution:

| Class | Records | Share |
|---|---:|---:|
| No machine failure (`0`) | 9,661 | 96.61% |
| Machine failure (`1`) | 339 | 3.39% |

- Minority-to-majority ratio: **0.0351**, or about **1 failure record per 28.50
  non-failure records**.
- This is a strongly imbalanced binary classification problem.
- No SMOTE, undersampling, oversampling, or other balancing is applied in the
  ETL or EDA stages. Any balancing decision must be made later using training
  data only, to avoid leakage into validation or test data.

## Output locations

| Output | Location |
|---|---|
| Processed dataset | `data/processed/machine_data_clean.csv` |
| ETL quality report | `outputs/etl/etl_quality_report.txt` |
| EDA visualizations | `visualizations/eda/*.png` |

Generated reports and model artifacts are ignored by git where configured in
`.gitignore`; EDA plots can be reviewed locally.

## Testing

The test suite uses temporary files and never modifies the raw dataset. It
covers:

- Missing, empty, and header-only CSV handling.
- Expected and unexpected columns.
- Invalid target values, invalid machine types, non-numeric tokens, and
  out-of-domain measurements.
- Null-aware validation.
- Missing-value removal and safety thresholds.
- Exact duplicate removal.
- Minority-class preservation.
- Exact feature/target selection and leakage exclusion.
- End-to-end ETL output and report generation.
- Raw-dataset preservation.
- Processed-data loading and generation of all twelve EDA PNG files.

Run with:

```powershell
python -m unittest discover -s tests -v
```

## Limitations and next steps

- The ETL stage does not impute missing values; complete-case filtering is the
  documented strategy. The current raw dataset has no missing values or exact
  duplicates, so no records are removed.
- The domain ranges are deliberately broad sanity checks, not a substitute for
  engineering review of sensor calibration.
- `Type` remains a categorical string column. Encoding is deferred to the
  machine-learning milestone.
- The next milestone should add train/test splitting, preprocessing pipelines,
  class-imbalance handling on training data only, model training, evaluation,
  and PostgreSQL persistence.
- `main.py` remains a placeholder and does not orchestrate the modules yet.
