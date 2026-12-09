# Predictive Maintenance & Failure Analytics System

## Project objective

Build a predictive maintenance system that uses machine sensor readings to
estimate the likelihood of machine failure and to support failure analytics.
The project is developed in milestones. The current milestone delivers a
complete ETL pipeline, an exploratory data analysis (EDA) module, and a
reproducible machine-learning stage. PostgreSQL integration and the final
`main.py` orchestrator are **not** implemented yet.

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
- A machine-learning module that validates the processed data, creates a
  stratified train/test split, trains four classifiers plus a Dummy baseline,
  compares candidates with stratified cross-validation, evaluates every model
  on a held-out test set, saves predictions and figures, and persists the
  selected pipeline with metadata.
- Explicit class-imbalance reporting and class-imbalance-aware training.
- Focused automated tests using temporary data.

Not part of this milestone:

- PostgreSQL, dashboards, or the final `main.py` orchestrator.
- SMOTE, undersampling, oversampling, or other resampling.
- Classification-threshold optimization; the documented default is `0.50`.
- Hyperparameter tuning; candidate configurations are fixed a priori.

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
│   ├── eda.py                           # exploratory data analysis
│   └── machine_learning.py              # training, evaluation, persistence
|
├── tests/
│   ├── test_etl.py                      # ETL validation/cleaning/output tests
│   ├── test_eda.py                      # EDA loading/visualization tests
│   └── test_machine_learning.py         # ML validation/model/artifact tests
|
├── visualizations/
│   ├── eda/                             # generated EDA PNG files
│   ├── model_evaluation/                # generated ML evaluation PNG files
│   └── database_analytics/              # reserved for a future milestone
|
├── outputs/
│   ├── etl/
│   │   └── etl_quality_report.txt       # generated ETL quality report
│   └── ml/                              # generated ML evaluation artifacts
|
├── models/                              # selected pipeline and metadata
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

The current ETL/EDA/ML milestone requires:

- `pandas`
- `numpy`
- `scikit-learn`
- `matplotlib`
- `seaborn`
- `joblib`

PostgreSQL packages are intentionally omitted until the database milestone.

## Commands

Run the ETL pipeline:

```powershell
python -m scripts.etl
```

Run the EDA module:

```powershell
python -m scripts.eda
```

Run the machine-learning module:

```powershell
python -m scripts.machine_learning
```

Run the automated tests:

```powershell
python -m unittest discover -s tests -v
```

All modules resolve default paths relative to the project root, so they work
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

## Machine learning module

`scripts/machine_learning.py` consumes only the ETL output at
`data/processed/machine_data_clean.csv`. It does not rerun the ETL pipeline
and never modifies the raw or processed CSV. If the processed dataset is
missing, the module stops with an explicit instruction to run
`python -m scripts.etl` first.

Run it with:

```powershell
python -m scripts.machine_learning
```

The module exposes `run_machine_learning()`, which returns an `MLRunResult`
containing the selected model, its held-out test metrics, and all generated
artifact paths. It is ready for later orchestration through `main.py`;
`main.py` is not changed in this milestone.

### Data validation

Before splitting, the module checks that:

- The processed CSV exists, is readable, and is non-empty.
- All six feature columns and the target column are present.
- Required columns contain no missing values.
- Numeric features are numeric and finite.
- `Type` contains only `L`, `M`, and `H`.
- `Machine failure` contains only `0` and `1`, with both classes present.
- The processed row index is unique, so stable `record_index` identifiers can
  be written to prediction outputs.

Unexpected columns are reported and ignored. Failure-mode leakage columns
(`TWF`, `HDF`, `PWF`, `OSF`, `RNF`) are never used as predictors.

### Algorithms

Four classifiers are compared alongside a no-skill baseline:

| Key | Algorithm | Numerical preprocessing | Imbalance handling |
|---|---|---|---|
| `dummy` | DummyClassifier (`strategy="prior"`) | None | None; no-skill baseline |
| `logistic_regression` | Logistic Regression | `StandardScaler` | `class_weight="balanced"` |
| `decision_tree` | Decision Tree | Passthrough (no scaling) | `class_weight="balanced"` |
| `random_forest` | Random Forest | Passthrough (no scaling) | `class_weight="balanced_subsample"` |
| `svm` | RBF Support Vector Machine | `StandardScaler` | `class_weight="balanced"` |

Selected hyperparameters are fixed a priori and intentionally modest:

- Logistic Regression: `max_iter=5000`, LBFGS solver.
- Decision Tree: `max_depth=6`, `min_samples_split=20`,
  `min_samples_leaf=10`.
- Random Forest: 300 trees, `max_features="sqrt"`, `min_samples_leaf=2`.
- SVM: RBF kernel, `C=1.0`, `gamma="scale"`, with sigmoid probability
  calibration. Calibration uses `CalibratedClassifierCV` with five internal
  folds and `ensemble=False`; this replaces the deprecated
  `SVC(probability=True)` API and provides `predict_proba()` for evaluation.

### Preprocessing and leakage prevention

Every model is a scikit-learn `Pipeline` with two steps:

```text
preprocessor -> classifier
```

The `ColumnTransformer` applies:

- `OneHotEncoder(handle_unknown="ignore")` to `Type`.
- `StandardScaler` to the five numeric measurements for Logistic Regression
  and SVM.
- Passthrough numeric features for Decision Tree and Random Forest, because
  tree splits do not benefit from standardization.

Preprocessing is fitted inside each pipeline. During cross-validation, encoders
and scalers are fitted only on each training fold. The held-out test set is
never used to fit preprocessing, tune hyperparameters, or select a model.

### Train/test split

`train_test_split()` creates a reproducible split with:

- 80% training data and 20% test data.
- `random_state=42`.
- Stratification on `Machine failure`.

For the current dataset this produces 8,000 training records (7,729
non-failures and 271 failures) and 2,000 test records (1,932 non-failures and
68 failures). The test set remains untouched during cross-validation and
model selection.

### Cross-validation and model selection

Candidates are compared on the training split with:

- `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`.
- **Average precision (PR-AUC)** as the primary scoring metric.

The Dummy baseline participates in cross-validation to establish a no-skill
floor but is not eligible to be selected. The candidate with the highest mean
cross-validation average precision is selected. Ties are resolved by the fixed
candidate order.

Hyperparameter tuning is not performed in this milestone. Candidate
configurations are fixed, and the test set is not used to adjust them. Future
tuning should use `GridSearchCV` or `RandomizedSearchCV` on the training split
only, ideally with nested cross-validation.

After selection is fixed, every candidate is refit on the full training split.
The module records:

- **Training results:** refit-on-training diagnostics, written to the JSON
  summary for overfitting inspection.
- **Cross-validation results:** five-fold training split results, used for
  model selection.
- **Held-out test results:** one evaluation per fitted model after selection,
  written to the comparison CSV and JSON summary. These are not used to
  choose the model.

### Class imbalance handling

The failure class is only 3.39% of the data. A constant no-failure prediction
therefore reaches roughly 96.6% accuracy while detecting zero failures.
Accuracy is reported but is not treated as the primary quality measure.

The selected approach is class weighting:

- `class_weight="balanced"` for Logistic Regression, Decision Tree, and SVM.
- `class_weight="balanced_subsample"` for Random Forest.

No SMOTE, undersampling, or oversampling is applied. This avoids synthetic
minority records and keeps the test distribution unchanged. If resampling is
explored later, it must be placed inside the training pipeline and applied
within cross-validation folds only.

### Evaluation metrics

Every model is evaluated on the held-out test set with the default
classification threshold of `0.50`. The module records:

1. Accuracy.
2. Precision for the failure class.
3. Recall for the failure class.
4. F1-score for the failure class.
5. ROC-AUC.
6. Average precision (PR-AUC).
7. Confusion matrix.
8. Full classification report.

Precision, recall, and F1 refer to class `1` (machine failure). Undefined
metrics are recorded as `null` with a logged warning instead of being
fabricated. Threshold optimization is deliberately excluded from this
milestone; changing the threshold on the test set would compromise the
held-out evaluation. A future improvement should select a threshold using
training-only validation folds.

### Generated machine-learning artifacts

| Output | Location | Contents |
|---|---|---|
| Model comparison | `outputs/ml/model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC, and average precision for every model |
| Evaluation summary | `outputs/ml/evaluation_summary.json` | Dataset/split metadata, config, CV results, training metrics, test metrics, confusion matrices, selection rationale, artifact paths |
| Classification reports | `outputs/ml/classification_reports.txt` | Per-model held-out reports for both classes |
| Test predictions | `outputs/ml/test_predictions.csv` | Stable row index, actual value, predicted value, and failure probability |
| Selected pipeline | `models/best_machine_failure_model.joblib` | Fitted preprocessing and classifier pipeline |
| Model metadata | `models/best_machine_failure_model_metadata.json` | Model name/parameters, training date, random state, metrics, features, target, threshold, preprocessing, and runtime versions |

`test_predictions.csv` columns:

```text
record_index,actual_failure,predicted_failure,predicted_probability
```

`record_index` is the row position in the processed CSV and is suitable as a
stable key for later relational-database storage. The output contains no
target-derived failure-mode columns. If a model cannot produce probabilities,
the probability column is left empty rather than filled with invented values.

### Evaluation visualizations

The module writes seven high-resolution PNG files to
`visualizations/model_evaluation/`:

| # | File | Analysis |
|---|---|---|
| 1 | `01_model_comparison.png` | CV average precision (mean and spread) plus held-out ROC-AUC and average precision |
| 2 | `02_confusion_matrices.png` | One confusion matrix per model on the held-out test set |
| 3 | `03_roc_curves.png` | ROC curves and AUC values |
| 4 | `04_precision_recall_curves.png` | Precision-recall curves and average precision |
| 5 | `05_precision_recall_f1_comparison.png` | Failure-class precision, recall, and F1 comparison |
| 6 | `06_tree_feature_importances.png` | Impurity-based importances for Decision Tree and Random Forest |
| 7 | `07_selected_model_permutation_importance.png` | Test-set permutation importance for the selected model |

Accuracy is deliberately omitted from the comparison figures because the
no-failure prevalence makes it easy to overstate performance. Feature
importances are descriptive and do not imply causation. The figures use the
non-interactive Agg backend, are saved at 200 DPI, and are closed after
saving.

### Loading the saved model

The saved artifact is the complete fitted pipeline, including preprocessing:

```python
import joblib

from scripts.machine_learning import load_data

pipeline = joblib.load("models/best_machine_failure_model.joblib")
data = load_data()
features = data.drop(columns=["Machine failure"]).head(5)
failure_probabilities = pipeline.predict_proba(features)[:, 1]
```

The metadata file records the expected feature order, target column, and
classification threshold. The pipeline can therefore be loaded and used
without importing the training code.

### Verified execution

The module was executed with `python -m scripts.machine_learning` on the
current 10,000-record processed dataset. The run completed successfully and
generated every artifact listed above. Actual metric values are intentionally
not duplicated in this README; the generated
`outputs/ml/model_comparison.csv` and `outputs/ml/evaluation_summary.json`
are the authoritative results for the latest run.

## Class imbalance findings

The current processed dataset has the following target distribution:

| Class | Records | Share |
|---|---:|---:|
| No machine failure (`0`) | 9,661 | 96.61% |
| Machine failure (`1`) | 339 | 3.39% |

- Minority-to-majority ratio: **0.0351**, or about **1 failure record per 28.50
  non-failure records**.
- This is a strongly imbalanced binary classification problem.
- A constant no-failure prediction achieves roughly 96.6% accuracy while
  detecting no failures, so accuracy is not a sufficient quality measure.
- The ETL and EDA stages apply no balancing. The machine-learning stage uses
  class-weighted training (`balanced` / `balanced_subsample`) and emphasizes
  failure-class precision, recall, F1, ROC-AUC, and average precision.
- No SMOTE, undersampling, oversampling, or other resampling is applied. The
  held-out test set is never resampled. Any future resampling must occur inside
  the training pipeline and within cross-validation folds.

## Output locations

| Output | Location |
|---|---|
| Processed dataset | `data/processed/machine_data_clean.csv` |
| ETL quality report | `outputs/etl/etl_quality_report.txt` |
| EDA visualizations | `visualizations/eda/*.png` |
| ML model comparison | `outputs/ml/model_comparison.csv` |
| ML evaluation summary | `outputs/ml/evaluation_summary.json` |
| ML test predictions | `outputs/ml/test_predictions.csv` |
| ML classification reports | `outputs/ml/classification_reports.txt` |
| ML evaluation visualizations | `visualizations/model_evaluation/*.png` |
| Selected model pipeline | `models/best_machine_failure_model.joblib` |
| Selected model metadata | `models/best_machine_failure_model_metadata.json` |

Generated reports, outputs, and model artifacts are ignored by git where
configured in `.gitignore`; EDA and ML plots can be reviewed locally.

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
- ML missing-file, invalid-value, and single-class validation.
- Reproducible stratified train/test splitting.
- Preprocessing leakage prevention and unknown-category handling.
- Graceful handling of metrics that require unavailable probabilities.
- End-to-end ML artifacts, model reload, prediction compatibility, and
  generation of all seven evaluation figures.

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
- Model selection uses fixed, sensible hyperparameter configurations compared
  by cross-validation average precision. Systematic hyperparameter tuning
  (training-only `GridSearchCV`/`RandomizedSearchCV`, preferably nested) is a
  future improvement.
- The classification threshold is fixed at `0.50`. Threshold optimization
  should be performed on training-only validation folds in a future milestone,
  not on the held-out test set.
- No resampling is used in this milestone. If SMOTE or another sampler is
  explored later, it must run inside training folds only.
- The SVM uses sigmoid probability calibration. Probability calibration for the
  other classifiers has not been separately optimized.
- Feature importance and permutation importance are descriptive, not causal.
- The next milestone is PostgreSQL persistence. The prediction CSV has a
  stable `record_index`, actual/predicted labels, and a failure probability so
  it can be stored in a relational table.
- `main.py` remains a placeholder and does not orchestrate the modules yet.
