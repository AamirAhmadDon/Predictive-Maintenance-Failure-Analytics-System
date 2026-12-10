# Predictive Maintenance & Failure Analytics System

## Project objective

Build a predictive maintenance system that uses machine sensor readings to estimate the likelihood of machine failure and support failure analytics.

The project is developed in milestones:

1. **Sprint 1 — ETL:** Extract, validate, clean, and prepare machine sensor data.
2. **Sprint 2 — EDA:** Explore sensor distributions, relationships, and failure patterns.
3. **Sprint 3 — Machine Learning:** Train, evaluate, and select a machine-failure classification model.
4. **Sprint 4 — PostgreSQL Integration:** Persist sensor readings, model metadata, and predictions in a relational database and perform SQL-based analytics.

The first four milestones have been implemented. The final `main.py` orchestrator and any operational dashboard remain future work.

## Dataset

**AI4I 2020 Predictive Maintenance Dataset** from the UCI Machine Learning Repository.

Dataset source: https://archive.ics.uci.edu/dataset/601/ai4i+2020+predictive+maintenance+dataset

The dataset contains 10,000 observations representing machine operating conditions and failure outcomes.

### Selected features

| Feature | Description |
|---|---|
| `Type` | Product quality/type category |
| `Air temperature [K]` | Air temperature in Kelvin |
| `Process temperature [K]` | Process temperature in Kelvin |
| `Rotational speed [rpm]` | Rotational speed in revolutions per minute |
| `Torque [Nm]` | Torque in Newton metres |
| `Tool wear [min]` | Tool wear in minutes |
| `Machine failure` | Binary target indicating machine failure |

### Target distribution

The target is highly imbalanced:

- Non-failure: 9,661 observations (96.61%)
- Failure: 339 observations (3.39%)

Failure-mode indicator columns are excluded from model features to prevent target leakage. Identifier columns such as `UDI` and `Product ID` are also excluded.

## Project structure

```text
Predictive Maintenance & Failure Analytics System/
│
├── data/
│   ├── raw/
│   │   └── ai4i2020.csv
│   └── processed/
│       └── machine_data_clean.csv
│
├── scripts/
│   ├── etl.py
│   ├── eda.py
│   └── machine_learning.py
│
├── database/
│   ├── __init__.py
│   ├── connection.py
│   └── ingestion.py
│
├── sql/
│   ├── schema.sql
│   └── analytics.sql
│
├── models/
│   ├── best_machine_failure_model.joblib
│   └── best_machine_failure_model_metadata.json
│
├── outputs/
│   ├── etl/
│   │   └── etl_quality_report.txt
│   └── ml/
│       ├── test_predictions.csv
│       ├── evaluation_summary.json
│       ├── model_comparison.csv
│       └── classification_reports.txt
│
├── visualizations/
│   ├── eda/
│   ├── model_evaluation/
│   └── database_analytics/
│
├── tests/
│   ├── test_etl.py
│   ├── test_eda.py
│   ├── test_machine_learning.py
│   └── test_database.py
│
├── main.py
├── requirements.txt
├── .env.example
├── .gitignore
└── README.md
```

## Technologies

- Python
- Pandas and NumPy
- Scikit-learn
- Matplotlib and Seaborn
- PostgreSQL
- Psycopg 3
- python-dotenv
- Joblib
- Pytest
- Git and GitHub

## Environment setup

### 1. Clone the repository

```powershell
git clone <repository-url>
cd "Predictive Maintenance & Failure Analytics System"
```

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables

Create a local `.env` file based on `.env.example`.

```powershell
Copy-Item .env.example .env
```

Configure the PostgreSQL connection variables in `.env`:

```dotenv
DB_HOST=localhost
DB_PORT=5432
DB_NAME=predictive_maintenance
DB_USER=pdm_app
DB_PASSWORD=your-local-database-password

TEST_DB_NAME=predictive_maintenance_test
DB_CONNECT_TIMEOUT=10
```

The `.env` file contains local credentials and must not be committed to version control.

The `.env.example` file contains placeholders and can safely be committed.

## Sprint 1 — ETL pipeline

**Script:** `scripts/etl.py`

The ETL module performs the extraction, validation, cleaning, and preparation of the original AI4I dataset.

### Implemented functionality

- Extract the raw CSV dataset.
- Validate the expected structure and required columns.
- Check missing values and data types.
- Validate numeric measurement ranges.
- Identify and handle duplicate records.
- Exclude identifier and failure-mode leakage columns.
- Select the sensor features and target variable.
- Preserve the original observation order.
- Export the cleaned dataset.
- Generate a data-quality report.

### Output

```text
data/processed/machine_data_clean.csv
outputs/etl/etl_quality_report.txt
```

The processed dataset contains 10,000 observations and seven selected columns, with no missing values or duplicate records reported by the completed ETL run.

### Run

```powershell
python .\scripts\etl.py
```

## Sprint 2 — Exploratory Data Analysis

**Script:** `scripts/eda.py`

The EDA module explores the machine sensor measurements and their relationships with machine failure.

### Implemented visualizations

1. Failure class distribution
2. Machine type distribution
3. Air temperature distribution
4. Process temperature distribution
5. Rotational speed distribution
6. Torque distribution
7. Tool wear distribution
8. Air temperature versus process temperature
9. Torque versus rotational speed
10. Tool wear versus machine failure
11. Feature correlation heatmap
12. Numeric distributions grouped by failure outcome

### Output

```text
visualizations/eda/
```

EDA is performed on the processed dataset without applying resampling.

### Run

```powershell
python .\scripts\eda.py
```

## Sprint 3 — Machine Learning

**Script:** `scripts/machine_learning.py`

The machine-learning module trains and evaluates classification models to predict machine failure.

### Data preparation

- Stratified train/test split.
- 80% training data and 20% testing data.
- Training set: 8,000 observations.
- Test set: 2,000 observations.
- Training and evaluation use preprocessing pipelines.
- The original class imbalance is retained in the split.

### Models evaluated

- Dummy Classifier baseline
- Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine with RBF kernel

Class weighting is used to address the imbalanced target. Model selection uses stratified five-fold cross-validation, with Average Precision as the primary selection metric.

The SVM uses calibrated probabilities.

### Selected model

**Random Forest Classifier**

- Number of estimators: 300
- Random state: 42
- Cross-validation Average Precision mean: 0.7399
- Cross-validation Average Precision standard deviation: 0.0361

### Test-set evaluation

| Metric | Result |
|---|---:|
| Accuracy | 0.9825 |
| Precision | 0.8367 |
| Recall | 0.6029 |
| F1-score | 0.7009 |
| ROC-AUC | 0.9661 |
| Average Precision | 0.7628 |

The test set contains 68 actual failure observations.

At the selected classification threshold of 0.5, the model correctly identifies 41 failures and misses 27. This demonstrates why accuracy alone is not sufficient for evaluating an imbalanced predictive-maintenance problem.

### Generated artifacts

```text
models/
├── best_machine_failure_model.joblib
└── best_machine_failure_model_metadata.json

outputs/ml/
├── test_predictions.csv
├── evaluation_summary.json
├── model_comparison.csv
└── classification_reports.txt

visualizations/model_evaluation/
```

The prediction output retains a zero-based `record_index` that maps each test prediction back to its original processed dataset observation.

### Run

```powershell
python .\scripts\machine_learning.py
```

## Sprint 4 — PostgreSQL Integration

The fourth milestone introduces relational persistence and SQL-based analytics.

PostgreSQL stores the processed sensor readings, dataset import information, model execution metadata, and test-set predictions.

### Database configuration

**Database:** `predictive_maintenance`

**Application role:** `pdm_app`

A separate test database is used for database integration tests:

**Test database:** `predictive_maintenance_test`

Database connection management is implemented in:

```text
database/connection.py
```

The connection module provides:

- Environment-based configuration.
- Required variable validation.
- Connection timeout validation.
- A database configuration object.
- Transaction handling with commit and rollback.
- Connection cleanup.
- A connection smoke test.
- Test database configuration validation.

### Database schema

The schema is defined in:

```text
sql/schema.sql
```

Four relational tables are implemented.

| Table | Purpose |
|---|---|
| `dataset_imports` | Tracks imported datasets and their SHA-256 fingerprints. |
| `machine_readings` | Stores processed machine sensor readings and actual failure labels. |
| `model_runs` | Stores model information, training metadata, and evaluation metrics. |
| `failure_predictions` | Stores model predictions and associated failure probabilities. |

Primary keys, foreign keys, unique constraints, and indexes are used to maintain data integrity and support analytical queries.

The schema does not invent persistent machine identities. The source dataset provides product categories and observations, not unique real-world machine identities.

### Database ingestion

**Script:** `database/ingestion.py`

The ingestion module loads and validates the generated ETL and machine-learning artifacts before persisting them.

It performs the following operations:

1. Load the processed sensor dataset.
2. Load test predictions.
3. Load model metadata and evaluation metrics.
4. Validate required columns and data types.
5. Validate prediction indices and their correspondence with source observations.
6. Calculate SHA-256 fingerprints.
7. Register the dataset import.
8. Insert machine sensor readings.
9. Register the selected model run.
10. Insert the associated test predictions.
11. Verify inserted record counts.

Database operations are executed within a transaction.

The ingestion process uses conflict handling to support repeatable execution without creating duplicate dataset imports, readings, model runs, or predictions.

### Run database connection check

```powershell
python -m database.connection
```

### Apply the schema

```powershell
psql -U pdm_app -h localhost -d predictive_maintenance -f .\sql\schema.sql
```

### Run ingestion

```powershell
python -m database.ingestion
```

### Verified ingestion results

The completed ingestion run produced:

| Database table | Inserted records |
|---|---:|
| `dataset_imports` | 1 |
| `machine_readings` | 10,000 |
| `model_runs` | 1 |
| `failure_predictions` | 2,000 |

Total persisted records: **13,002**.

Repeated ingestion was verified to be idempotent: existing records were not duplicated.

### SQL analytics

Analytical queries are defined in:

```text
sql/analytics.sql
```

The SQL analysis includes:

- Dataset overview and failure distribution.
- Prediction coverage.
- Confusion matrix.
- Accuracy, precision, and recall calculated from stored predictions.
- Highest predicted failure-probability observations.
- Average predicted probability grouped by product type.
- Registered model-run metadata and evaluation metrics.

The SQL-calculated accuracy, precision, and recall were verified against the Python evaluation results.

### Run SQL analytics

```powershell
psql -U pdm_app -h localhost -d predictive_maintenance -f .\sql\analytics.sql
```

### Database tests

Database integration tests are implemented in:

```text
tests/test_database.py
```

The tests cover:

- Successful connection to the configured test database.
- Existence of the required database tables.
- Expected foreign-key relationships.
- Initial emptiness of the test database tables.

The database test database must be configured separately and must use a name ending in `_test`.

Run the database tests:

```powershell
python -m pytest .\tests\test_database.py -v
```

The four database integration tests have passed.

## Running tests

Run the complete test suite with:

```powershell
python -m pytest .\tests\ -v
```

The test suite contains tests for ETL, EDA, machine learning, and database functionality.

## Current limitations and considerations

- The dataset is a benchmark dataset, not a live industrial sensor feed.
- The database stores observations from the supplied dataset; it does not represent a live machine-monitoring infrastructure.
- The dataset does not provide persistent real-world machine identities.
- The model's recall is 60.29% at the evaluated threshold, meaning 27 of the 68 test-set failures were missed.
- Predicted probabilities should not automatically be interpreted as calibrated real-world failure risks.
- Product-type probability comparisons are descriptive and do not establish causal relationships.
- The model has not been validated for operational maintenance decisions.
- Permutation importance calculated using the held-out test set is exploratory and should not be treated as an untouched final evaluation.
- `main.py` remains a placeholder; end-to-end orchestration has not yet been implemented.
- An operational dashboard and live monitoring integration remain future development possibilities.

## Future development

Potential next milestones include:

- End-to-end execution through `main.py`.
- Deeper database integration tests, including ingestion and transaction rollback.
- Database analytics visualizations.
- Model monitoring and prediction tracking.
- Probability calibration and operational threshold evaluation.
- A dashboard for exploring sensor readings, model predictions, and failure analytics.
- Integration with live or simulated machine sensor streams.

## Project status

| Milestone | Status |
|---|---|
| Sprint 1 — ETL pipeline | Implemented |
| Sprint 2 — Exploratory Data Analysis | Implemented |
| Sprint 3 — Machine Learning | Implemented |
| Sprint 4 — PostgreSQL Integration | Implemented |
| End-to-end orchestration | Pending |
| Dashboard / monitoring | Future development |

---

**Project:** Predictive Maintenance & Failure Analytics System
**Dataset:** AI4I 2020 Predictive Maintenance Dataset
**Primary objective:** Machine failure prediction and failure analytics
