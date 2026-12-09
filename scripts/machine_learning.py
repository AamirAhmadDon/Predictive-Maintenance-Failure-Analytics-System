"""Machine-learning pipeline for the AI4I 2020 predictive-maintenance data.

The module consumes the ETL output at
``data/processed/machine_data_clean.csv`` and performs:

1. Validation of the processed dataset.
2. A reproducible, stratified 80/20 train/test split.
3. Leakage-safe preprocessing inside scikit-learn pipelines.
4. Training of a Dummy baseline plus Logistic Regression, Decision Tree,
   Random Forest, and RBF SVM classifiers.
5. Five-fold stratified cross-validation on the training split, using
   average precision (PR-AUC) as the primary selection metric.
6. A single held-out test evaluation of every fitted candidate.
7. Model comparison, predictions, persisted pipeline, metadata, and
   evaluation visualizations.

Class imbalance
---------------
Only 3.39% of records are machine failures (339 of 10,000). A model that
always predicts "no failure" therefore reaches 96.61% accuracy while never
detecting a failure. Accuracy is reported but is not used as the primary
quality or selection measure. The candidates use class-weighted losses
(``class_weight="balanced"`` or ``"balanced_subsample"``), and the positive
class is evaluated with precision, recall, F1, ROC-AUC, and average precision.
No SMOTE or other resampling is applied: the held-out test set stays
untouched, and class weighting avoids synthetic-data and leakage risks. If
resampling is explored later, it must run inside training folds only.

Selection protocol
------------------
Candidate models are compared only by their training cross-validation average
precision. The test set is not used for tuning or model selection. After the
selection is fixed, every model is refit on the full training split, and the
held-out test set is evaluated once per model. The default classification
threshold is 0.50; threshold optimization is deliberately left as a future
improvement instead of being tuned on the test set. Hyperparameter tuning is
also out of scope for this milestone: fixed candidate configurations are
compared, and any future search must use training data only.

Run independently with::

    python -m scripts.machine_learning
"""

from __future__ import annotations

import json
import logging
import math
import os
import platform
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import sklearn
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from scripts.etl import (
    FAILURE_MODE_COLUMNS,
    FEATURE_COLUMNS,
    PROCESSED_DATA_PATH,
    PROJECT_ROOT,
    TARGET_COLUMN,
    TYPE_COLUMN,
    calculate_class_balance,
    configure_logging,
    resolve_project_path,
)

ML_OUTPUT_DIR = PROJECT_ROOT / "outputs" / "ml"
MODEL_EVALUATION_DIR = PROJECT_ROOT / "visualizations" / "model_evaluation"
MODEL_DIR = PROJECT_ROOT / "models"

MODEL_FILENAME = "best_machine_failure_model.joblib"
MODEL_METADATA_FILENAME = "best_machine_failure_model_metadata.json"
COMPARISON_FILENAME = "model_comparison.csv"
SUMMARY_FILENAME = "evaluation_summary.json"
PREDICTIONS_FILENAME = "test_predictions.csv"
REPORTS_FILENAME = "classification_reports.txt"

NUMERIC_FEATURE_COLUMNS = [
    column for column in FEATURE_COLUMNS if column != TYPE_COLUMN
]
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]
ALLOWED_MACHINE_TYPES = {"L", "M", "H"}

DUMMY_MODEL_KEY = "dummy"
MODEL_ORDER = (
    DUMMY_MODEL_KEY,
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "svm",
)
TREE_MODEL_KEYS = ("decision_tree", "random_forest")
MODEL_DISPLAY_NAMES = {
    DUMMY_MODEL_KEY: "Dummy (prior)",
    "logistic_regression": "Logistic Regression",
    "decision_tree": "Decision Tree",
    "random_forest": "Random Forest",
    "svm": "SVM (RBF)",
}
MODEL_COLORS = {
    DUMMY_MODEL_KEY: "#7F7F7F",
    "logistic_regression": "#4C72B0",
    "decision_tree": "#55A868",
    "random_forest": "#DD8452",
    "svm": "#8172B3",
}

PRIMARY_CV_METRIC = "average_precision"
POSITIVE_LABEL = 1
CLASS_LABELS = [0, 1]
CLASS_NAMES = ["No failure", "Failure"]
SAVE_DPI = 200

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class MLConfig:
    """Reproducible configuration for the machine-learning pipeline."""

    test_size: float = 0.20
    random_state: int = 42
    cv_folds: int = 5
    n_estimators: int = 300
    n_jobs: int = -1
    classification_threshold: float = 0.50
    permutation_repeats: int = 10

    def __post_init__(self) -> None:
        if not 0.0 < self.test_size < 1.0:
            raise ValueError("test_size must be strictly between 0 and 1.")
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be at least 2.")
        if self.n_estimators < 1:
            raise ValueError("n_estimators must be at least 1.")
        if self.n_jobs == 0:
            raise ValueError("n_jobs must be -1 or a positive integer.")
        if not 0.0 <= self.classification_threshold <= 1.0:
            raise ValueError(
                "classification_threshold must be between 0 and 1."
            )
        if self.permutation_repeats < 1:
            raise ValueError("permutation_repeats must be at least 1.")


DEFAULT_CONFIG = MLConfig()


@dataclass(frozen=True)
class DatasetSplit:
    """Container for the stratified training and test partitions."""

    X_train: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_test: pd.Series
    record_index_test: np.ndarray


@dataclass
class ModelEvaluation:
    """Metrics and predictions collected for one fitted model."""

    model_key: str
    model_name: str
    threshold: float
    metrics: dict[str, float | None]
    confusion_matrix: list[list[int]]
    classification_report: dict[str, Any]
    report_text: str
    y_pred: np.ndarray
    y_score: np.ndarray | None


@dataclass(frozen=True)
class MLRunResult:
    """Summary returned by :func:`run_machine_learning`."""

    selected_model_key: str
    selected_model_name: str
    cv_mean_average_precision: float
    test_metrics: dict[str, float | None]
    artifacts: dict[str, Any]


def load_data(csv_path: Path | str = PROCESSED_DATA_PATH) -> pd.DataFrame:
    """Load the ETL-processed dataset needed for machine learning.

    The processed CSV is only read; it is never modified. A missing file is
    an explicit error because the ETL stage must run first.

    Args:
        csv_path: Location of the processed dataset.

    Returns:
        A DataFrame containing the six features and the target column.

    Raises:
        FileNotFoundError: If the processed dataset does not exist.
        PermissionError: If it is not readable.
        RuntimeError: If the CSV is empty or malformed.
        ValueError: If any required column is missing.
    """
    source = resolve_project_path(csv_path)
    LOGGER.info("Loading processed dataset from %s", source)

    if not source.is_file():
        raise FileNotFoundError(
            f"Processed dataset not found at {source}. Run "
            "'python -m scripts.etl' first to create "
            "data/processed/machine_data_clean.csv; the machine-learning "
            "module does not run the ETL pipeline automatically."
        )
    if not os.access(source, os.R_OK):
        raise PermissionError(f"Processed dataset is not readable: {source}")

    try:
        data = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise RuntimeError(f"Processed dataset is empty: {source}") from exc
    except pd.errors.ParserError as exc:
        raise RuntimeError(
            f"Processed dataset is malformed: {source}: {exc}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise RuntimeError(
            f"Processed dataset is not valid UTF-8 text: {source}: {exc}"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            f"Could not read the processed dataset at {source}: {exc}"
        ) from exc

    if data.empty:
        raise RuntimeError(
            f"Processed dataset at {source} contains no data rows."
        )

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Processed dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    extra_columns = [
        column for column in data.columns if column not in REQUIRED_COLUMNS
    ]
    if extra_columns:
        leakage_columns = [
            column
            for column in extra_columns
            if column in FAILURE_MODE_COLUMNS
        ]
        if leakage_columns:
            LOGGER.warning(
                "Failure-mode leakage columns are present and will be "
                "ignored: %s",
                ", ".join(leakage_columns),
            )
        LOGGER.warning(
            "Ignoring unexpected processed columns: %s",
            ", ".join(map(str, extra_columns)),
        )

    selected = data.loc[:, REQUIRED_COLUMNS].copy()
    LOGGER.info(
        "Loaded processed dataset: %d rows x %d columns.",
        selected.shape[0],
        selected.shape[1],
    )
    return selected


def validate_data(data: pd.DataFrame) -> None:
    """Validate schema, completeness, dtypes, and target composition.

    Raises:
        ValueError: If columns, values, or class composition are invalid.
        TypeError: If a required column has an incompatible dtype.
    """
    LOGGER.info("Validating processed dataset for machine learning.")

    if data.empty:
        raise ValueError("Processed dataset contains no records.")

    missing_columns = [
        column for column in REQUIRED_COLUMNS if column not in data.columns
    ]
    if missing_columns:
        raise ValueError(
            "Processed dataset is missing required columns: "
            + ", ".join(missing_columns)
        )

    missing_counts = data.loc[:, REQUIRED_COLUMNS].isna().sum()
    total_missing = int(missing_counts.sum())
    if total_missing:
        details = ", ".join(
            f"{column}={int(count)}"
            for column, count in missing_counts.items()
            if count
        )
        raise ValueError(
            f"Processed dataset contains {total_missing} missing cell(s) "
            f"({details}). Re-run the ETL pipeline before machine learning."
        )

    non_numeric = [
        column
        for column in NUMERIC_FEATURE_COLUMNS
        if not pd.api.types.is_numeric_dtype(data[column])
    ]
    if non_numeric:
        raise TypeError(
            "Numeric feature columns have non-numeric dtypes: "
            + ", ".join(non_numeric)
        )

    for column in NUMERIC_FEATURE_COLUMNS:
        values = data[column].to_numpy(dtype=float)
        if not np.isfinite(values).all():
            invalid = int((~np.isfinite(values)).sum())
            raise ValueError(
                f"Numeric feature '{column}' contains {invalid} "
                "non-finite value(s)."
            )

    target = data[TARGET_COLUMN]
    if not pd.api.types.is_numeric_dtype(target):
        raise TypeError(f"Target column '{TARGET_COLUMN}' must be numeric.")
    invalid_target = target[~target.isin(CLASS_LABELS)]
    if not invalid_target.empty:
        examples = ", ".join(
            repr(value) for value in invalid_target.unique()[:5]
        )
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' must contain only 0 and 1; "
            f"found invalid values: {examples}"
        )

    type_series = data[TYPE_COLUMN]
    if not (
        pd.api.types.is_string_dtype(type_series)
        or isinstance(type_series.dtype, pd.CategoricalDtype)
    ):
        raise TypeError(f"Column '{TYPE_COLUMN}' must be categorical/string.")
    invalid_types = type_series[~type_series.isin(ALLOWED_MACHINE_TYPES)]
    if not invalid_types.empty:
        examples = ", ".join(
            repr(value) for value in invalid_types.unique()[:5]
        )
        raise ValueError(
            f"Column '{TYPE_COLUMN}' must contain only L, M, and H; "
            f"found: {examples}"
        )

    if not data.index.is_unique:
        raise ValueError(
            "Processed dataset index is not unique; stable record identifiers "
            "cannot be generated for prediction outputs."
        )

    balance = calculate_class_balance(target)
    if len(balance.counts) < 2:
        raise ValueError(
            "Processed dataset contains only one target class; binary "
            "classification is not possible."
        )

    for label, count in balance.counts.items():
        name = CLASS_NAMES[label]
        LOGGER.info(
            "Class %s (%d): %d record(s) (%.2f%%).",
            name,
            label,
            count,
            balance.percentages[label],
        )
    LOGGER.info(
        "Failure prevalence: %.2f%%. Class weighting is used; no resampling "
        "is applied.",
        balance.percentages[POSITIVE_LABEL],
    )
    LOGGER.info("Dataset validation passed.")


def split_data(
    data: pd.DataFrame, config: MLConfig = DEFAULT_CONFIG
) -> DatasetSplit:
    """Create a reproducible stratified train/test split.

    The split is stratified on the target, so both classes appear in both
    partitions. The test partition is held out from cross-validation,
    preprocessing fits, and model selection.
    """
    LOGGER.info(
        "Creating %.0f%%/%.0f%% stratified train/test split "
        "(random_state=%d).",
        (1.0 - config.test_size) * 100.0,
        config.test_size * 100.0,
        config.random_state,
    )

    positions = np.arange(len(data))
    train_positions, test_positions = train_test_split(
        positions,
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=data[TARGET_COLUMN].to_numpy(),
    )

    train_frame = data.iloc[train_positions]
    test_frame = data.iloc[test_positions]

    split = DatasetSplit(
        X_train=train_frame.loc[:, FEATURE_COLUMNS].reset_index(drop=True),
        X_test=test_frame.loc[:, FEATURE_COLUMNS].reset_index(drop=True),
        y_train=train_frame[TARGET_COLUMN].astype(int).reset_index(drop=True),
        y_test=test_frame[TARGET_COLUMN].astype(int).reset_index(drop=True),
        record_index_test=data.index.to_numpy()[test_positions],
    )

    for partition_name, target in [
        ("training", split.y_train),
        ("test", split.y_test),
    ]:
        present = sorted(int(value) for value in target.unique())
        if present != CLASS_LABELS:
            raise ValueError(
                f"The {partition_name} partition does not contain both "
                f"target classes (found {present})."
            )

    minority_train_count = int(split.y_train.value_counts().min())
    if minority_train_count < config.cv_folds:
        raise ValueError(
            f"The training partition contains only {minority_train_count} "
            f"record(s) of its minority class, fewer than the "
            f"{config.cv_folds} cross-validation folds. Provide more "
            "training data or reduce cv_folds."
        )

    LOGGER.info(
        "Training partition: %d rows (no failure=%d, failure=%d).",
        len(split.y_train),
        int((split.y_train == 0).sum()),
        int((split.y_train == 1).sum()),
    )
    LOGGER.info(
        "Test partition: %d rows (no failure=%d, failure=%d), held out.",
        len(split.y_test),
        int((split.y_test == 0).sum()),
        int((split.y_test == 1).sum()),
    )
    return split


def build_preprocessor(scale_numeric: bool) -> ColumnTransformer:
    """Build preprocessing for categorical and numeric features.

    Args:
        scale_numeric: Apply :class:`StandardScaler` to numeric features.
            This is used for distance- and coefficient-based models
            (Logistic Regression and SVM). Tree models use passthrough
            numeric features because scaling adds no information for them.

    Returns:
        An unfitted ``ColumnTransformer`` with one-hot encoded ``Type`` and
        either scaled or passthrough numeric measurements.
    """
    numeric_transformer: Any = (
        StandardScaler() if scale_numeric else "passthrough"
    )
    return ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                ),
                [TYPE_COLUMN],
            ),
            ("numerical", numeric_transformer, NUMERIC_FEATURE_COLUMNS),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_models(
    config: MLConfig = DEFAULT_CONFIG,
) -> dict[str, Pipeline]:
    """Create the unfitted candidate pipelines.

    Each pipeline owns its preprocessing, so encoders and scalers are fitted
    only on the data passed to ``fit`` (training folds or the training split).
    The four classifiers use balanced class weights to account for the 3.39%
    failure prevalence. The Dummy classifier predicts the training prior and
    serves as a no-skill reference.
    """
    models = {
        DUMMY_MODEL_KEY: Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    DummyClassifier(
                        strategy="prior",
                        random_state=config.random_state,
                    ),
                ),
            ]
        ),
        "logistic_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    LogisticRegression(
                        class_weight="balanced",
                        max_iter=5000,
                        solver="lbfgs",
                        random_state=config.random_state,
                    ),
                ),
            ]
        ),
        "decision_tree": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    DecisionTreeClassifier(
                        max_depth=6,
                        min_samples_split=20,
                        min_samples_leaf=10,
                        class_weight="balanced",
                        random_state=config.random_state,
                    ),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=False)),
                (
                    "classifier",
                    RandomForestClassifier(
                        n_estimators=config.n_estimators,
                        max_features="sqrt",
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=config.random_state,
                        n_jobs=config.n_jobs,
                    ),
                ),
            ]
        ),
        "svm": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor(scale_numeric=True)),
                (
                    "classifier",
                    # Calibrated probabilities are required for ROC-AUC and
                    # average precision. The wrapper replaces the deprecated
                    # SVC(probability=True) API in scikit-learn 1.9+.
                    CalibratedClassifierCV(
                        estimator=SVC(
                            kernel="rbf",
                            C=1.0,
                            gamma="scale",
                            class_weight="balanced",
                            random_state=config.random_state,
                        ),
                        method="sigmoid",
                        cv=5,
                        n_jobs=1,
                        ensemble=False,
                    ),
                ),
            ]
        ),
    }

    LOGGER.info(
        "Built %d candidate pipelines: %s.",
        len(models),
        ", ".join(MODEL_DISPLAY_NAMES[key] for key in MODEL_ORDER),
    )
    return models


def evaluate_model(
    pipeline: Any,
    X: pd.DataFrame,
    y: pd.Series,
    threshold: float = 0.50,
    model_key: str = "",
    model_name: str = "",
) -> ModelEvaluation:
    """Evaluate a fitted model at a fixed classification threshold.

    Precision, recall, F1, ROC-AUC, and average precision refer to the
    positive failure class (1). Metrics that require both target classes or
    probability estimates are reported as ``None`` when they are undefined,
    rather than being silently fabricated.
    """
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1.")

    y_true = np.asarray(y, dtype=int)
    y_score: np.ndarray | None = None

    if hasattr(pipeline, "predict_proba"):
        probabilities = pipeline.predict_proba(X)
        if probabilities.ndim == 2 and probabilities.shape[1] == 2:
            y_score = np.asarray(probabilities[:, 1], dtype=float)
        else:
            LOGGER.warning(
                "%s did not return two-class probabilities; thresholding "
                "its predict() output instead.",
                model_name or model_key,
            )

    if y_score is not None:
        y_pred = (y_score >= threshold).astype(int)
    else:
        y_pred = np.asarray(pipeline.predict(X), dtype=int)

    metrics: dict[str, float | None] = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(
            precision_score(
                y_true,
                y_pred,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                y_true,
                y_pred,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                y_pred,
                pos_label=POSITIVE_LABEL,
                zero_division=0,
            )
        ),
        "roc_auc": None,
        "average_precision": None,
    }

    if np.unique(y_true).size == 2:
        if y_score is not None:
            try:
                metrics["roc_auc"] = float(roc_auc_score(y_true, y_score))
            except ValueError as exc:
                LOGGER.warning(
                    "ROC-AUC is undefined for %s: %s",
                    model_name or model_key,
                    exc,
                )
            try:
                metrics["average_precision"] = float(
                    average_precision_score(y_true, y_score)
                )
            except ValueError as exc:
                LOGGER.warning(
                    "Average precision is undefined for %s: %s",
                    model_name or model_key,
                    exc,
                )
        else:
            LOGGER.warning(
                "%s has no probability scores; ROC-AUC and average "
                "precision are not available.",
                model_name or model_key,
            )
    else:
        LOGGER.warning(
            "Only one target class is present for %s; ROC-AUC and average "
            "precision are not available.",
            model_name or model_key,
        )

    matrix = confusion_matrix(y_true, y_pred, labels=CLASS_LABELS)
    report_dict = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        output_dict=True,
        zero_division=0,
    )
    report_text = classification_report(
        y_true,
        y_pred,
        labels=CLASS_LABELS,
        target_names=CLASS_NAMES,
        digits=4,
        zero_division=0,
    )

    return ModelEvaluation(
        model_key=model_key,
        model_name=model_name or model_key,
        threshold=threshold,
        metrics=metrics,
        confusion_matrix=matrix.tolist(),
        classification_report=report_dict,
        report_text=report_text,
        y_pred=y_pred,
        y_score=y_score,
    )


def perform_cross_validation(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    config: MLConfig = DEFAULT_CONFIG,
) -> dict[str, dict[str, Any]]:
    """Run stratified cross-validation on the training split only.

    Average precision is the primary metric. All candidate models, including
    the Dummy baseline, are scored with the same five shuffled stratified
    folds and the same random state.
    """
    cv = StratifiedKFold(
        n_splits=config.cv_folds,
        shuffle=True,
        random_state=config.random_state,
    )
    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(precision_score, zero_division=0),
        "recall": make_scorer(recall_score, zero_division=0),
        "f1": make_scorer(f1_score, zero_division=0),
        "roc_auc": "roc_auc",
        PRIMARY_CV_METRIC: "average_precision",
    }

    results: dict[str, dict[str, Any]] = {}
    for model_key in MODEL_ORDER:
        pipeline = models[model_key]
        model_name = MODEL_DISPLAY_NAMES[model_key]
        LOGGER.info(
            "Cross-validating %s with %d stratified folds...",
            model_name,
            config.cv_folds,
        )
        scores = cross_validate(
            estimator=pipeline,
            X=X_train,
            y=y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=config.n_jobs,
            error_score="raise",
            return_train_score=False,
        )

        summary: dict[str, Any] = {}
        for metric in scoring:
            fold_values = np.asarray(scores[f"test_{metric}"], dtype=float)
            summary[metric] = {
                "mean": float(np.mean(fold_values)),
                "std": float(np.std(fold_values, ddof=1)),
                "folds": [float(value) for value in fold_values],
            }
        summary["fit_time_seconds"] = {
            "mean": float(np.mean(scores["fit_time"])),
            "std": float(np.std(scores["fit_time"], ddof=1)),
        }
        results[model_key] = summary

        LOGGER.info(
            "  %s CV average precision: %.4f +/- %.4f.",
            model_name,
            summary[PRIMARY_CV_METRIC]["mean"],
            summary[PRIMARY_CV_METRIC]["std"],
        )

    return results


def select_best_model(
    cv_results: dict[str, dict[str, Any]],
) -> tuple[str, str]:
    """Select a candidate from CV average precision only.

    The Dummy baseline is never eligible for selection. Ties are resolved by
    the fixed candidate order, which keeps the result deterministic.
    """
    candidates = [
        model_key
        for model_key in MODEL_ORDER
        if model_key != DUMMY_MODEL_KEY and model_key in cv_results
    ]
    if not candidates:
        raise RuntimeError("No candidate models are available for selection.")

    def selection_score(model_key: str) -> float:
        mean = cv_results[model_key][PRIMARY_CV_METRIC]["mean"]
        return float("-inf") if mean is None else float(mean)

    best_key = max(candidates, key=selection_score)
    best_summary = cv_results[best_key][PRIMARY_CV_METRIC]
    if best_summary["mean"] is None:
        raise RuntimeError(
            "Cross-validation average precision is unavailable for all "
            "candidate models."
        )

    rationale = (
        f"{MODEL_DISPLAY_NAMES[best_key]} achieved the highest mean "
        f"{_format_metric_label(PRIMARY_CV_METRIC)} of "
        f"{best_summary['mean']:.4f} "
        f"(+/- {best_summary['std']:.4f}) across the training "
        "cross-validation folds. The Dummy baseline was excluded from "
        "selection. The held-out test set was not used for this decision."
    )
    LOGGER.info("Selected model: %s.", MODEL_DISPLAY_NAMES[best_key])
    LOGGER.info("Selection rationale: %s", rationale)
    return best_key, rationale


def _format_metric_label(metric: str) -> str:
    """Return a readable label for an evaluation metric."""
    labels = {
        "accuracy": "accuracy",
        "precision": "precision",
        "recall": "recall",
        "f1": "F1-score",
        "roc_auc": "ROC-AUC",
        "average_precision": "average precision (PR-AUC)",
    }
    return labels.get(metric, metric.replace("_", " "))


def fit_models(
    models: dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
) -> dict[str, Pipeline]:
    """Fit every candidate pipeline on the full training split."""
    fitted: dict[str, Pipeline] = {}
    for model_key in MODEL_ORDER:
        model_name = MODEL_DISPLAY_NAMES[model_key]
        LOGGER.info("Training %s on the full training split...", model_name)
        model = clone(models[model_key])
        model.fit(X_train, y_train)
        fitted[model_key] = model
    LOGGER.info("All %d candidate models trained.", len(fitted))
    return fitted


def evaluate_all_models(
    fitted_models: dict[str, Pipeline],
    X: pd.DataFrame,
    y: pd.Series,
    config: MLConfig = DEFAULT_CONFIG,
) -> dict[str, ModelEvaluation]:
    """Evaluate every fitted model on one partition."""
    evaluations: dict[str, ModelEvaluation] = {}
    for model_key in MODEL_ORDER:
        evaluations[model_key] = evaluate_model(
            fitted_models[model_key],
            X,
            y,
            threshold=config.classification_threshold,
            model_key=model_key,
            model_name=MODEL_DISPLAY_NAMES[model_key],
        )
    return evaluations


def compare_models(
    evaluations: dict[str, ModelEvaluation],
    destination: Path | str = ML_OUTPUT_DIR / COMPARISON_FILENAME,
) -> Path:
    """Write the held-out test model comparison table as CSV."""
    records = []
    for model_key in MODEL_ORDER:
        metrics = evaluations[model_key].metrics
        records.append(
            {
                "Model": MODEL_DISPLAY_NAMES[model_key],
                "Accuracy": metrics["accuracy"],
                "Precision": metrics["precision"],
                "Recall": metrics["recall"],
                "F1": metrics["f1"],
                "ROC-AUC": metrics["roc_auc"],
                "Average Precision": metrics["average_precision"],
            }
        )

    frame = pd.DataFrame(records)
    resolved = resolve_project_path(destination)
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(resolved, index=False, float_format="%.6f")
    except OSError as exc:
        raise OSError(
            f"Could not write the model comparison to {resolved}: {exc}"
        ) from exc

    LOGGER.info("Model comparison saved to %s", resolved)
    return resolved


def save_classification_reports(
    evaluations: dict[str, ModelEvaluation],
    threshold: float,
    destination: Path | str = ML_OUTPUT_DIR / REPORTS_FILENAME,
) -> Path:
    """Write readable held-out classification reports for every model."""
    generated_at = datetime.now().astimezone().isoformat(timespec="seconds")
    lines = [
        "HELD-OUT TEST CLASSIFICATION REPORTS",
        "=" * 80,
        f"Generated: {generated_at}",
        f"Classification threshold: {threshold:.2f}",
        "Positive class: Failure (1)",
        "Metrics below are for the test split, which was not used for "
        "model selection.",
        "",
    ]
    for model_key in MODEL_ORDER:
        evaluation = evaluations[model_key]
        lines.extend(
            [
                f"MODEL: {MODEL_DISPLAY_NAMES[model_key]}",
                "-" * 80,
                evaluation.report_text.rstrip(),
                "",
            ]
        )

    resolved = resolve_project_path(destination)
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text("\n".join(lines), encoding="utf-8")
    except OSError as exc:
        raise OSError(
            f"Could not write classification reports to {resolved}: {exc}"
        ) from exc

    LOGGER.info("Classification reports saved to %s", resolved)
    return resolved


def generate_predictions(
    evaluation: ModelEvaluation,
    y_test: pd.Series,
    record_index_test: np.ndarray,
    destination: Path | str = ML_OUTPUT_DIR / PREDICTIONS_FILENAME,
) -> Path:
    """Write selected-model predictions in a relational-database-friendly shape.

    Columns:
        record_index: Position of the row in the processed CSV (stable ID).
        actual_failure: Observed target value (0/1).
        predicted_failure: Thresholded prediction (0/1).
        predicted_probability: Probability of failure when available.
    """
    if not (
        len(y_test)
        == len(record_index_test)
        == len(evaluation.y_pred)
    ):
        raise ValueError(
            "Prediction inputs have inconsistent lengths; cannot build the "
            "prediction output."
        )

    probabilities = (
        evaluation.y_score
        if evaluation.y_score is not None
        else np.full(len(y_test), np.nan)
    )

    frame = pd.DataFrame(
        {
            "record_index": np.asarray(record_index_test, dtype=int),
            "actual_failure": np.asarray(y_test, dtype=int),
            "predicted_failure": np.asarray(evaluation.y_pred, dtype=int),
            "predicted_probability": np.asarray(probabilities, dtype=float),
        }
    ).sort_values("record_index", kind="stable")

    resolved = resolve_project_path(destination)
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(resolved, index=False, float_format="%.8f")
    except OSError as exc:
        raise OSError(
            f"Could not write test predictions to {resolved}: {exc}"
        ) from exc

    LOGGER.info(
        "Test predictions saved to %s (%d rows; predicted failures=%d, "
        "actual failures=%d).",
        resolved,
        len(frame),
        int(frame["predicted_failure"].sum()),
        int(frame["actual_failure"].sum()),
    )
    return resolved


def _configure_plot_style() -> None:
    """Apply a consistent, readable style for evaluation figures."""
    sns.set_theme(style="whitegrid", context="notebook", palette="deep")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": SAVE_DPI,
            "axes.titlesize": 13,
            "axes.titleweight": "bold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9,
            "ytick.labelsize": 9,
            "legend.fontsize": 9,
            "figure.facecolor": "white",
        }
    )


def _save_figure(fig: plt.Figure, destination: Path) -> Path:
    """Save a figure at high resolution and always close it."""
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(
            destination,
            dpi=SAVE_DPI,
            bbox_inches="tight",
            facecolor="white",
        )
    except OSError as exc:
        raise OSError(
            f"Could not save visualization to {destination}: {exc}"
        ) from exc
    finally:
        plt.close(fig)

    LOGGER.info("Saved visualization: %s", destination)
    return destination


def _format_feature_name(name: str) -> str:
    """Turn a ColumnTransformer output name into a readable feature label."""
    clean = str(name)
    for prefix in ("categorical__", "numerical__", "remainder__"):
        if clean.startswith(prefix):
            clean = clean[len(prefix) :]
            break
    if clean.startswith(f"{TYPE_COLUMN}_"):
        return f"{TYPE_COLUMN} = {clean[len(TYPE_COLUMN) + 1:]}"
    return clean


def _get_transformed_feature_names(pipeline: Pipeline) -> list[str]:
    """Return readable output names for a fitted pipeline's preprocessor."""
    preprocessor = pipeline.named_steps["preprocessor"]
    try:
        names = preprocessor.get_feature_names_out()
    except (AttributeError, ValueError) as exc:
        LOGGER.warning(
            "Could not retrieve transformed feature names: %s", exc
        )
        classifier = pipeline.named_steps["classifier"]
        count = int(getattr(classifier, "n_features_in_", 0))
        return [f"feature_{index}" for index in range(count)]
    return [_format_feature_name(name) for name in names]


def _plot_cv_and_test_comparison(
    cv_results: dict[str, dict[str, Any]],
    test_evaluations: dict[str, ModelEvaluation],
    failure_prevalence: float,
    destination: Path,
) -> Path:
    """Plot CV average precision and test ranking metrics side by side."""
    labels = [MODEL_DISPLAY_NAMES[key] for key in MODEL_ORDER]
    positions = np.arange(len(MODEL_ORDER))
    cv_means = np.array(
        [cv_results[key][PRIMARY_CV_METRIC]["mean"] for key in MODEL_ORDER],
        dtype=float,
    )
    cv_stds = np.array(
        [cv_results[key][PRIMARY_CV_METRIC]["std"] for key in MODEL_ORDER],
        dtype=float,
    )
    colors = [MODEL_COLORS[key] for key in MODEL_ORDER]

    fig, (ax_cv, ax_test) = plt.subplots(
        1, 2, figsize=(15, 6), constrained_layout=True
    )

    ax_cv.barh(
        positions,
        cv_means,
        xerr=cv_stds,
        color=colors,
        alpha=0.9,
        capsize=4,
        edgecolor="white",
    )
    ax_cv.set_yticks(positions, labels)
    ax_cv.invert_yaxis()
    ax_cv.set_xlim(0, 1.12)
    ax_cv.set_xlabel("Average precision (mean +/- standard deviation)")
    ax_cv.set_title("Training Cross-Validation: Average Precision")
    for position, mean, std in zip(positions, cv_means, cv_stds):
        ax_cv.text(
            min(mean + std + 0.015, 1.08),
            position,
            f"{mean:.3f}",
            va="center",
            fontsize=8,
        )

    bar_height = 0.36
    roc_values = np.array(
        [
            np.nan
            if test_evaluations[key].metrics["roc_auc"] is None
            else test_evaluations[key].metrics["roc_auc"]
            for key in MODEL_ORDER
        ],
        dtype=float,
    )
    ap_values = np.array(
        [
            np.nan
            if test_evaluations[key].metrics["average_precision"] is None
            else test_evaluations[key].metrics["average_precision"]
            for key in MODEL_ORDER
        ],
        dtype=float,
    )

    ax_test.barh(
        positions - bar_height / 2,
        roc_values,
        height=bar_height,
        color="#4C72B0",
        label="ROC-AUC",
    )
    ax_test.barh(
        positions + bar_height / 2,
        ap_values,
        height=bar_height,
        color="#DD8452",
        label="Average Precision",
    )
    ax_test.axvline(
        failure_prevalence,
        color="#7F7F7F",
        linestyle="--",
        linewidth=1.2,
        label=f"No-skill AP (prevalence={failure_prevalence:.3f})",
    )
    ax_test.set_yticks(positions, labels)
    ax_test.invert_yaxis()
    ax_test.set_xlim(0, 1.12)
    ax_test.set_xlabel("Score")
    ax_test.set_title("Held-Out Test: Ranking Metrics")
    ax_test.legend(loc="lower right")

    for position, roc_value, ap_value in zip(
        positions, roc_values, ap_values
    ):
        if np.isfinite(roc_value):
            ax_test.text(
                min(roc_value + 0.01, 1.09),
                position - bar_height / 2,
                f"{roc_value:.3f}",
                va="center",
                fontsize=7.5,
            )
        if np.isfinite(ap_value):
            ax_test.text(
                min(ap_value + 0.01, 1.09),
                position + bar_height / 2,
                f"{ap_value:.3f}",
                va="center",
                fontsize=7.5,
            )

    fig.suptitle(
        "Model Comparison: Cross-Validation and Held-Out Test",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.01,
        "Selection uses training CV average precision only; test metrics are "
        "reported once after the model is fixed.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(fig, destination / "01_model_comparison.png")


def _plot_confusion_matrices(
    test_evaluations: dict[str, ModelEvaluation],
    threshold: float,
    destination: Path,
) -> Path:
    """Plot one confusion matrix per model on the held-out test set."""
    fig, axes = plt.subplots(
        2, 3, figsize=(15, 9), constrained_layout=True
    )
    flat_axes = axes.flatten()

    for axis, model_key in zip(flat_axes, MODEL_ORDER):
        evaluation = test_evaluations[model_key]
        sns.heatmap(
            np.asarray(evaluation.confusion_matrix),
            annot=True,
            fmt=",d",
            cmap="Blues",
            cbar=False,
            square=True,
            linewidths=0.5,
            xticklabels=CLASS_NAMES,
            yticklabels=CLASS_NAMES,
            annot_kws={"fontsize": 11},
            ax=axis,
        )
        axis.set_title(MODEL_DISPLAY_NAMES[model_key])
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("Actual label")

    for axis in flat_axes[len(MODEL_ORDER) :]:
        axis.set_visible(False)

    fig.suptitle(
        "Confusion Matrices - Held-Out Test Set "
        f"(threshold = {threshold:.2f})",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.01,
        "Cells show record counts. The failure class is the minority class, "
        "so false negatives and false positives should be inspected "
        "separately.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(fig, destination / "02_confusion_matrices.png")


def _plot_roc_curves(
    test_evaluations: dict[str, ModelEvaluation],
    y_test: pd.Series,
    destination: Path,
) -> Path | None:
    """Plot ROC curves for models with available probability scores."""
    if np.unique(y_test).size < 2:
        LOGGER.warning(
            "ROC curves are undefined because the test set has one class."
        )
        return None

    fig, axis = plt.subplots(figsize=(8.5, 7))
    plotted = 0
    for model_key in MODEL_ORDER:
        if model_key == DUMMY_MODEL_KEY:
            # The Dummy baseline adds no ranking information; the explicit
            # no-skill diagonal below is its ROC curve.
            continue
        evaluation = test_evaluations[model_key]
        if evaluation.y_score is None:
            LOGGER.warning(
                "Skipping ROC curve for %s: probabilities are unavailable.",
                MODEL_DISPLAY_NAMES[model_key],
            )
            continue
        fpr, tpr, _ = roc_curve(y_test, evaluation.y_score)
        auc = evaluation.metrics["roc_auc"]
        label = MODEL_DISPLAY_NAMES[model_key]
        if auc is not None:
            label = f"{label} (AUC={auc:.3f})"
        axis.plot(
            fpr,
            tpr,
            linewidth=2,
            color=MODEL_COLORS[model_key],
            label=label,
        )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        LOGGER.warning("No ROC curves could be generated.")
        return None

    axis.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        color="#7F7F7F",
        linewidth=1.2,
        label="No-skill classifier",
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("False positive rate")
    axis.set_ylabel("True positive rate (recall)")
    axis.set_title("ROC Curves - Held-Out Test Set")
    axis.legend(loc="lower right", frameon=True)
    fig.text(
        0.5,
        -0.01,
        "ROC-AUC can look optimistic under strong class imbalance because "
        "the large negative class contributes many true negatives.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(fig, destination / "03_roc_curves.png")


def _plot_precision_recall_curves(
    test_evaluations: dict[str, ModelEvaluation],
    y_test: pd.Series,
    destination: Path,
) -> Path | None:
    """Plot precision-recall curves and average precision values."""
    if np.unique(y_test).size < 2:
        LOGGER.warning(
            "Precision-recall curves are undefined because the test set has "
            "one class."
        )
        return None

    prevalence = float(np.mean(np.asarray(y_test) == POSITIVE_LABEL))
    fig, axis = plt.subplots(figsize=(8.5, 7))
    plotted = 0

    for model_key in MODEL_ORDER:
        if model_key == DUMMY_MODEL_KEY:
            # A constant-score PR "curve" is a straight line between two
            # endpoints and is not a meaningful ranking curve. The horizontal
            # no-skill AP line below is the appropriate baseline.
            continue
        evaluation = test_evaluations[model_key]
        if evaluation.y_score is None:
            LOGGER.warning(
                "Skipping PR curve for %s: probabilities are unavailable.",
                MODEL_DISPLAY_NAMES[model_key],
            )
            continue
        precision, recall, _ = precision_recall_curve(
            y_test, evaluation.y_score
        )
        ap = evaluation.metrics["average_precision"]
        label = MODEL_DISPLAY_NAMES[model_key]
        if ap is not None:
            label = f"{label} (AP={ap:.3f})"
        axis.plot(
            recall,
            precision,
            linewidth=2,
            color=MODEL_COLORS[model_key],
            label=label,
        )
        plotted += 1

    if plotted == 0:
        plt.close(fig)
        LOGGER.warning("No precision-recall curves could be generated.")
        return None

    axis.axhline(
        prevalence,
        linestyle="--",
        color="#7F7F7F",
        linewidth=1.2,
        label=f"No-skill AP (prevalence={prevalence:.3f})",
    )
    axis.set_xlim(0, 1)
    axis.set_ylim(0, 1.02)
    axis.set_xlabel("Recall (failure class)")
    axis.set_ylabel("Precision (failure class)")
    axis.set_title("Precision-Recall Curves - Held-Out Test Set")
    axis.legend(loc="upper right", frameon=True)
    fig.text(
        0.5,
        -0.01,
        "Average precision (PR-AUC) is more informative than accuracy or "
        "ROC-AUC when failures are rare.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(
        fig, destination / "04_precision_recall_curves.png"
    )


def _plot_threshold_metric_comparison(
    test_evaluations: dict[str, ModelEvaluation],
    threshold: float,
    destination: Path,
) -> Path:
    """Plot failure-class precision, recall, and F1 at the fixed threshold."""
    positions = np.arange(len(MODEL_ORDER))
    bar_height = 0.26
    metric_specs = [
        ("precision", "Precision", "#4C72B0", -bar_height),
        ("recall", "Recall", "#C44E52", 0.0),
        ("f1", "F1-score", "#55A868", bar_height),
    ]

    fig, axis = plt.subplots(figsize=(11, 6.5))
    for metric, label, color, offset in metric_specs:
        values = np.array(
            [
                test_evaluations[key].metrics[metric]
                if test_evaluations[key].metrics[metric] is not None
                else np.nan
                for key in MODEL_ORDER
            ],
            dtype=float,
        )
        axis.barh(
            positions + offset,
            values,
            height=bar_height,
            color=color,
            label=label,
        )
        for position, value in zip(positions + offset, values):
            if np.isfinite(value):
                axis.text(
                    min(value + 0.01, 1.04),
                    position,
                    f"{value:.3f}",
                    va="center",
                    fontsize=7.5,
                )

    axis.set_yticks(
        positions, [MODEL_DISPLAY_NAMES[key] for key in MODEL_ORDER]
    )
    axis.invert_yaxis()
    axis.set_xlim(0, 1.12)
    axis.set_xlabel("Score for the failure class (1)")
    axis.set_title(
        "Failure-Class Precision, Recall and F1 - Held-Out Test Set "
        f"(threshold = {threshold:.2f})"
    )
    axis.legend(loc="lower right", frameon=True)
    fig.text(
        0.5,
        -0.01,
        "Accuracy is omitted deliberately: a constant no-failure prediction "
        "already reaches the ~96.6% no-failure prevalence.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(
        fig, destination / "05_precision_recall_f1_comparison.png"
    )


def _plot_tree_feature_importances(
    fitted_models: dict[str, Pipeline],
    destination: Path,
) -> Path | None:
    """Plot impurity-based feature importances for tree-based models."""
    available: list[tuple[str, list[str], np.ndarray]] = []
    for model_key in TREE_MODEL_KEYS:
        pipeline = fitted_models.get(model_key)
        if pipeline is None:
            continue
        classifier = pipeline.named_steps["classifier"]
        importances = getattr(classifier, "feature_importances_", None)
        if importances is None:
            LOGGER.warning(
                "Feature importances are unavailable for %s.",
                MODEL_DISPLAY_NAMES[model_key],
            )
            continue
        importance_values = np.asarray(importances, dtype=float)
        feature_names = _get_transformed_feature_names(pipeline)
        if len(feature_names) != len(importance_values):
            LOGGER.warning(
                "Feature-name count (%d) does not match importance count "
                "(%d) for %s; using positional labels.",
                len(feature_names),
                len(importance_values),
                MODEL_DISPLAY_NAMES[model_key],
            )
            feature_names = [
                f"feature_{index}"
                for index in range(len(importance_values))
            ]
        available.append((model_key, feature_names, importance_values))

    if not available:
        LOGGER.warning(
            "No tree-based feature importances could be generated."
        )
        return None

    fig, axes = plt.subplots(
        1,
        len(available),
        figsize=(7.5 * len(available), 5.8),
        constrained_layout=True,
        squeeze=False,
    )
    for axis, (model_key, names, values) in zip(
        axes.flatten(), available
    ):
        order = np.argsort(values)
        sorted_values = values[order]
        sorted_names = [names[index] for index in order]
        axis.barh(
            np.arange(len(values)),
            sorted_values,
            color=MODEL_COLORS[model_key],
            alpha=0.9,
        )
        axis.set_yticks(np.arange(len(values)), sorted_names)
        axis.set_xlabel("Impurity-based feature importance")
        axis.set_title(MODEL_DISPLAY_NAMES[model_key])

    fig.suptitle(
        "Feature Importance - Tree-Based Models (Training Data)",
        fontsize=16,
        fontweight="bold",
    )
    fig.text(
        0.5,
        -0.01,
        "Impurity-based importances are descriptive and can favor features "
        "that produce many splits. They do not imply causation.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(
        fig, destination / "06_tree_feature_importances.png"
    )


def _plot_selected_permutation_importance(
    selected_pipeline: Pipeline,
    selected_key: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: MLConfig,
    destination: Path,
) -> Path | None:
    """Plot test-set permutation importance for the selected model."""
    try:
        importance = permutation_importance(
            selected_pipeline,
            X_test,
            y_test,
            scoring="average_precision",
            n_repeats=config.permutation_repeats,
            random_state=config.random_state,
            n_jobs=config.n_jobs,
        )
    except (AttributeError, TypeError, ValueError, RuntimeError) as exc:
        LOGGER.warning(
            "Permutation importance is unavailable for the selected model: %s",
            exc,
        )
        return None

    means = np.asarray(importance.importances_mean, dtype=float)
    stds = np.asarray(importance.importances_std, dtype=float)
    order = np.argsort(means)
    names = np.asarray(FEATURE_COLUMNS, dtype=object)[order]

    fig, axis = plt.subplots(figsize=(9.5, 5.8))
    axis.barh(
        np.arange(len(means)),
        means[order],
        xerr=stds[order],
        color=MODEL_COLORS[selected_key],
        alpha=0.9,
        capsize=4,
    )
    axis.set_yticks(np.arange(len(means)), names)
    axis.set_xlabel(
        "Drop in average precision when the feature is permuted"
    )
    axis.set_title(
        "Permutation Importance - "
        f"{MODEL_DISPLAY_NAMES[selected_key]} (Held-Out Test Set)"
    )
    fig.text(
        0.5,
        -0.01,
        f"Scoring: average precision; {config.permutation_repeats} "
        "permutations per feature. Explanation only - not used for model "
        "selection.",
        ha="center",
        fontsize=9,
        style="italic",
    )
    return _save_figure(
        fig, destination / "07_selected_model_permutation_importance.png"
    )


def generate_visualizations(
    cv_results: dict[str, dict[str, Any]],
    test_evaluations: dict[str, ModelEvaluation],
    fitted_models: dict[str, Pipeline],
    selected_key: str,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    config: MLConfig = DEFAULT_CONFIG,
    output_dir: Path | str = MODEL_EVALUATION_DIR,
) -> list[Path]:
    """Generate all model-evaluation figures and return their paths."""
    destination = resolve_project_path(output_dir)
    _configure_plot_style()
    failure_prevalence = float(np.mean(np.asarray(y_test) == POSITIVE_LABEL))

    generated: list[Path] = [
        _plot_cv_and_test_comparison(
            cv_results,
            test_evaluations,
            failure_prevalence,
            destination,
        ),
        _plot_confusion_matrices(
            test_evaluations,
            config.classification_threshold,
            destination,
        ),
    ]

    roc_path = _plot_roc_curves(test_evaluations, y_test, destination)
    if roc_path is not None:
        generated.append(roc_path)

    pr_path = _plot_precision_recall_curves(
        test_evaluations, y_test, destination
    )
    if pr_path is not None:
        generated.append(pr_path)

    generated.append(
        _plot_threshold_metric_comparison(
            test_evaluations,
            config.classification_threshold,
            destination,
        )
    )

    tree_path = _plot_tree_feature_importances(
        fitted_models, destination
    )
    if tree_path is not None:
        generated.append(tree_path)

    permutation_path = _plot_selected_permutation_importance(
        fitted_models[selected_key],
        selected_key,
        X_test,
        y_test,
        config,
        destination,
    )
    if permutation_path is not None:
        generated.append(permutation_path)

    LOGGER.info(
        "Generated %d evaluation visualization(s) in %s.",
        len(generated),
        destination,
    )
    return generated


def save_best_model(
    pipeline: Pipeline,
    metadata: dict[str, Any],
    model_path: Path | str = MODEL_DIR / MODEL_FILENAME,
    metadata_path: Path | str = MODEL_DIR / MODEL_METADATA_FILENAME,
) -> tuple[Path, Path]:
    """Persist the fitted pipeline and its JSON metadata with joblib."""
    resolved_model = resolve_project_path(model_path)
    resolved_metadata = resolve_project_path(metadata_path)

    try:
        resolved_model.parent.mkdir(parents=True, exist_ok=True)
        resolved_metadata.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipeline, resolved_model)
        resolved_metadata.write_text(
            json.dumps(
                _to_jsonable(metadata),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        raise OSError(
            "Could not persist the selected model or its metadata: "
            f"{exc}"
        ) from exc

    LOGGER.info("Selected pipeline saved to %s", resolved_model)
    LOGGER.info("Model metadata saved to %s", resolved_metadata)
    return resolved_model, resolved_metadata


def save_evaluation_summary(
    summary: dict[str, Any],
    destination: Path | str = ML_OUTPUT_DIR / SUMMARY_FILENAME,
) -> Path:
    """Write the complete evaluation summary as JSON."""
    resolved = resolve_project_path(destination)
    try:
        resolved.parent.mkdir(parents=True, exist_ok=True)
        resolved.write_text(
            json.dumps(
                _to_jsonable(summary),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )
    except OSError as exc:
        raise OSError(
            f"Could not write the evaluation summary to {resolved}: {exc}"
        ) from exc

    LOGGER.info("Evaluation summary saved to %s", resolved)
    return resolved


def _to_jsonable(value: Any) -> Any:
    """Convert numpy/pandas/path values into strict JSON-compatible values."""
    if isinstance(value, dict):
        return {str(key): _to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return [_to_jsonable(item) for item in value.tolist()]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        value = float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, Path):
        return value.as_posix()
    if isinstance(value, float):
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return value


def _project_relative(path: Path) -> str:
    """Return a project-relative POSIX path when possible."""
    resolved = path.resolve()
    try:
        return resolved.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return resolved.as_posix()


def _format_metric(value: float | None) -> str:
    """Format an optional metric for logging."""
    return "n/a" if value is None else f"{value:.4f}"


def _serializable_estimator_parameters(estimator: Any) -> dict[str, Any]:
    """Return estimator parameters with nested estimators made JSON-safe."""
    parameters: dict[str, Any] = {}
    for key, value in estimator.get_params(deep=False).items():
        if hasattr(value, "get_params"):
            parameters[key] = {
                "class": type(value).__name__,
                "parameters": _serializable_estimator_parameters(value),
            }
        else:
            parameters[key] = value
    return parameters


def _build_metadata(
    selected_key: str,
    selected_pipeline: Pipeline,
    selected_evaluation: ModelEvaluation,
    cv_results: dict[str, dict[str, Any]],
    config: MLConfig,
    data: pd.DataFrame,
    split: DatasetSplit,
    source_path: Path,
    training_date: str,
) -> dict[str, Any]:
    """Build the persisted model metadata dictionary."""
    classifier = selected_pipeline.named_steps["classifier"]
    numeric_preprocessor = selected_pipeline.named_steps[
        "preprocessor"
    ].named_transformers_["numerical"]
    scaling = None
    if not isinstance(numeric_preprocessor, str):
        scaler_name = type(numeric_preprocessor).__name__
        if scaler_name != "FunctionTransformer":
            scaling = scaler_name
    cv_summary = cv_results[selected_key][PRIMARY_CV_METRIC]

    return {
        "selected_model": {
            "key": selected_key,
            "name": MODEL_DISPLAY_NAMES[selected_key],
            "classifier_class": type(classifier).__name__,
            "selection_metric": "cross-validation average precision",
            "cv_mean_average_precision": cv_summary["mean"],
            "cv_std_average_precision": cv_summary["std"],
        },
        "model_parameters": _serializable_estimator_parameters(classifier),
        "training_date": training_date,
        "random_state": config.random_state,
        "classification_threshold": config.classification_threshold,
        "selected_evaluation_metrics": selected_evaluation.metrics,
        "feature_columns": list(FEATURE_COLUMNS),
        "target_column": TARGET_COLUMN,
        "class_labels": {"0": "No failure", "1": "Machine failure"},
        "preprocessing": {
            "categorical_columns": [TYPE_COLUMN],
            "categorical_encoder": "OneHotEncoder(handle_unknown='ignore')",
            "numeric_columns": NUMERIC_FEATURE_COLUMNS,
            "numeric_scaler": scaling,
        },
        "dataset": {
            "path": _project_relative(source_path),
            "rows": int(len(data)),
            "train_rows": int(len(split.y_train)),
            "test_rows": int(len(split.y_test)),
            "train_class_counts": split.y_train.value_counts()
            .sort_index()
            .to_dict(),
            "test_class_counts": split.y_test.value_counts()
            .sort_index()
            .to_dict(),
        },
        "runtime": {
            "python_version": platform.python_version(),
            "scikit_learn_version": sklearn.__version__,
            "pandas_version": pd.__version__,
            "numpy_version": np.__version__,
        },
    }


def run_machine_learning(
    processed_path: Path | str = PROCESSED_DATA_PATH,
    output_dir: Path | str = ML_OUTPUT_DIR,
    visualization_dir: Path | str = MODEL_EVALUATION_DIR,
    model_dir: Path | str = MODEL_DIR,
    config: MLConfig = DEFAULT_CONFIG,
) -> MLRunResult:
    """Run the complete machine-learning pipeline.

    Args:
        processed_path: ETL-processed CSV to consume.
        output_dir: Destination for CSV, JSON, and text outputs.
        visualization_dir: Destination for evaluation PNG figures.
        model_dir: Destination for the joblib pipeline and metadata.
        config: Reproducibility and training configuration.

    Returns:
        An :class:`MLRunResult` with the selected model, its test metrics,
        and all generated artifact paths.
    """
    LOGGER.info("Machine-learning pipeline started.")

    source_path = resolve_project_path(processed_path)
    output_destination = resolve_project_path(output_dir)
    visualization_destination = resolve_project_path(visualization_dir)
    model_destination = resolve_project_path(model_dir)

    data = load_data(source_path)
    validate_data(data)
    split = split_data(data, config)

    models = build_models(config)
    cv_results = perform_cross_validation(
        models, split.X_train, split.y_train, config
    )
    selected_key, rationale = select_best_model(cv_results)

    fitted_models = fit_models(models, split.X_train, split.y_train)
    training_evaluations = evaluate_all_models(
        fitted_models, split.X_train, split.y_train, config
    )
    test_evaluations = evaluate_all_models(
        fitted_models, split.X_test, split.y_test, config
    )
    selected_evaluation = test_evaluations[selected_key]
    selected_pipeline = fitted_models[selected_key]

    LOGGER.info(
        "Held-out test metrics (threshold=%.2f):",
        config.classification_threshold,
    )
    for model_key in MODEL_ORDER:
        metrics = test_evaluations[model_key].metrics
        LOGGER.info(
            "  %-20s accuracy=%s precision=%s recall=%s f1=%s "
            "roc_auc=%s average_precision=%s",
            MODEL_DISPLAY_NAMES[model_key],
            _format_metric(metrics["accuracy"]),
            _format_metric(metrics["precision"]),
            _format_metric(metrics["recall"]),
            _format_metric(metrics["f1"]),
            _format_metric(metrics["roc_auc"]),
            _format_metric(metrics["average_precision"]),
        )

    comparison_path = compare_models(
        test_evaluations,
        output_destination / COMPARISON_FILENAME,
    )
    reports_path = save_classification_reports(
        test_evaluations,
        config.classification_threshold,
        output_destination / REPORTS_FILENAME,
    )
    visualizations = generate_visualizations(
        cv_results,
        test_evaluations,
        fitted_models,
        selected_key,
        split.X_test,
        split.y_test,
        config,
        visualization_destination,
    )
    predictions_path = generate_predictions(
        selected_evaluation,
        split.y_test,
        split.record_index_test,
        output_destination / PREDICTIONS_FILENAME,
    )

    training_date = datetime.now().astimezone().isoformat(timespec="seconds")
    metadata = _build_metadata(
        selected_key,
        selected_pipeline,
        selected_evaluation,
        cv_results,
        config,
        data,
        split,
        source_path,
        training_date,
    )
    model_path, metadata_path = save_best_model(
        selected_pipeline,
        metadata,
        model_destination / MODEL_FILENAME,
        model_destination / MODEL_METADATA_FILENAME,
    )

    summary_path = output_destination / SUMMARY_FILENAME
    balance = calculate_class_balance(data[TARGET_COLUMN])
    summary: dict[str, Any] = {
        "generated_at": training_date,
        "config": asdict(config),
        "dataset": {
            "path": _project_relative(source_path),
            "rows": int(len(data)),
            "columns": list(data.columns),
            "feature_columns": list(FEATURE_COLUMNS),
            "target_column": TARGET_COLUMN,
            "class_counts": balance.counts,
            "class_percentages": balance.percentages,
            "failure_prevalence": balance.counts.get(POSITIVE_LABEL, 0)
            / len(data),
        },
        "split": {
            "method": "train_test_split",
            "test_size": config.test_size,
            "random_state": config.random_state,
            "stratified": True,
            "train_rows": int(len(split.y_train)),
            "test_rows": int(len(split.y_test)),
            "train_class_counts": split.y_train.value_counts()
            .sort_index()
            .to_dict(),
            "test_class_counts": split.y_test.value_counts()
            .sort_index()
            .to_dict(),
        },
        "cross_validation": {
            "strategy": "StratifiedKFold",
            "folds": config.cv_folds,
            "shuffle": True,
            "random_state": config.random_state,
            "primary_metric": PRIMARY_CV_METRIC,
            "results": cv_results,
        },
        "training_metrics": {
            key: training_evaluations[key].metrics for key in MODEL_ORDER
        },
        "test_metrics": {
            key: test_evaluations[key].metrics for key in MODEL_ORDER
        },
        "confusion_matrices": {
            key: test_evaluations[key].confusion_matrix
            for key in MODEL_ORDER
        },
        "selected_model": {
            "key": selected_key,
            "name": MODEL_DISPLAY_NAMES[selected_key],
            "selection_metric": PRIMARY_CV_METRIC,
            "cv_mean": cv_results[selected_key][PRIMARY_CV_METRIC]["mean"],
            "cv_std": cv_results[selected_key][PRIMARY_CV_METRIC]["std"],
            "rationale": rationale,
            "refit_on": "full training split",
            "evaluated_once_on_held_out_test": True,
        },
        "classification_threshold": config.classification_threshold,
        "evaluation_notes": [
            "Accuracy is reported but is not the primary metric: the "
            "no-failure prevalence is approximately 96.6%.",
            "Precision, recall, F1, and average precision refer to the "
            "failure class (1).",
            "Threshold-based metrics use the default 0.50 threshold; "
            "threshold optimization is a documented future improvement.",
            "No SMOTE or other resampling was applied. The test set was "
            "never resampled.",
            "Cross-validation and model selection used the training split "
            "only.",
            "Average precision (PR-AUC) is the primary cross-validation "
            "selection metric.",
        ],
        "artifacts": {
            "model_comparison_csv": _project_relative(comparison_path),
            "evaluation_summary_json": _project_relative(summary_path),
            "test_predictions_csv": _project_relative(predictions_path),
            "classification_reports_txt": _project_relative(reports_path),
            "model_joblib": _project_relative(model_path),
            "model_metadata_json": _project_relative(metadata_path),
            "visualizations": [
                _project_relative(path) for path in visualizations
            ],
        },
    }
    summary_path = save_evaluation_summary(summary, summary_path)

    artifacts: dict[str, Any] = {
        "model_comparison": comparison_path,
        "evaluation_summary": summary_path,
        "test_predictions": predictions_path,
        "classification_reports": reports_path,
        "model": model_path,
        "metadata": metadata_path,
        "visualizations": visualizations,
    }

    LOGGER.info(
        "Machine-learning pipeline completed successfully. Selected model: "
        "%s (CV average precision=%.4f).",
        MODEL_DISPLAY_NAMES[selected_key],
        cv_results[selected_key][PRIMARY_CV_METRIC]["mean"],
    )
    return MLRunResult(
        selected_model_key=selected_key,
        selected_model_name=MODEL_DISPLAY_NAMES[selected_key],
        cv_mean_average_precision=float(
            cv_results[selected_key][PRIMARY_CV_METRIC]["mean"]
        ),
        test_metrics=selected_evaluation.metrics,
        artifacts=artifacts,
    )


def main() -> int:
    """Run the machine-learning pipeline and return a process exit code."""
    configure_logging()
    try:
        run_machine_learning()
    except OSError as exc:
        LOGGER.error(
            "Machine-learning pipeline stopped due to a file-system error: %s",
            exc,
        )
        return 1
    except (ValueError, TypeError, RuntimeError) as exc:
        LOGGER.error(
            "Machine-learning pipeline stopped due to a data or model error: "
            "%s",
            exc,
        )
        return 1
    except Exception:
        LOGGER.exception(
            "Machine-learning pipeline failed with an unexpected error."
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
