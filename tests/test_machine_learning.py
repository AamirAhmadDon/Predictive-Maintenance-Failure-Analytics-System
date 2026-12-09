"""Focused tests for the machine-learning module.

The end-to-end test uses a small synthetic dataset and temporary output
directories; it never writes to the project's real output, model, or
visualization folders.
"""

from __future__ import annotations

import json
import logging
import tempfile
import unittest
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator

from scripts.machine_learning import (
    FEATURE_COLUMNS,
    MLConfig,
    MODEL_ORDER,
    NUMERIC_FEATURE_COLUMNS,
    TARGET_COLUMN,
    build_models,
    build_preprocessor,
    evaluate_model,
    load_data,
    run_machine_learning,
    split_data,
    validate_data,
)


def make_ml_data(
    n_rows: int = 300, failure_count: int = 60
) -> pd.DataFrame:
    """Create a small processed-shape dataset with a learnable failure signal."""
    if not 0 < failure_count < n_rows:
        raise ValueError("failure_count must be between 1 and n_rows - 1")

    rng = np.random.default_rng(2024)
    types = rng.choice(["L", "M", "H"], size=n_rows, p=[0.6, 0.3, 0.1])
    air = rng.normal(298.0, 1.8, n_rows)
    process = air + rng.normal(10.0, 0.8, n_rows)
    speed = rng.normal(1500.0, 140.0, n_rows)
    torque = rng.normal(40.0, 9.0, n_rows)
    wear = rng.integers(0, 240, n_rows).astype(float)

    risk = (
        0.8 * (torque - 40.0) / 9.0
        + 0.9 * (wear - 120.0) / 70.0
        + 0.2 * (speed - 1500.0) / 140.0
    )
    failure = np.zeros(n_rows, dtype=int)
    failure[np.argsort(risk)[-failure_count:]] = 1

    return pd.DataFrame(
        {
            "Type": types,
            "Air temperature [K]": air,
            "Process temperature [K]": process,
            "Rotational speed [rpm]": speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": wear,
            TARGET_COLUMN: failure,
        }
    )


class LoadingAndValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def _write(self, data: pd.DataFrame) -> Path:
        path = self.root / "processed.csv"
        data.to_csv(path, index=False)
        return path

    def test_missing_file_raises_with_etl_instruction(self) -> None:
        with self.assertRaises(FileNotFoundError) as context:
            load_data(self.root / "missing.csv")
        self.assertIn("scripts.etl", str(context.exception))

    def test_valid_data_loads_with_expected_columns(self) -> None:
        path = self._write(make_ml_data())
        loaded = load_data(path)
        self.assertEqual(list(loaded.columns), FEATURE_COLUMNS + [TARGET_COLUMN])
        self.assertEqual(len(loaded), 300)

    def test_missing_values_are_rejected(self) -> None:
        data = make_ml_data()
        data.loc[0, "Torque [Nm]"] = np.nan
        with self.assertRaises(ValueError):
            validate_data(data)

    def test_invalid_target_value_is_rejected(self) -> None:
        data = make_ml_data()
        data.loc[0, TARGET_COLUMN] = 2
        with self.assertRaises(ValueError):
            validate_data(data)

    def test_invalid_machine_type_is_rejected(self) -> None:
        data = make_ml_data()
        data.loc[0, "Type"] = "X"
        with self.assertRaises(ValueError):
            validate_data(data)

    def test_single_class_dataset_is_rejected(self) -> None:
        data = make_ml_data()
        data[TARGET_COLUMN] = 0
        with self.assertRaises(ValueError):
            validate_data(data)

    def test_non_numeric_feature_is_rejected(self) -> None:
        data = make_ml_data()
        data["Torque [Nm]"] = data["Torque [Nm]"].astype(object)
        data.loc[0, "Torque [Nm]"] = "bad"
        with self.assertRaises(TypeError):
            validate_data(data)


class SplitTests(unittest.TestCase):
    def test_split_is_stratified_and_reproducible(self) -> None:
        data = make_ml_data()
        config = MLConfig(test_size=0.20, random_state=42)

        first = split_data(data, config)
        second = split_data(data, config)

        self.assertEqual(len(first.X_train), 240)
        self.assertEqual(len(first.X_test), 60)
        self.assertEqual(first.y_train.value_counts().to_dict(), {0: 192, 1: 48})
        self.assertEqual(first.y_test.value_counts().to_dict(), {0: 48, 1: 12})
        self.assertTrue(
            np.array_equal(
                first.record_index_test, second.record_index_test
            )
        )
        self.assertTrue(first.y_train.equals(second.y_train))
        self.assertTrue(set(first.record_index_test).issubset(data.index))
        self.assertEqual(len(set(first.record_index_test)), 60)
        self.assertEqual(list(first.X_test.index), list(range(60)))


class PreprocessingTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = make_ml_data()
        self.split = split_data(self.data)

    def test_numeric_scaling_is_fitted_on_training_data_only(self) -> None:
        preprocessor = build_preprocessor(scale_numeric=True)
        preprocessor.fit(self.split.X_train)

        scaler = preprocessor.named_transformers_["numerical"]
        for column, fitted_mean in zip(
            NUMERIC_FEATURE_COLUMNS, scaler.mean_
        ):
            self.assertAlmostEqual(
                fitted_mean, self.split.X_train[column].mean(), places=10
            )
            self.assertNotAlmostEqual(
                fitted_mean, self.data[column].mean(), places=8
            )

    def test_tree_preprocessor_does_not_scale_numeric_features(self) -> None:
        preprocessor = build_preprocessor(scale_numeric=False)
        self.assertEqual(
            dict(
                (name, transformer)
                for name, transformer, _ in preprocessor.transformers
            )["numerical"],
            "passthrough",
        )

    def test_unknown_machine_type_is_ignored(self) -> None:
        preprocessor = build_preprocessor(scale_numeric=True)
        preprocessor.fit(self.split.X_train)
        transformed = preprocessor.transform(
            pd.DataFrame(
                [
                    {
                        "Type": "UNSEEN",
                        "Air temperature [K]": 298.0,
                        "Process temperature [K]": 308.0,
                        "Rotational speed [rpm]": 1500,
                        "Torque [Nm]": 40.0,
                        "Tool wear [min]": 10,
                    }
                ]
            )
        )
        self.assertEqual(transformed.shape, (1, 8))

    def test_pipelines_hold_preprocessing_and_classifier(self) -> None:
        models = build_models(MLConfig(n_estimators=10, n_jobs=1))
        self.assertEqual(set(models), set(MODEL_ORDER))
        for pipeline in models.values():
            self.assertEqual(
                list(pipeline.named_steps), ["preprocessor", "classifier"]
            )


class NoProbabilityClassifier(BaseEstimator):
    """Minimal predictor without probabilities for graceful-metric tests."""

    def fit(self, X: pd.DataFrame, y: pd.Series) -> "NoProbabilityClassifier":
        self.classes_ = np.array([0, 1])
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return np.zeros(len(X), dtype=int)


class EvaluationTests(unittest.TestCase):
    def test_metrics_are_none_when_probabilities_are_unavailable(self) -> None:
        data = make_ml_data()
        split = split_data(data)
        model = NoProbabilityClassifier().fit(split.X_train, split.y_train)

        evaluation = evaluate_model(
            model,
            split.X_test,
            split.y_test,
            threshold=0.5,
            model_key="constant",
            model_name="Constant",
        )

        self.assertIsNone(evaluation.metrics["roc_auc"])
        self.assertIsNone(evaluation.metrics["average_precision"])
        self.assertEqual(evaluation.metrics["recall"], 0.0)
        self.assertEqual(evaluation.confusion_matrix[0][0], 48)
        self.assertEqual(evaluation.confusion_matrix[1][0], 12)

    def test_invalid_threshold_is_rejected(self) -> None:
        data = make_ml_data()
        split = split_data(data)
        model = NoProbabilityClassifier().fit(split.X_train, split.y_train)
        with self.assertRaises(ValueError):
            evaluate_model(
                model, split.X_test, split.y_test, threshold=1.5
            )


class EndToEndTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.processed_path = self.root / "processed.csv"
        make_ml_data().to_csv(self.processed_path, index=False)
        self.config = MLConfig(
            test_size=0.20,
            random_state=42,
            cv_folds=3,
            n_estimators=20,
            n_jobs=1,
            classification_threshold=0.50,
            permutation_repeats=2,
        )

    def test_full_pipeline_generates_artifacts_and_loadable_model(self) -> None:
        output_dir = self.root / "outputs" / "ml"
        visualization_dir = self.root / "visualizations"
        model_dir = self.root / "models"
        processed_bytes = self.processed_path.read_bytes()

        result = run_machine_learning(
            processed_path=self.processed_path,
            output_dir=output_dir,
            visualization_dir=visualization_dir,
            model_dir=model_dir,
            config=self.config,
        )

        self.assertEqual(self.processed_path.read_bytes(), processed_bytes)
        self.assertIn(result.selected_model_key, MODEL_ORDER)
        self.assertNotEqual(result.selected_model_key, "dummy")

        comparison_path = output_dir / "model_comparison.csv"
        summary_path = output_dir / "evaluation_summary.json"
        predictions_path = output_dir / "test_predictions.csv"
        reports_path = output_dir / "classification_reports.txt"
        model_path = model_dir / "best_machine_failure_model.joblib"
        metadata_path = (
            model_dir / "best_machine_failure_model_metadata.json"
        )
        for path in [
            comparison_path,
            summary_path,
            predictions_path,
            reports_path,
            model_path,
            metadata_path,
        ]:
            self.assertTrue(path.is_file(), f"missing artifact: {path}")

        comparison = pd.read_csv(comparison_path)
        self.assertEqual(
            list(comparison.columns),
            [
                "Model",
                "Accuracy",
                "Precision",
                "Recall",
                "F1",
                "ROC-AUC",
                "Average Precision",
            ],
        )
        self.assertEqual(len(comparison), len(MODEL_ORDER))

        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.assertIn("cross_validation", summary)
        self.assertIn("test_metrics", summary)
        self.assertIn("selected_model", summary)
        self.assertEqual(
            summary["selected_model"]["key"], result.selected_model_key
        )
        self.assertEqual(summary["classification_threshold"], 0.50)

        predictions = pd.read_csv(predictions_path)
        self.assertEqual(
            list(predictions.columns),
            [
                "record_index",
                "actual_failure",
                "predicted_failure",
                "predicted_probability",
            ],
        )
        self.assertEqual(len(predictions), 60)
        self.assertTrue(predictions["record_index"].is_unique)
        self.assertTrue(
            predictions["predicted_probability"].between(0, 1).all()
        )
        self.assertTrue(predictions["actual_failure"].isin([0, 1]).all())
        self.assertTrue(predictions["predicted_failure"].isin([0, 1]).all())

        reports = reports_path.read_text(encoding="utf-8")
        self.assertIn("HELD-OUT TEST CLASSIFICATION REPORTS", reports)
        self.assertIn("MODEL: Logistic Regression", reports)
        self.assertIn("MODEL: Random Forest", reports)

        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        for key in [
            "selected_model",
            "model_parameters",
            "training_date",
            "random_state",
            "selected_evaluation_metrics",
            "feature_columns",
            "target_column",
            "classification_threshold",
        ]:
            self.assertIn(key, metadata)
        self.assertEqual(metadata["feature_columns"], FEATURE_COLUMNS)
        self.assertEqual(metadata["target_column"], TARGET_COLUMN)
        self.assertEqual(metadata["random_state"], 42)
        self.assertEqual(metadata["classification_threshold"], 0.50)

        loaded_pipeline = joblib.load(model_path)
        self.assertEqual(
            list(loaded_pipeline.named_steps),
            ["preprocessor", "classifier"],
        )
        loaded_data = load_data(self.processed_path)
        loaded_split = split_data(loaded_data, self.config)
        probabilities = loaded_pipeline.predict_proba(loaded_split.X_test)
        self.assertEqual(probabilities.shape[0], 60)
        self.assertEqual(probabilities.shape[1], 2)
        self.assertTrue(np.isfinite(probabilities).all())

        expected_visualizations = {
            "01_model_comparison.png",
            "02_confusion_matrices.png",
            "03_roc_curves.png",
            "04_precision_recall_curves.png",
            "05_precision_recall_f1_comparison.png",
            "06_tree_feature_importances.png",
            "07_selected_model_permutation_importance.png",
        }
        generated = {path.name for path in visualization_dir.iterdir()}
        self.assertEqual(generated, expected_visualizations)
        for path in visualization_dir.iterdir():
            self.assertGreater(path.stat().st_size, 1000)


class ConfigTests(unittest.TestCase):
    def test_invalid_configuration_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            MLConfig(test_size=0.0)
        with self.assertRaises(ValueError):
            MLConfig(cv_folds=1)
        with self.assertRaises(ValueError):
            MLConfig(n_jobs=0)
        with self.assertRaises(ValueError):
            MLConfig(classification_threshold=1.5)


def setUpModule() -> None:
    logging.disable(logging.CRITICAL)


def tearDownModule() -> None:
    logging.disable(logging.NOTSET)


if __name__ == "__main__":
    unittest.main()
