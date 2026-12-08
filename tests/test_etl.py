"""Focused tests for the ETL module.

All tests use temporary files and never modify the project's raw dataset.
Run with::

    python -m unittest discover -s tests -v
"""

from __future__ import annotations

import logging
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.etl import (
    EXPECTED_COLUMNS,
    FAILURE_MODE_COLUMNS,
    OUTPUT_COLUMNS,
    PROJECT_ROOT,
    TARGET_COLUMN,
    calculate_class_balance,
    clean_data,
    extract_data,
    resolve_project_path,
    run_etl,
    run_pipeline,
    select_ml_columns,
    transform_data,
    validate_columns,
    validate_data,
    validate_data_types,
    validate_domain_values,
)


def make_raw_data(n_rows: int = 40, failure_count: int = 5) -> pd.DataFrame:
    """Create a small valid AI4I-shaped dataset with both target classes."""
    if not 0 < failure_count < n_rows:
        raise ValueError("failure_count must be between 1 and n_rows - 1")
    types = ["L", "M", "H"]
    return pd.DataFrame(
        {
            "UDI": np.arange(1, n_rows + 1),
            "Product ID": [f"P{index:05d}" for index in range(1, n_rows + 1)],
            "Type": [types[index % len(types)] for index in range(n_rows)],
            "Air temperature [K]": [
                298.0 + (index % 20) * 0.02 for index in range(n_rows)
            ],
            "Process temperature [K]": [
                308.2 + (index % 20) * 0.02 for index in range(n_rows)
            ],
            "Rotational speed [rpm]": [
                1500 + (index % 50) for index in range(n_rows)
            ],
            "Torque [Nm]": [
                40.0 + (index % 10) * 0.5 for index in range(n_rows)
            ],
            "Tool wear [min]": [index % 200 for index in range(n_rows)],
            "Machine failure": [
                1 if index < failure_count else 0 for index in range(n_rows)
            ],
            "TWF": [0] * n_rows,
            "HDF": [0] * n_rows,
            "PWF": [0] * n_rows,
            "OSF": [0] * n_rows,
            "RNF": [0] * n_rows,
        }
    )


class ExtractionTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def test_missing_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            extract_data(self.root / "missing.csv")

    def test_empty_file_raises_runtime_error(self) -> None:
        path = self.root / "empty.csv"
        path.write_text("", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            extract_data(path)

    def test_header_only_file_raises_runtime_error(self) -> None:
        path = self.root / "header_only.csv"
        path.write_text(",".join(EXPECTED_COLUMNS) + "\n", encoding="utf-8")
        with self.assertRaises(RuntimeError):
            extract_data(path)

    def test_loads_valid_csv(self) -> None:
        data = make_raw_data()
        path = self.root / "raw.csv"
        data.to_csv(path, index=False)
        loaded = extract_data(path)
        self.assertEqual(loaded.shape, data.shape)
        self.assertEqual(list(loaded.columns), EXPECTED_COLUMNS)

    def test_relative_paths_resolve_against_project_root(self) -> None:
        resolved = resolve_project_path("data/raw/ai4i2020.csv")
        expected = (PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv").resolve()
        self.assertEqual(resolved, expected)


class ValidationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.data = make_raw_data(40, 5)

    def test_unexpected_columns_do_not_fail(self) -> None:
        self.data["Extra column"] = "value"
        validate_columns(self.data)

    def test_missing_expected_column_fails(self) -> None:
        with self.assertRaises(ValueError):
            validate_columns(self.data.drop(columns=["Torque [Nm]"]))

    def test_invalid_target_value_fails(self) -> None:
        self.data.loc[0, TARGET_COLUMN] = 2
        with self.assertRaises(ValueError):
            validate_data_types(self.data)

    def test_invalid_machine_type_fails(self) -> None:
        self.data.loc[0, "Type"] = "X"
        with self.assertRaises(ValueError):
            validate_data_types(self.data)

    def test_non_numeric_token_fails(self) -> None:
        self.data["Torque [Nm]"] = self.data["Torque [Nm]"].astype(object)
        self.data.loc[0, "Torque [Nm]"] = "not-a-number"
        with self.assertRaises(TypeError):
            validate_data_types(self.data)

    def test_out_of_domain_value_fails(self) -> None:
        self.data.loc[0, "Torque [Nm]"] = -1.0
        with self.assertRaises(ValueError):
            validate_domain_values(self.data)

    def test_validation_is_null_aware(self) -> None:
        self.data.loc[0, "Air temperature [K]"] = np.nan
        validate_data(self.data)  # Must not raise before missing handling.


class CleaningTests(unittest.TestCase):
    def test_missing_required_values_are_dropped_and_reported(self) -> None:
        data = make_raw_data(100, 4)
        data.loc[50, "Torque [Nm]"] = np.nan
        cleaned, stats = clean_data(data)

        self.assertEqual(len(cleaned), 99)
        self.assertEqual(stats.rows_dropped_missing, 1)
        self.assertEqual(stats.duplicates_removed, 0)
        self.assertEqual(stats.missing_counts["Torque [Nm]"], 1)
        self.assertEqual(stats.target_after.counts, {0: 95, 1: 4})

    def test_missing_excluded_column_does_not_remove_rows(self) -> None:
        data = make_raw_data(100, 4)
        data.loc[50, "TWF"] = np.nan
        cleaned, stats = clean_data(data)

        self.assertEqual(len(cleaned), 100)
        self.assertEqual(stats.rows_dropped_missing, 0)
        self.assertEqual(stats.missing_counts["TWF"], 1)

    def test_exact_duplicates_are_removed(self) -> None:
        data = make_raw_data(40, 5)
        duplicated = pd.concat(
            [data, data.iloc[[0]]], ignore_index=True
        )
        cleaned, stats = clean_data(duplicated)

        self.assertEqual(len(cleaned), 40)
        self.assertEqual(stats.duplicates_removed, 1)
        self.assertEqual(stats.processed_count, 40)

    def test_excessive_missing_fraction_aborts(self) -> None:
        data = make_raw_data(20, 3)
        data.loc[[5, 6], "Torque [Nm]"] = np.nan
        with self.assertRaises(ValueError):
            clean_data(data)

    def test_all_failure_rows_missing_aborts(self) -> None:
        data = make_raw_data(100, 4)
        data.loc[[0, 1, 2, 3], "Torque [Nm]"] = np.nan
        with self.assertRaises(ValueError):
            clean_data(data)

    def test_class_balance_metrics(self) -> None:
        balance = calculate_class_balance(
            pd.Series([0] * 90 + [1] * 10)
        )
        self.assertEqual(balance.counts, {0: 90, 1: 10})
        self.assertAlmostEqual(balance.percentages[0], 90.0)
        self.assertAlmostEqual(balance.percentages[1], 10.0)
        self.assertAlmostEqual(balance.minority_to_majority_ratio, 10 / 90)
        self.assertAlmostEqual(balance.majority_to_minority_ratio, 9.0)


class FeatureSelectionTests(unittest.TestCase):
    def test_feature_and_target_selection_excludes_leakage(self) -> None:
        data = make_raw_data(40, 5)
        selected = select_ml_columns(data)

        self.assertEqual(list(selected.columns), OUTPUT_COLUMNS)
        self.assertEqual(len(selected.columns), 7)
        self.assertNotIn("UDI", selected.columns)
        self.assertNotIn("Product ID", selected.columns)
        for column in FAILURE_MODE_COLUMNS:
            self.assertNotIn(column, selected.columns)
        self.assertEqual(int(selected[TARGET_COLUMN].sum()), 5)

    def test_transform_data_remains_callable(self) -> None:
        result = transform_data(make_raw_data(40, 5))
        self.assertIsInstance(result, pd.DataFrame)
        self.assertEqual(list(result.columns), OUTPUT_COLUMNS)
        self.assertEqual(len(result), 40)


class RunEtlTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def test_run_etl_writes_outputs_and_preserves_raw_data(self) -> None:
        raw_path = self.root / "raw.csv"
        output_path = self.root / "processed.csv"
        report_path = self.root / "reports" / "etl_quality_report.txt"
        make_raw_data(40, 5).to_csv(raw_path, index=False)
        raw_bytes_before = raw_path.read_bytes()

        result = run_etl(raw_path, output_path, report_path)

        self.assertTrue(output_path.is_file())
        self.assertTrue(report_path.is_file())
        self.assertEqual(raw_path.read_bytes(), raw_bytes_before)
        self.assertEqual(result.shape, (40, 7))

        written = pd.read_csv(output_path)
        self.assertEqual(list(written.columns), OUTPUT_COLUMNS)
        self.assertEqual(len(written), 40)
        self.assertEqual(int(written[TARGET_COLUMN].sum()), 5)

        report = report_path.read_text(encoding="utf-8")
        for phrase in [
            "ETL QUALITY REPORT",
            "Raw records:",
            "Processed records:",
            "TARGET DISTRIBUTION (PROCESSED)",
            "Minority-to-majority ratio",
            "PROCESSED COLUMN DATA TYPES",
        ]:
            self.assertIn(phrase, report)
        self.assertIn(str(report_path.resolve()), report)

    def test_run_pipeline_alias_remains_available(self) -> None:
        raw_path = self.root / "raw_alias.csv"
        output_path = self.root / "processed_alias.csv"
        report_path = self.root / "alias_report.txt"
        make_raw_data(40, 5).to_csv(raw_path, index=False)

        result = run_pipeline(raw_path, output_path, report_path)

        self.assertEqual(result.shape, (40, 7))
        self.assertTrue(output_path.is_file())
        self.assertTrue(report_path.is_file())


def setUpModule() -> None:
    logging.disable(logging.CRITICAL)


def tearDownModule() -> None:
    logging.disable(logging.NOTSET)


if __name__ == "__main__":
    unittest.main()
