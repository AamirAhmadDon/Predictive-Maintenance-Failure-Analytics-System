"""Focused tests for the EDA module.

Visualization tests write to a temporary directory and do not touch the
project's real ``visualizations/eda`` folder.
"""

from __future__ import annotations

import logging
import tempfile
import unittest
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

from scripts.eda import load_processed_data, run_eda


def make_processed_data(
    n_rows: int = 30, failure_count: int = 6
) -> pd.DataFrame:
    """Create a small processed dataset with both failure classes."""
    if not 0 < failure_count < n_rows:
        raise ValueError("failure_count must be between 1 and n_rows - 1")
    types = ["L", "M", "H"]
    return pd.DataFrame(
        {
            "Type": [types[index % len(types)] for index in range(n_rows)],
            "Air temperature [K]": [
                298.0 + (index % 10) * 0.05 for index in range(n_rows)
            ],
            "Process temperature [K]": [
                308.2 + (index % 10) * 0.05 for index in range(n_rows)
            ],
            "Rotational speed [rpm]": [
                1450 + (index % 60) for index in range(n_rows)
            ],
            "Torque [Nm]": [
                38.0 + (index % 12) * 0.8 for index in range(n_rows)
            ],
            "Tool wear [min]": [
                (index * 7) % 180 for index in range(n_rows)
            ],
            "Machine failure": [
                1 if index < failure_count else 0 for index in range(n_rows)
            ],
        }
    )


class EdaTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)

    def _write_processed(self, data: pd.DataFrame) -> Path:
        path = self.root / "processed.csv"
        data.to_csv(path, index=False)
        return path

    def test_missing_processed_file_raises(self) -> None:
        with self.assertRaises(FileNotFoundError):
            load_processed_data(self.root / "missing.csv")

    def test_missing_values_are_rejected(self) -> None:
        data = make_processed_data()
        data.loc[0, "Torque [Nm]"] = np.nan
        path = self._write_processed(data)
        with self.assertRaises(ValueError):
            load_processed_data(path)

    def test_run_eda_generates_all_twelve_visualizations(self) -> None:
        path = self._write_processed(make_processed_data())
        output_dir = self.root / "eda"

        generated = run_eda(path, output_dir)

        self.assertEqual(len(generated), 12)
        expected_names = {
            "01_failure_class_distribution.png",
            "02_machine_type_distribution.png",
            "03_air_temperature_distribution.png",
            "04_process_temperature_distribution.png",
            "05_rotational_speed_distribution.png",
            "06_torque_distribution.png",
            "07_tool_wear_distribution.png",
            "08_air_vs_process_temperature.png",
            "09_torque_vs_rotational_speed.png",
            "10_tool_wear_vs_failure.png",
            "11_feature_correlation_heatmap.png",
            "12_numeric_distributions_by_failure.png",
        }
        self.assertEqual({item.name for item in generated}, expected_names)
        for item in generated:
            self.assertTrue(item.is_file())
            self.assertGreater(item.stat().st_size, 1000)


def setUpModule() -> None:
    logging.disable(logging.CRITICAL)
    # These warnings originate inside seaborn 0.13 with matplotlib 3.11;
    # they do not affect the generated figures.
    warnings.filterwarnings(
        "ignore", message="vert: bool was deprecated.*"
    )
    warnings.filterwarnings(
        "ignore", message="The set_bad function will be deprecated.*"
    )


def tearDownModule() -> None:
    logging.disable(logging.NOTSET)


if __name__ == "__main__":
    unittest.main()
