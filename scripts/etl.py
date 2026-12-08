"""ETL pipeline for the AI4I 2020 Predictive Maintenance dataset.

Extract : load the raw CSV from ``data/raw/ai4i2020.csv``.
Transform: validate, de-duplicate, handle missing values, and drop
            identifier / failure-mode leakage columns.
Load     : write the ML-ready table to
           ``data/processed/machine_data_clean.csv``.

The raw dataset is never modified.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "machine_data_clean.csv"
)

TARGET_COLUMN = "Machine failure"

# Identifiers are not predictive features.
IDENTIFIER_COLUMNS = ["UDI", "Product ID"]

# Failure-mode indicators leak information about the target.
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

EXPECTED_COLUMNS = [
    "UDI",
    "Product ID",
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

NUMERIC_COLUMNS = [
    "UDI",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
]

LOGGER = logging.getLogger(__name__)


def configure_logging() -> None:
    """Configure console logging for the standalone ETL run."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def extract_data(csv_path: Path) -> pd.DataFrame:
    """Load the raw dataset and report its basic structure.

    Args:
        csv_path: Location of the unmodified raw dataset.

    Returns:
        The raw dataset as a DataFrame.

    Raises:
        FileNotFoundError: If the raw dataset file does not exist.
        RuntimeError: If the CSV cannot be parsed or is empty.
    """
    LOGGER.info("Extracting data from %s", csv_path.resolve())

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {csv_path}. Download the AI4I 2020 "
            "dataset from https://archive.ics.uci.edu/dataset/601/ai4i+2020"
            "+predictive+maintenance+dataset and place the CSV at "
            "data/raw/ai4i2020.csv."
        )

    try:
        data = pd.read_csv(csv_path)
    except (OSError, pd.errors.ParserError) as exc:
        raise RuntimeError(
            f"Could not read the raw dataset at {csv_path}: {exc}"
        ) from exc

    if data.empty:
        raise RuntimeError(f"The raw dataset at {csv_path} contains no rows.")

    LOGGER.info(
        "Dataset dimensions: %d rows x %d columns",
        data.shape[0],
        data.shape[1],
    )
    LOGGER.info("Columns and data types:\n%s", data.dtypes.to_string())
    LOGGER.info("First five records:\n%s", data.head(5).to_string())
    return data


def validate_columns(data: pd.DataFrame) -> None:
    """Ensure all expected columns are present.

    Unexpected extra columns are reported and later excluded from the
    ML-ready output.

    Raises:
        ValueError: If any expected column is missing.
    """
    missing = [
        column for column in EXPECTED_COLUMNS if column not in data.columns
    ]
    if missing:
        raise ValueError(
            "Raw dataset is missing expected columns: " + ", ".join(missing)
        )

    unexpected = [
        column for column in data.columns if column not in EXPECTED_COLUMNS
    ]
    if unexpected:
        LOGGER.warning(
            "Unexpected columns will be excluded from the output: %s",
            ", ".join(unexpected),
        )

    LOGGER.info(
        "Column validation passed: all %d expected columns present.",
        len(EXPECTED_COLUMNS),
    )


def validate_data_types(data: pd.DataFrame) -> None:
    """Check that columns have the types required by the pipeline.

    Raises:
        TypeError: If a numeric column is not numeric or if the target is
            not binary.
    """
    non_numeric = [
        column
        for column in NUMERIC_COLUMNS
        if not pd.api.types.is_numeric_dtype(data[column])
    ]
    if non_numeric:
        raise TypeError(
            "Expected numeric columns have non-numeric types: "
            + ", ".join(non_numeric)
        )

    if not (
        pd.api.types.is_string_dtype(data["Type"])
        or isinstance(data["Type"].dtype, pd.CategoricalDtype)
    ):
        raise TypeError("Expected 'Type' to be a categorical/string column.")

    invalid_target = ~data[TARGET_COLUMN].isin([0, 1])
    if invalid_target.any():
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' must contain only 0 and 1."
        )

    LOGGER.info("Data type checks passed.")


def handle_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """Drop records with missing values and log the missing-value report.

    Strategy: complete-case filtering. Any row with a missing value in an
    expected column is removed. No values are imputed or synthesized, which
    keeps this milestone's output traceable to the raw observations.

    Args:
        data: Raw dataset.

    Returns:
        Dataset without rows containing missing values.

    Raises:
        ValueError: If filtering removes every record.
    """
    missing_counts = data[EXPECTED_COLUMNS].isna().sum()
    total_missing = int(missing_counts.sum())
    if total_missing:
        LOGGER.warning(
            "Missing values detected (%d cells); dropping affected rows. "
            "Per-column counts:\n%s",
            total_missing,
            missing_counts[missing_counts > 0].to_string(),
        )
    else:
        LOGGER.info("Missing-value inspection: no missing values found.")

    cleaned = data.dropna(subset=EXPECTED_COLUMNS)
    dropped = len(data) - len(cleaned)
    if dropped:
        LOGGER.warning("Dropped %d row(s) with missing values.", dropped)

    if cleaned.empty:
        raise ValueError(
            "All records were removed while handling missing values."
        )

    return cleaned


def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate records, keeping the first occurrence.

    Rows that merely share sensor readings but have different identifiers are
    retained, since they can represent distinct observations.

    Args:
        data: Dataset after missing-value handling.

    Returns:
        Dataset without exact duplicate rows.
    """
    duplicate_count = int(data.duplicated().sum())
    if duplicate_count:
        LOGGER.warning(
            "Duplicate inspection: %d exact duplicate row(s) found; "
            "keeping the first occurrence.",
            duplicate_count,
        )
        data = data.drop_duplicates(keep="first")
    else:
        LOGGER.info("Duplicate inspection: no duplicate records found.")

    LOGGER.info("Remaining records after de-duplication: %d", len(data))
    return data


def select_ml_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Select feature and target columns and exclude leaked information.

    ``UDI`` and ``Product ID`` are identifiers, while ``TWF``, ``HDF``,
    ``PWF``, ``OSF``, and ``RNF`` are failure-mode indicators that leak
    information about ``Machine failure``.

    Args:
        data: De-duplicated dataset.

    Returns:
        Dataset containing only ``Type``, the numerical sensor measurements,
        and ``Machine failure``.
    """
    excluded = IDENTIFIER_COLUMNS + FAILURE_MODE_COLUMNS
    LOGGER.info(
        "Excluding identifier and failure-mode columns: %s",
        ", ".join(excluded),
    )

    selected_columns = FEATURE_COLUMNS + [TARGET_COLUMN]
    cleaned = data.loc[:, selected_columns].reset_index(drop=True)

    target_counts = cleaned[TARGET_COLUMN].value_counts().sort_index()
    LOGGER.info(
        "Target distribution ('%s'):\n%s",
        TARGET_COLUMN,
        target_counts.to_string(),
    )
    LOGGER.info(
        "Final ML-ready columns (%d): %s",
        len(cleaned.columns),
        ", ".join(cleaned.columns),
    )
    return cleaned


def transform_data(data: pd.DataFrame) -> pd.DataFrame:
    """Run all transformation steps on the raw dataset.

    Args:
        data: Raw dataset returned by :func:`extract_data`.

    Returns:
        Cleaned, ML-ready dataset.
    """
    LOGGER.info("Starting transformation step.")
    validate_columns(data)
    data = handle_missing_values(data)
    data = remove_duplicates(data)
    validate_data_types(data)
    cleaned = select_ml_columns(data)
    LOGGER.info(
        "Transformation complete: %d rows x %d columns.",
        cleaned.shape[0],
        cleaned.shape[1],
    )
    return cleaned


def load_data(data: pd.DataFrame, output_path: Path) -> None:
    """Write the processed dataset, creating the output directory if needed.

    Args:
        data: ML-ready dataset.
        output_path: Destination CSV path.

    Raises:
        OSError: If the output directory or file cannot be written.
    """
    LOGGER.info("Loading transformed data to %s", output_path.resolve())
    try:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(output_path, index=False)
    except OSError as exc:
        raise OSError(
            f"Could not write the processed dataset to {output_path}: {exc}"
        ) from exc

    size_kb = output_path.stat().st_size / 1024
    LOGGER.info(
        "Saved %d rows x %d columns (%.1f KB).",
        data.shape[0],
        data.shape[1],
        size_kb,
    )


def run_pipeline(
    raw_path: Path = RAW_DATA_PATH,
    output_path: Path = PROCESSED_DATA_PATH,
) -> None:
    """Execute the extract, transform, and load steps.

    Args:
        raw_path: Path to the raw dataset.
        output_path: Path for the processed dataset.
    """
    LOGGER.info("ETL pipeline started.")
    raw_data = extract_data(raw_path)
    clean_data = transform_data(raw_data)
    load_data(clean_data, output_path)
    LOGGER.info("ETL pipeline completed successfully.")


def main() -> int:
    """Run the ETL pipeline and return a process exit code."""
    configure_logging()
    try:
        run_pipeline()
    except FileNotFoundError as exc:
        LOGGER.error("%s", exc)
        return 1
    except Exception:
        LOGGER.exception("ETL pipeline failed with an unexpected error.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
