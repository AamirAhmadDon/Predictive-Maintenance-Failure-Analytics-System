"""ETL pipeline for the AI4I 2020 Predictive Maintenance dataset.

Extract  : load the raw CSV from ``data/raw/ai4i2020.csv``.
Transform: validate, clean, de-duplicate, and select the ML-ready columns.
Load     : write ``data/processed/machine_data_clean.csv`` and the ETL
           quality report at ``outputs/etl/etl_quality_report.txt``.

The raw dataset is only ever read; it is never modified.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_DATA_PATH = PROJECT_ROOT / "data" / "raw" / "ai4i2020.csv"
PROCESSED_DATA_PATH = (
    PROJECT_ROOT / "data" / "processed" / "machine_data_clean.csv"
)
QUALITY_REPORT_PATH = (
    PROJECT_ROOT / "outputs" / "etl" / "etl_quality_report.txt"
)

TARGET_COLUMN = "Machine failure"
TYPE_COLUMN = "Type"

IDENTIFIER_COLUMNS = ["UDI", "Product ID"]
FAILURE_MODE_COLUMNS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
EXCLUDED_COLUMNS = IDENTIFIER_COLUMNS + FAILURE_MODE_COLUMNS

FEATURE_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]
OUTPUT_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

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

# Columns that must be present and usable for the ML-ready output.
REQUIRED_COLUMNS = FEATURE_COLUMNS + [TARGET_COLUMN]

NUMERIC_COLUMNS = [
    "UDI",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    TARGET_COLUMN,
    *FAILURE_MODE_COLUMNS,
]

MEASUREMENT_COLUMNS = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
]

ALLOWED_MACHINE_TYPES = {"L", "M", "H"}

# Sensible physical/domain bounds for the AI4I 2020 measurements. These are
# deliberately wider than the observed data so real variation is accepted.
DOMAIN_RANGES: dict[str, tuple[float, float]] = {
    "Air temperature [K]": (250.0, 350.0),
    "Process temperature [K]": (250.0, 400.0),
    "Rotational speed [rpm]": (1.0, 10_000.0),
    "Torque [Nm]": (0.0, 200.0),
    "Tool wear [min]": (0.0, 10_000.0),
}

# Safety thresholds: refuse to emit a materially distorted dataset.
MAX_MISSING_ROW_FRACTION = 0.05
MIN_MINORITY_RETENTION = 0.80
MINORITY_RETENTION_WARNING = 0.95

LOGGER = logging.getLogger(__name__)


@dataclass(frozen=True)
class ClassBalance:
    """Summary of a binary target distribution."""

    counts: dict[int, int]
    percentages: dict[int, float]
    minority_class: int | None
    majority_class: int | None
    minority_to_majority_ratio: float | None
    majority_to_minority_ratio: float | None


@dataclass(frozen=True)
class CleaningStats:
    """Record-level statistics collected during cleaning."""

    raw_count: int
    rows_dropped_missing: int
    duplicates_removed: int
    processed_count: int
    missing_counts: dict[str, int]
    target_before: ClassBalance
    target_after: ClassBalance

    @property
    def total_removed(self) -> int:
        """Total number of raw rows not present in the processed output."""
        return self.raw_count - self.processed_count


def configure_logging() -> None:
    """Configure consistent console logging for standalone runs."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


def resolve_project_path(path: Path | str) -> Path:
    """Resolve a path relative to the project root, not the current directory."""
    candidate = Path(path).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def calculate_class_balance(target: pd.Series) -> ClassBalance:
    """Return counts, percentages and imbalance ratios for a target column.

    Missing target values are ignored. The minority and majority classes are
    determined by their record counts; for a tie, class 1 is treated as the
    minority (the event class in this project).
    """
    values = target.dropna()
    if values.empty:
        raise ValueError("Target column contains no non-missing values.")

    count_series = values.value_counts().sort_index()
    counts = {int(label): int(count) for label, count in count_series.items()}
    total = sum(counts.values())
    percentages = {
        label: (count / total) * 100.0 for label, count in counts.items()
    }

    if len(counts) == 1:
        only_class = next(iter(counts))
        return ClassBalance(
            counts=counts,
            percentages=percentages,
            minority_class=only_class,
            majority_class=only_class,
            minority_to_majority_ratio=None,
            majority_to_minority_ratio=None,
        )

    majority_class = max(counts, key=counts.__getitem__)
    minority_class = min(counts, key=counts.__getitem__)
    if counts[minority_class] == counts[majority_class]:
        minority_class, majority_class = 1, 0

    minority_ratio = counts[minority_class] / counts[majority_class]
    return ClassBalance(
        counts=counts,
        percentages=percentages,
        minority_class=minority_class,
        majority_class=majority_class,
        minority_to_majority_ratio=minority_ratio,
        majority_to_minority_ratio=1.0 / minority_ratio,
    )


def _check_minority_preserved(
    before: ClassBalance,
    after: ClassBalance,
    stage: str,
) -> None:
    """Fail or warn if cleaning disproportionately removed the failure class."""
    if 1 not in before.counts:
        return

    retained = after.counts.get(1, 0)
    retention = retained / before.counts[1]
    if retained == 0:
        raise ValueError(
            f"{stage} removed every record of the minority failure class "
            "(Machine failure = 1); aborting to avoid a single-class dataset."
        )
    if retention < MIN_MINORITY_RETENTION:
        raise ValueError(
            f"{stage} retained only {retention:.1%} of failure records "
            f"(threshold: {MIN_MINORITY_RETENTION:.0%}); aborting because the "
            "dataset would be materially distorted."
        )
    if retention < MINORITY_RETENTION_WARNING:
        LOGGER.warning(
            "%s retained %.1f%% of failure records; review the missing-value "
            "pattern before relying on this dataset.",
            stage,
            retention * 100.0,
        )


def extract_data(csv_path: Path | str = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the raw CSV and report its structure.

    Args:
        csv_path: Location of the unmodified raw dataset.

    Returns:
        The raw dataset as a DataFrame.

    Raises:
        FileNotFoundError: If the source file does not exist.
        PermissionError: If the source file is not readable.
        RuntimeError: If the CSV is empty, malformed, or cannot be decoded.
    """
    source = resolve_project_path(csv_path)
    LOGGER.info("Extracting raw dataset from %s", source)

    if not source.is_file():
        raise FileNotFoundError(
            f"Raw dataset not found at {source}. Download the AI4I 2020 "
            "dataset from https://archive.ics.uci.edu/dataset/601/ai4i+2020"
            "+predictive+maintenance+dataset and place the CSV at "
            "data/raw/ai4i2020.csv."
        )
    if not os.access(source, os.R_OK):
        raise PermissionError(f"Raw dataset is not readable: {source}")

    try:
        data = pd.read_csv(source)
    except pd.errors.EmptyDataError as exc:
        raise RuntimeError(f"Raw dataset is empty: {source}") from exc
    except pd.errors.ParserError as exc:
        raise RuntimeError(
            f"Raw dataset is malformed and could not be parsed: {source}: {exc}"
        ) from exc
    except UnicodeDecodeError as exc:
        raise RuntimeError(
            f"Raw dataset is not valid UTF-8 text: {source}: {exc}"
        ) from exc
    except OSError as exc:
        raise RuntimeError(
            f"Could not read the raw dataset at {source}: {exc}"
        ) from exc

    if data.empty:
        raise RuntimeError(
            f"Raw dataset at {source} contains no data rows."
        )

    LOGGER.info(
        "Raw dataset dimensions: %d rows x %d columns",
        data.shape[0],
        data.shape[1],
    )
    LOGGER.info(
        "Raw dataset columns: %s", ", ".join(map(str, data.columns))
    )
    LOGGER.info("Raw dataset data types:\n%s", data.dtypes.to_string())
    return data


def validate_columns(data: pd.DataFrame) -> None:
    """Ensure expected columns exist and required columns hold data.

    Unexpected extra columns are reported and excluded later; they do not
    cause the pipeline to fail.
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
            ", ".join(map(str, unexpected)),
        )

    empty_required = [
        column
        for column in REQUIRED_COLUMNS
        if column in data.columns and data[column].isna().all()
    ]
    if empty_required:
        raise ValueError(
            "Required columns contain no usable values: "
            + ", ".join(empty_required)
        )

    LOGGER.info(
        "Column validation passed: all %d expected columns present.",
        len(EXPECTED_COLUMNS),
    )


def validate_data_types(data: pd.DataFrame) -> None:
    """Validate dtypes and values without dropping or coercing any records.

    Missing values are allowed at this stage; they are handled explicitly by
    the cleaning step. Non-null malformed values are always reported here.
    """
    non_numeric = [
        column
        for column in NUMERIC_COLUMNS
        if not pd.api.types.is_numeric_dtype(data[column])
    ]
    if non_numeric:
        details: list[str] = []
        for column in non_numeric:
            series = data[column]
            converted = pd.to_numeric(series, errors="coerce")
            invalid_mask = series.notna() & converted.isna()
            examples = series.loc[invalid_mask].astype(str).unique()[:3]
            if examples.size:
                details.append(
                    f"{column} (invalid values such as "
                    + ", ".join(repr(value) for value in examples)
                    + ")"
                )
            else:
                details.append(f"{column} (dtype {series.dtype})")
        raise TypeError(
            "Expected numeric columns have non-numeric dtypes: "
            + "; ".join(details)
        )

    for column in NUMERIC_COLUMNS:
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        finite = np.isfinite(values.to_numpy(dtype=float))
        if not finite.all():
            invalid_count = int((~finite).sum())
            raise ValueError(
                f"Numeric column '{column}' contains {invalid_count} "
                "infinite value(s)."
            )

    type_series = data[TYPE_COLUMN]
    if not (
        pd.api.types.is_string_dtype(type_series)
        or isinstance(type_series.dtype, pd.CategoricalDtype)
    ):
        raise TypeError("Expected 'Type' to be a categorical/string column.")

    valid_types = type_series.dropna()
    invalid_types = valid_types[~valid_types.isin(ALLOWED_MACHINE_TYPES)]
    if not invalid_types.empty:
        examples = ", ".join(
            repr(value) for value in invalid_types.unique()[:5]
        )
        raise ValueError(
            f"Column 'Type' contains {len(invalid_types)} invalid value(s); "
            f"allowed values are L, M, H. Found: {examples}"
        )

    target = data[TARGET_COLUMN].dropna()
    invalid_target = target[~target.isin([0, 1])]
    if not invalid_target.empty:
        examples = ", ".join(
            repr(value) for value in invalid_target.unique()[:5]
        )
        raise ValueError(
            f"Target column '{TARGET_COLUMN}' must contain only 0 and 1; "
            f"found {len(invalid_target)} invalid value(s): {examples}"
        )

    for column in FAILURE_MODE_COLUMNS:
        values = data[column].dropna()
        invalid = values[~values.isin([0, 1])]
        if not invalid.empty:
            LOGGER.warning(
                "Excluded failure-mode column '%s' contains %d non-binary "
                "value(s); it will not be used in the output.",
                column,
                len(invalid),
            )

    LOGGER.info("Data type and value checks passed (null-aware).")


def validate_domain_values(data: pd.DataFrame) -> None:
    """Check numeric measurements against sensible domain bounds."""
    failures: list[str] = []
    for column, (lower, upper) in DOMAIN_RANGES.items():
        values = pd.to_numeric(data[column], errors="coerce").dropna()
        invalid = values[(values < lower) | (values > upper)]
        if not invalid.empty:
            failures.append(
                f"{column}: {len(invalid)} value(s) outside "
                f"[{lower:g}, {upper:g}] "
                f"(observed min={values.min():g}, max={values.max():g})"
            )
        else:
            LOGGER.info(
                "Observed range for %s: %g to %g",
                column,
                values.min(),
                values.max(),
            )

    if failures:
        raise ValueError(
            "Domain validation failed:\n" + "\n".join(failures)
        )
    LOGGER.info("Domain range checks passed for numeric measurements.")


def validate_data(data: pd.DataFrame) -> None:
    """Run all structural, type, and domain validation checks."""
    LOGGER.info("Starting validation step.")
    validate_columns(data)
    validate_data_types(data)
    validate_domain_values(data)
    LOGGER.info("Validation step complete.")


def inspect_missing_values(data: pd.DataFrame) -> dict[str, int]:
    """Log and return per-column missing-value counts."""
    counts_series = data.isna().sum()
    missing_counts = {
        str(column): int(count) for column, count in counts_series.items()
    }
    total_missing = sum(missing_counts.values())

    if total_missing:
        LOGGER.warning(
            "Missing-value inspection: %d missing cell(s) found.",
            total_missing,
        )
        for column, count in missing_counts.items():
            if count:
                LOGGER.warning("  %s: %d missing value(s)", column, count)
    else:
        LOGGER.info("Missing-value inspection: no missing values found.")

    return missing_counts


def handle_missing_values(data: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with missing required values using complete-case filtering.

    The strategy is explicit: no imputation or synthetic values are used.
    Rows missing only in excluded columns are retained because those columns
    never enter the model output. The pipeline aborts if more than 5% of rows
    would be removed or if the failure class would be materially depleted.
    """
    rows_before = len(data)
    missing_required_mask = data[REQUIRED_COLUMNS].isna().any(axis=1)
    rows_with_missing_required = int(missing_required_mask.sum())

    excluded_with_missing = [
        column
        for column in data.columns
        if column not in REQUIRED_COLUMNS and data[column].isna().any()
    ]
    if excluded_with_missing:
        LOGGER.info(
            "Missing values in excluded columns do not remove rows: %s",
            ", ".join(map(str, excluded_with_missing)),
        )

    if rows_with_missing_required == 0:
        LOGGER.info(
            "No rows contain missing values in required columns; "
            "no records removed."
        )
        return data

    cleaned = data.loc[~missing_required_mask].copy()
    dropped = rows_before - len(cleaned)
    fraction = dropped / rows_before
    LOGGER.warning(
        "Dropped %d row(s) (%.2f%%) with missing values in required columns.",
        dropped,
        fraction * 100.0,
    )

    if fraction > MAX_MISSING_ROW_FRACTION:
        raise ValueError(
            f"Missing-value handling would remove {dropped} of {rows_before} "
            f"rows ({fraction:.1%}), exceeding the "
            f"{MAX_MISSING_ROW_FRACTION:.0%} safety threshold. Aborting "
            "instead of producing a materially distorted dataset."
        )
    if cleaned.empty:
        raise ValueError(
            "All records were removed while handling missing values."
        )

    before_balance = calculate_class_balance(data[TARGET_COLUMN])
    after_balance = calculate_class_balance(cleaned[TARGET_COLUMN])
    _check_minority_preserved(
        before_balance, after_balance, "Missing-value handling"
    )

    return cleaned.reset_index(drop=True)


def remove_duplicates(data: pd.DataFrame) -> pd.DataFrame:
    """Remove exact duplicate records, keeping the first occurrence.

    Exact duplicates are rows identical across every raw column. Rows that
    share sensor readings but have different identifiers are retained.
    """
    duplicate_count = int(data.duplicated().sum())
    if duplicate_count:
        fraction = duplicate_count / len(data)
        LOGGER.warning(
            "Duplicate inspection: %d exact duplicate row(s) (%.2f%%) "
            "found; keeping the first occurrence.",
            duplicate_count,
            fraction * 100.0,
        )
        data = data.drop_duplicates(keep="first").reset_index(drop=True)
    else:
        LOGGER.info("Duplicate inspection: no exact duplicate records found.")

    LOGGER.info("Remaining records after de-duplication: %d", len(data))
    return data


def clean_data(data: pd.DataFrame) -> tuple[pd.DataFrame, CleaningStats]:
    """Clean validated data and return the result plus record statistics."""
    LOGGER.info("Starting cleaning step.")
    rows_before = len(data)
    missing_counts = inspect_missing_values(data)
    target_before = calculate_class_balance(data[TARGET_COLUMN])

    cleaned = handle_missing_values(data)
    rows_dropped_missing = rows_before - len(cleaned)

    rows_before_dedup = len(cleaned)
    cleaned = remove_duplicates(cleaned)
    duplicates_removed = rows_before_dedup - len(cleaned)

    target_after = calculate_class_balance(cleaned[TARGET_COLUMN])
    if len(target_after.counts) < 2:
        raise ValueError(
            "Cleaned dataset contains only one target class; aborting to "
            "avoid producing a dataset unsuitable for classification."
        )

    if 1 in target_before.counts:
        final_retention = (
            target_after.counts.get(1, 0) / target_before.counts[1]
        )
        if final_retention < MINORITY_RETENTION_WARNING:
            LOGGER.warning(
                "Final failure-class retention versus the raw dataset is "
                "%.1f%%. Review missing values and duplicate removal before "
                "relying on this dataset.",
                final_retention * 100.0,
            )

    stats = CleaningStats(
        raw_count=rows_before,
        rows_dropped_missing=rows_dropped_missing,
        duplicates_removed=duplicates_removed,
        processed_count=len(cleaned),
        missing_counts=missing_counts,
        target_before=target_before,
        target_after=target_after,
    )
    LOGGER.info(
        "Cleaning complete: %d raw records -> %d processed records "
        "(%d removed).",
        stats.raw_count,
        stats.processed_count,
        stats.total_removed,
    )
    return cleaned, stats


def select_ml_columns(data: pd.DataFrame) -> pd.DataFrame:
    """Select the six features and the target, excluding leakage columns."""
    LOGGER.info(
        "Excluding identifier and failure-mode columns: %s",
        ", ".join(EXCLUDED_COLUMNS),
    )
    cleaned = data.loc[:, OUTPUT_COLUMNS].reset_index(drop=True)

    leaked = [column for column in EXCLUDED_COLUMNS if column in cleaned]
    if leaked:  # Defensive guard: should be impossible after explicit selection.
        raise AssertionError(
            "Leakage columns reached the output: " + ", ".join(leaked)
        )

    target_counts = cleaned[TARGET_COLUMN].value_counts().sort_index()
    LOGGER.info(
        "Processed target distribution ('%s'):\n%s",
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
    """Validate, clean, and select columns from a raw DataFrame.

    This function preserves the original public helper for callers that only
    need the cleaned DataFrame. Use :func:`clean_data` when cleaning
    statistics are also required.
    """
    validate_data(data)
    cleaned, _ = clean_data(data)
    return select_ml_columns(cleaned)


def load_data(data: pd.DataFrame, output_path: Path | str) -> Path:
    """Write the processed dataset, creating its directory when needed."""
    destination = resolve_project_path(output_path)
    LOGGER.info("Loading processed data to %s", destination)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(destination, index=False)
    except OSError as exc:
        raise OSError(
            f"Could not write the processed dataset to {destination}: {exc}"
        ) from exc

    size_kb = destination.stat().st_size / 1024
    LOGGER.info(
        "Saved %d rows x %d columns (%.1f KB).",
        data.shape[0],
        data.shape[1],
        size_kb,
    )
    return destination


def _format_target_section(balance: ClassBalance) -> list[str]:
    """Format target counts, percentages and imbalance ratios."""
    lines: list[str] = []
    for label, count in balance.counts.items():
        name = "No failure" if label == 0 else "Failure" if label == 1 else f"Class {label}"
        lines.append(
            f"  {name} ({label}): {count:,} "
            f"({balance.percentages[label]:.2f}%)"
        )

    if (
        balance.minority_to_majority_ratio is not None
        and balance.majority_to_minority_ratio is not None
    ):
        lines.append(
            "  Minority-to-majority ratio: "
            f"{balance.minority_to_majority_ratio:.4f} "
            f"(1 minority record per "
            f"{balance.majority_to_minority_ratio:.2f} majority records)"
        )
        lines.append(
            f"  Minority class: {balance.minority_class}; "
            f"majority class: {balance.majority_class}"
        )
    else:
        lines.append("  Minority-to-majority ratio: n/a (single-class target)")
    return lines


def build_quality_report(
    raw_data: pd.DataFrame,
    processed_data: pd.DataFrame,
    stats: CleaningStats,
    raw_path: Path | str,
    output_path: Path | str,
    report_path: Path | str = QUALITY_REPORT_PATH,
) -> str:
    """Build a readable plain-text ETL quality report."""
    raw_columns = list(raw_data.columns)
    unexpected_columns = [
        column for column in raw_columns if column not in EXPECTED_COLUMNS
    ]
    removed_fraction = (
        stats.total_removed / stats.raw_count if stats.raw_count else 0.0
    )

    lines: list[str] = [
        "ETL QUALITY REPORT",
        "=" * 80,
        f"Generated: {datetime.now().astimezone().isoformat(timespec='seconds')}",
        f"Project root: {PROJECT_ROOT}",
        f"Source dataset: {resolve_project_path(raw_path)}",
        f"Processed dataset: {resolve_project_path(output_path)}",
        "",
        "RECORD COUNTS",
        "-" * 80,
        f"Raw records:              {stats.raw_count:,}",
        f"Processed records:        {stats.processed_count:,}",
        f"Removed records:          {stats.total_removed:,} "
        f"({removed_fraction:.2%})",
        f"  Missing-value removal:  {stats.rows_dropped_missing:,}",
        f"  Exact duplicates:       {stats.duplicates_removed:,}",
        "",
        "MISSING VALUES",
        "-" * 80,
        "Per-column missing counts (raw dataset):",
    ]
    for column, count in stats.missing_counts.items():
        lines.append(f"  {column:<32} {count:>6}")
    lines.extend(
        [
            f"  {'TOTAL':<32} {sum(stats.missing_counts.values()):>6}",
            "Strategy: complete-case filtering on required feature/target",
            "columns; no imputation or synthetic values. Missing values in",
            "excluded identifier/failure-mode columns do not remove rows.",
            "",
            "DUPLICATES",
            "-" * 80,
            f"Exact duplicate records removed: {stats.duplicates_removed:,}",
            "",
            "VALIDATION",
            "-" * 80,
            "All expected columns present: yes",
            "Numeric dtypes and finite values: valid",
            f"Target values restricted to 0/1: yes",
            f"Type values restricted to L/M/H: yes",
            "Domain range checks: passed",
            "Unexpected columns: "
            + (", ".join(map(str, unexpected_columns)) if unexpected_columns else "none"),
            "",
            "FEATURE SELECTION",
            "-" * 80,
            f"Final feature columns ({len(FEATURE_COLUMNS)}):",
        ]
    )
    for column in FEATURE_COLUMNS:
        lines.append(f"  - {column}")
    lines.extend(
        [
            f"Target column: {TARGET_COLUMN}",
            "Excluded identifiers: " + ", ".join(IDENTIFIER_COLUMNS),
            "Excluded failure-mode columns (leakage prevention): "
            + ", ".join(FAILURE_MODE_COLUMNS),
            "No encoding, scaling, or train/test splitting was performed.",
            "",
            "TARGET DISTRIBUTION (RAW, NON-MISSING)",
            "-" * 80,
            *_format_target_section(stats.target_before),
            "",
            "TARGET DISTRIBUTION (PROCESSED)",
            "-" * 80,
            *_format_target_section(stats.target_after),
            "",
            "CLASS IMBALANCE",
            "-" * 80,
            f"Failure class share: "
            f"{stats.target_after.percentages.get(1, 0.0):.2f}%",
            "No resampling or balancing was applied in the ETL stage.",
            "",
            "OBSERVED MEASUREMENT RANGES (PROCESSED)",
            "-" * 80,
        ]
    )
    for column in MEASUREMENT_COLUMNS:
        values = processed_data[column]
        lines.append(
            f"  {column:<32} {values.min():>10.2f} to {values.max():>10.2f}"
        )

    lines.extend(
        [
            "",
            "PROCESSED COLUMN DATA TYPES",
            "-" * 80,
            processed_data.dtypes.to_string(),
            "",
            "OUTPUTS",
            "-" * 80,
            f"Processed CSV: {resolve_project_path(output_path)}",
            f"Quality report: {resolve_project_path(report_path)}",
            "",
            "NOTES",
            "-" * 80,
            "- The raw dataset was read only and left unchanged.",
            "- Cleaning preserves both target classes and reports any loss.",
            "- This report describes data quality, not causal relationships.",
            "",
        ]
    )
    return "\n".join(lines)


def write_quality_report(report: str, report_path: Path | str) -> Path:
    """Write the ETL quality report and return its resolved path."""
    destination = resolve_project_path(report_path)
    try:
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(report, encoding="utf-8")
    except OSError as exc:
        raise OSError(
            f"Could not write the ETL quality report to {destination}: {exc}"
        ) from exc

    LOGGER.info("ETL quality report written to %s", destination)
    return destination


def run_etl(
    raw_path: Path | str = RAW_DATA_PATH,
    output_path: Path | str = PROCESSED_DATA_PATH,
    report_path: Path | str = QUALITY_REPORT_PATH,
) -> pd.DataFrame:
    """Execute the full extract, transform, and load pipeline.

    Args:
        raw_path: Path to the raw AI4I CSV.
        output_path: Destination for the processed CSV.
        report_path: Destination for the plain-text quality report.

    Returns:
        The processed DataFrame that was written to ``output_path``.
    """
    source = resolve_project_path(raw_path)
    destination = resolve_project_path(output_path)
    report_destination = resolve_project_path(report_path)

    LOGGER.info("ETL pipeline started.")
    raw_data = extract_data(source)
    validate_data(raw_data)
    cleaned_data, stats = clean_data(raw_data)
    processed_data = select_ml_columns(cleaned_data)
    load_data(processed_data, destination)
    report = build_quality_report(
        raw_data,
        processed_data,
        stats,
        source,
        destination,
        report_destination,
    )
    write_quality_report(report, report_destination)
    LOGGER.info("ETL pipeline completed successfully.")
    return processed_data


def run_pipeline(
    raw_path: Path | str = RAW_DATA_PATH,
    output_path: Path | str = PROCESSED_DATA_PATH,
    report_path: Path | str = QUALITY_REPORT_PATH,
) -> pd.DataFrame:
    """Backward-compatible wrapper around :func:`run_etl`."""
    return run_etl(raw_path, output_path, report_path)


def main() -> int:
    """Run the ETL pipeline and return a process exit code."""
    configure_logging()
    try:
        run_etl()
    except OSError as exc:
        LOGGER.error("ETL pipeline stopped due to a file-system error: %s", exc)
        return 1
    except (ValueError, TypeError, RuntimeError) as exc:
        LOGGER.error("ETL pipeline stopped due to a data error: %s", exc)
        return 1
    except Exception:
        LOGGER.exception("ETL pipeline failed with an unexpected error.")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
