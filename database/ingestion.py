
"""Transactional ingestion of sensor readings and ML artifacts into PostgreSQL."""

from __future__ import annotations

import hashlib
import json
import logging
from pathlib import Path

import pandas as pd
from psycopg.types.json import Jsonb

from database.connection import get_connection

PROJECT_ROOT = Path(__file__).resolve().parents[1]

DATASET_FILE = PROJECT_ROOT / "data" / "processed" / "machine_data_clean.csv"
PREDICTIONS_FILE = PROJECT_ROOT / "outputs" / "ml" / "test_predictions.csv"
MODEL_METADATA_FILE = (
    PROJECT_ROOT / "models" / "best_machine_failure_model_metadata.json"
)
EVALUATION_FILE = PROJECT_ROOT / "outputs" / "ml" / "evaluation_summary.json"

LOGGER = logging.getLogger(__name__)

READING_COLUMNS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]",
    "Machine failure",
]


def sha256_file(path: Path) -> str:
    """Calculate a file's SHA-256 fingerprint."""
    digest = hashlib.sha256()

    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)

    return digest.hexdigest()


def load_json(path: Path) -> dict:
    """Load a JSON artifact and ensure its root is an object."""
    with path.open("r", encoding="utf-8") as file:
        result = json.load(file)

    if not isinstance(result, dict):
        raise ValueError(f"Expected a JSON object in {path}.")

    return result


def validate_artifacts(
    readings: pd.DataFrame,
    predictions: pd.DataFrame,
    metadata: dict,
    evaluation: dict,
) -> None:
    """Validate dataset and prediction artifacts before database writes."""

    missing_reading_columns = set(READING_COLUMNS) - set(readings.columns)
    if missing_reading_columns:
        raise ValueError(
            f"Missing sensor dataset columns: {sorted(missing_reading_columns)}"
        )

    required_prediction_columns = {
        "record_index",
        "actual_failure",
        "predicted_failure",
        "predicted_probability",
    }
    missing_prediction_columns = required_prediction_columns - set(
        predictions.columns
    )
    if missing_prediction_columns:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing_prediction_columns)}"
        )

    if readings.empty or predictions.empty:
        raise ValueError("Sensor readings and predictions must not be empty.")

    if readings[READING_COLUMNS].isnull().any().any():
        raise ValueError("Sensor dataset contains missing required values.")

    indices = predictions["record_index"].astype(int)

    if indices.duplicated().any():
        raise ValueError("Prediction artifact contains duplicate record indices.")

    if not indices.between(0, len(readings) - 1).all():
        raise ValueError("Prediction index falls outside the sensor dataset.")

    actual = predictions["actual_failure"].astype(int)

    expected_actual = (
        readings.iloc[indices.to_numpy()]["Machine failure"]
        .astype(int)
        .to_numpy()
    )

    if not (expected_actual == actual.to_numpy()).all():
        raise ValueError(
            "Prediction actual labels do not match the source sensor records."
        )

    if not actual.isin([0, 1]).all():
        raise ValueError("Actual failure labels must be 0 or 1.")

    if not predictions["predicted_failure"].isin([0, 1]).all():
        raise ValueError("Predicted failure labels must be 0 or 1.")

    probabilities = pd.to_numeric(
        predictions["predicted_probability"], errors="raise"
    )

    if not probabilities.between(0, 1).all():
        raise ValueError("Predicted probabilities must be between 0 and 1.")

    if "selected_model" not in metadata:
        raise ValueError("Model metadata is missing selected_model.")

    if "selected_evaluation_metrics" not in metadata:
        raise ValueError("Model metadata is missing evaluation metrics.")

    if "test_metrics" not in evaluation:
        raise ValueError("Evaluation summary is missing test_metrics.")

    if len(predictions) != evaluation.get("split", {}).get("test_rows"):
        raise ValueError(
            "Prediction count does not match the evaluation test split."
        )


def register_dataset(
    connection,
    dataset_hash: str,
    row_count: int,
) -> int:
    """Register a dataset once and return its database identifier."""

    result = connection.execute(
        """
        INSERT INTO dataset_imports (
            dataset_name, source_path, sha256, row_count
        )
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (sha256) DO NOTHING
        RETURNING dataset_import_id
        """,
        (
            "AI4I 2020 Predictive Maintenance",
            "data/processed/machine_data_clean.csv",
            dataset_hash,
            row_count,
        ),
    ).fetchone()

    if result:
        return result["dataset_import_id"]

    result = connection.execute(
        """
        SELECT dataset_import_id, row_count
        FROM dataset_imports
        WHERE sha256 = %s
        """,
        (dataset_hash,),
    ).fetchone()

    if result is None:
        raise RuntimeError("Could not retrieve the registered dataset.")

    if result["row_count"] != row_count:
        raise RuntimeError("Registered dataset row count does not match.")

    return result["dataset_import_id"]


def ingest_readings(
    connection,
    dataset_import_id: int,
    readings: pd.DataFrame,
) -> int:
    """Insert sensor readings without duplicating existing source rows."""

    sql = """
        INSERT INTO machine_readings (
            dataset_import_id,
            source_record_index,
            product_type,
            air_temperature,
            process_temperature,
            rotational_speed,
            torque,
            tool_wear,
            actual_failure
        )
        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        ON CONFLICT (dataset_import_id, source_record_index) DO NOTHING
    """

    values = []

    for source_index, row in enumerate(
        readings[READING_COLUMNS].itertuples(index=False, name=None)
    ):
        (
            product_type,
            air_temperature,
            process_temperature,
            rotational_speed,
            torque,
            tool_wear,
            actual_failure,
        ) = row

        values.append(
            (
                dataset_import_id,
                source_index,
                str(product_type),
                float(air_temperature),
                float(process_temperature),
                int(rotational_speed),
                float(torque),
                int(tool_wear),
                int(actual_failure),
            )
        )

    connection.cursor().executemany(sql, values)

    result = connection.execute(
        """
        SELECT COUNT(*) AS total
        FROM machine_readings
        WHERE dataset_import_id = %s
        """,
        (dataset_import_id,),
    ).fetchone()

    total = result["total"]

    if total != len(readings):
        raise RuntimeError(
            f"Expected {len(readings)} sensor readings; found {total}."
        )

    return total


def register_model_run(
    connection,
    metadata: dict,
    evaluation: dict,
    metadata_hash: str,
    evaluation_hash: str,
) -> int:
    """Register an ML execution once and return its database identifier."""

    selected_model = metadata["selected_model"]
    dataset = metadata["dataset"]

    model_name = selected_model["name"]
    training_date = metadata.get("training_date")

    run_digest = hashlib.sha256(
        f"{metadata_hash}:{evaluation_hash}".encode("utf-8")
    ).hexdigest()

    model_run_key = (
        f"{selected_model['key']}:{training_date}:{run_digest[:16]}"
    )

    result = connection.execute(
        """
        INSERT INTO model_runs (
            model_run_key,
            model_name,
            model_version,
            training_date,
            random_state,
            classification_threshold,
            cv_average_precision,
            training_rows,
            test_rows,
            evaluation_metrics,
            model_metadata
        )
        VALUES (
            %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s
        )
        ON CONFLICT (model_run_key) DO NOTHING
        RETURNING model_run_id
        """,
        (
            model_run_key,
            model_name,
            metadata.get("runtime", {}).get("scikit_learn_version"),
            training_date,
            metadata.get("random_state"),
            metadata.get("classification_threshold"),
            selected_model.get("cv_mean_average_precision"),
            dataset.get("train_rows"),
            dataset.get("test_rows"),
            Jsonb(metadata["selected_evaluation_metrics"]),
            Jsonb(
                {
                    "metadata": metadata,
                    "evaluation_summary": evaluation,
                }
            ),
        ),
    ).fetchone()

    if result:
        return result["model_run_id"]

    result = connection.execute(
        """
        SELECT model_run_id
        FROM model_runs
        WHERE model_run_key = %s
        """,
        (model_run_key,),
    ).fetchone()

    if result is None:
        raise RuntimeError("Could not retrieve the registered model run.")

    return result["model_run_id"]


def ingest_predictions(
    connection,
    dataset_import_id: int,
    model_run_id: int,
    predictions: pd.DataFrame,
) -> int:
    """Insert predictions linked to their original sensor readings."""

    reading_rows = connection.execute(
        """
        SELECT reading_id, source_record_index, actual_failure
        FROM machine_readings
        WHERE dataset_import_id = %s
        """,
        (dataset_import_id,),
    ).fetchall()

    reading_map = {
        row["source_record_index"]: row
        for row in reading_rows
    }

    values = []

    for row in predictions.itertuples(index=False):
        record_index = int(row.record_index)

        reading = reading_map.get(record_index)

        if reading is None:
            raise RuntimeError(
                f"No sensor reading found for source index {record_index}."
            )

        if reading["actual_failure"] != int(row.actual_failure):
            raise RuntimeError(
                f"Actual label mismatch for source index {record_index}."
            )

        values.append(
            (
                reading["reading_id"],
                model_run_id,
                int(row.predicted_failure),
                float(row.predicted_probability),
            )
        )

    sql = """
        INSERT INTO failure_predictions (
            reading_id,
            model_run_id,
            predicted_failure,
            predicted_probability
        )
        VALUES (%s, %s, %s, %s)
        ON CONFLICT (reading_id, model_run_id) DO NOTHING
    """

    connection.cursor().executemany(sql, values)

    result = connection.execute(
        """
        SELECT COUNT(*) AS total
        FROM failure_predictions
        WHERE model_run_id = %s
        """,
        (model_run_id,),
    ).fetchone()

    total = result["total"]

    if total != len(predictions):
        raise RuntimeError(
            f"Expected {len(predictions)} predictions; found {total}."
        )

    return total


def run_ingestion() -> dict[str, int]:
    """Load, validate and transactionally ingest all database artifacts."""

    required_files = [
        DATASET_FILE,
        PREDICTIONS_FILE,
        MODEL_METADATA_FILE,
        EVALUATION_FILE,
    ]

    for path in required_files:
        if not path.is_file():
            raise FileNotFoundError(f"Required artifact not found: {path}")

    LOGGER.info("Loading ingestion artifacts.")

    readings = pd.read_csv(DATASET_FILE)
    predictions = pd.read_csv(PREDICTIONS_FILE)
    metadata = load_json(MODEL_METADATA_FILE)
    evaluation = load_json(EVALUATION_FILE)

    validate_artifacts(readings, predictions, metadata, evaluation)

    dataset_hash = sha256_file(DATASET_FILE)
    metadata_hash = sha256_file(MODEL_METADATA_FILE)
    evaluation_hash = sha256_file(EVALUATION_FILE)

    LOGGER.info(
        "Validated %d sensor readings and %d predictions.",
        len(readings),
        len(predictions),
    )

    # The connection context commits on success and rolls back on failure.
    with get_connection() as connection:
        dataset_id = register_dataset(
            connection,
            dataset_hash,
            len(readings),
        )

        reading_count = ingest_readings(
            connection,
            dataset_id,
            readings,
        )

        model_run_id = register_model_run(
            connection,
            metadata,
            evaluation,
            metadata_hash,
            evaluation_hash,
        )

        prediction_count = ingest_predictions(
            connection,
            dataset_id,
            model_run_id,
            predictions,
        )

    return {
        "dataset_import_id": dataset_id,
        "sensor_readings": reading_count,
        "model_run_id": model_run_id,
        "predictions": prediction_count,
    }


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )

    result = run_ingestion()

    print("\nPostgreSQL ingestion successful.")
    for name, value in result.items():
        print(f"{name}: {value}")


if __name__ == "__main__":
    main()
