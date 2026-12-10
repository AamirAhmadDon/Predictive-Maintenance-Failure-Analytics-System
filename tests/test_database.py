
"""Integration tests for the PostgreSQL database layer."""

import pytest

from database.connection import (
    DatabaseConfigurationError,
    get_test_database_config,
    get_connection,
)


@pytest.fixture
def db_connection():
    """Provide a connection to the isolated test database."""
    config = get_test_database_config()

    with get_connection(config) as connection:
        yield connection


def test_database_connection(db_connection):
    result = db_connection.execute(
        "SELECT current_database() AS database_name"
    ).fetchone()

    assert result is not None
    assert result["database_name"].endswith("_test")


def test_required_tables_exist(db_connection):
    result = db_connection.execute(
        """
        SELECT table_name
        FROM information_schema.tables
        WHERE table_schema = 'public'
          AND table_type = 'BASE TABLE'
        """
    ).fetchall()

    table_names = {row["table_name"] for row in result}

    expected = {
        "dataset_imports",
        "machine_readings",
        "model_runs",
        "failure_predictions",
    }

    assert expected.issubset(table_names)


def test_table_relationships_exist(db_connection):
    result = db_connection.execute(
        """
        SELECT COUNT(*) AS total
        FROM information_schema.table_constraints
        WHERE constraint_schema = 'public'
          AND constraint_type = 'FOREIGN KEY'
        """
    ).fetchone()

    assert result["total"] >= 3


def test_database_tables_are_empty_initially(db_connection):
    for table in (
        "dataset_imports",
        "machine_readings",
        "model_runs",
        "failure_predictions",
    ):
        result = db_connection.execute(
            f"SELECT COUNT(*) AS total FROM {table}"
        ).fetchone()

        assert result["total"] == 0
