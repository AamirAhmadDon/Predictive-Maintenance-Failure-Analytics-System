"""PostgreSQL connection configuration and lifecycle management.

Connection settings are read from environment variables, normally loaded
from the project-root ``.env`` file. Credentials are never logged and never
embedded in source code.

Usage::

    python -m database.connection

The module also exposes :func:`get_connection` for explicit transaction
scopes. The connection is committed on success, rolled back on failure, and
always closed.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import psycopg
from dotenv import load_dotenv
from psycopg.rows import dict_row

PROJECT_ROOT = Path(__file__).resolve().parents[1]
ENV_FILE = PROJECT_ROOT / ".env"
LOGGER = logging.getLogger(__name__)

DEFAULT_CONNECT_TIMEOUT_SECONDS = 10
REQUIRED_ENVIRONMENT_VARIABLES = (
    "DB_HOST",
    "DB_PORT",
    "DB_NAME",
    "DB_USER",
    "DB_PASSWORD",
)


class DatabaseConfigurationError(RuntimeError):
    """Raised when required database settings are missing or invalid."""


class DatabaseConnectionError(RuntimeError):
    """Raised when a PostgreSQL connection cannot be established."""


@dataclass(frozen=True)
class DatabaseConfig:
    """Validated PostgreSQL connection settings.

    The password is intentionally excluded from ``__repr__`` so accidental
    logging of the dataclass cannot expose credentials.
    """

    host: str
    port: int
    dbname: str
    user: str
    password: str
    connect_timeout: int = DEFAULT_CONNECT_TIMEOUT_SECONDS
    application_name: str = "predictive_maintenance"

    def connection_kwargs(self) -> dict[str, object]:
        """Return keyword arguments accepted by :func:`psycopg.connect`."""
        return {
            "host": self.host,
            "port": self.port,
            "dbname": self.dbname,
            "user": self.user,
            "password": self.password,
            "connect_timeout": self.connect_timeout,
            "application_name": self.application_name,
        }

    def __repr__(self) -> str:
        """Return a safe representation without the password."""
        return (
            "DatabaseConfig("
            f"host={self.host!r}, port={self.port}, "
            f"dbname={self.dbname!r}, user={self.user!r}, "
            f"connect_timeout={self.connect_timeout}, "
            f"application_name={self.application_name!r})"
        )


def load_environment() -> None:
    """Load ``.env`` without overriding variables already set in the shell.

    Existing process environment variables take precedence, which is the
    expected behavior for CI and production deployments.
    """
    load_dotenv(dotenv_path=ENV_FILE, override=False)


def _read_required_environment() -> dict[str, str]:
    """Read and validate required environment values.

    ``DB_PASSWORD`` is checked for presence but preserved exactly as supplied;
    it is never stripped or echoed.
    """
    missing = [
        name
        for name in REQUIRED_ENVIRONMENT_VARIABLES
        if not os.getenv(name, "").strip()
    ]
    if missing:
        raise DatabaseConfigurationError(
            "Missing required database environment variable(s): "
            + ", ".join(missing)
            + f". Create {ENV_FILE} from .env.example and set the values; "
            "never commit .env."
        )

    return {
        "DB_HOST": os.environ["DB_HOST"].strip(),
        "DB_PORT": os.environ["DB_PORT"].strip(),
        "DB_NAME": os.environ["DB_NAME"].strip(),
        "DB_USER": os.environ["DB_USER"].strip(),
        "DB_PASSWORD": os.environ["DB_PASSWORD"],
    }


def get_database_config(database_name: str | None = None) -> DatabaseConfig:
    """Build a validated configuration from environment variables.

    Args:
        database_name: Optional database override, used by the test suite.

    Raises:
        DatabaseConfigurationError: If required values are missing or invalid.
    """
    load_environment()
    values = _read_required_environment()

    try:
        port = int(values["DB_PORT"])
    except ValueError as exc:
        raise DatabaseConfigurationError(
            "DB_PORT must be an integer between 1 and 65535."
        ) from exc
    if not 1 <= port <= 65535:
        raise DatabaseConfigurationError(
            "DB_PORT must be an integer between 1 and 65535."
        )

    raw_timeout = os.getenv(
        "DB_CONNECT_TIMEOUT", str(DEFAULT_CONNECT_TIMEOUT_SECONDS)
    ).strip()
    try:
        connect_timeout = int(raw_timeout)
    except ValueError as exc:
        raise DatabaseConfigurationError(
            "DB_CONNECT_TIMEOUT must be a positive integer number of seconds."
        ) from exc
    if connect_timeout < 1:
        raise DatabaseConfigurationError(
            "DB_CONNECT_TIMEOUT must be a positive integer number of seconds."
        )

    return DatabaseConfig(
        host=values["DB_HOST"],
        port=port,
        dbname=(database_name or values["DB_NAME"]).strip(),
        user=values["DB_USER"],
        password=values["DB_PASSWORD"],
        connect_timeout=connect_timeout,
    )


def get_test_database_config() -> DatabaseConfig:
    """Return the isolated test database configuration.

    The test database name must be set explicitly and must end with ``_test``.
    This guard prevents an accidental test run against the application
    database.
    """
    load_environment()
    test_database = os.getenv("TEST_DB_NAME", "").strip()
    if not test_database:
        raise DatabaseConfigurationError(
            "TEST_DB_NAME is not set. Add a dedicated test database to .env; "
            "for example, predictive_maintenance_test."
        )
    if not test_database.endswith("_test"):
        raise DatabaseConfigurationError(
            "TEST_DB_NAME must end with '_test' to prevent accidental test "
            "runs against the application database."
        )
    return get_database_config(database_name=test_database)


@contextmanager
def get_connection(
    config: DatabaseConfig | None = None,
) -> Iterator[psycopg.Connection]:
    """Open a PostgreSQL connection with an explicit transaction boundary.

    The transaction commits when the ``with`` block finishes successfully and
    rolls back when any exception propagates. The connection is always
    closed. SQL errors are allowed to propagate so callers can handle them.
    """
    resolved = config or get_database_config()
    target = (
        f"{resolved.user}@{resolved.host}:{resolved.port}/{resolved.dbname}"
    )

    try:
        connection = psycopg.connect(
            **resolved.connection_kwargs(),
            row_factory=dict_row,
        )
    except psycopg.Error as exc:
        raise DatabaseConnectionError(
            f"Could not connect to PostgreSQL at {target}: {exc}. "
            "Verify that the service is running and the .env credentials "
            "are correct."
        ) from exc

    LOGGER.debug("Connected to PostgreSQL at %s.", target)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def check_connection(
    config: DatabaseConfig | None = None,
) -> dict[str, str]:
    """Run a read-only connection smoke test and return safe server details."""
    with get_connection(config) as connection:
        row = connection.execute(
            """
            SELECT
                current_database() AS database_name,
                current_user AS database_user,
                current_schema() AS schema_name,
                version() AS server_version
            """
        ).fetchone()

    if row is None:
        raise DatabaseConnectionError(
            "PostgreSQL returned no result for the connection smoke test."
        )
    return {key: str(value) for key, value in row.items()}


def main() -> None:
    """Run the connection smoke test from the command line."""
    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s: %(message)s",
    )
    try:
        details = check_connection()
    except (DatabaseConfigurationError, DatabaseConnectionError) as exc:
        LOGGER.error("%s", exc)
        raise SystemExit(1) from exc

    print("PostgreSQL connection successful.")
    for key, value in details.items():
        print(f"{key}: {value}")


if __name__ == "__main__":
    main()
