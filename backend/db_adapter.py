
"""SQLAlchemy connection adapter for GridPulse SQLite and PostgreSQL."""
from __future__ import annotations

import os
from contextlib import contextmanager
from pathlib import Path

from sqlalchemy import create_engine, event, text
from sqlalchemy.engine import Engine


_engine: Engine | None = None
_engine_key: str | None = None


def _database_config(db_path: Path | None = None) -> tuple[str, str]:
    """Return a backend identifier and SQLAlchemy connection URL."""
    database_url = os.getenv("GRIDPULSE_DATABASE_URL", "").strip()

    if database_url:
        if database_url.startswith("postgres://"):
            database_url = database_url.replace(
                "postgres://",
                "postgresql+psycopg://",
                1,
            )
        elif database_url.startswith("postgresql://"):
            database_url = database_url.replace(
                "postgresql://",
                "postgresql+psycopg://",
                1,
            )

        return "postgresql", database_url

    path = Path(
        db_path
        or Path(__file__).resolve().parents[1] / "gridpulse.db"
    )
    path.parent.mkdir(parents=True, exist_ok=True)

    return "sqlite", f"sqlite:///{path.resolve().as_posix()}"


def get_engine(db_path: Path | None = None) -> Engine:
    """Return a cached engine, rebuilding it when configuration changes."""
    global _engine, _engine_key

    backend, url = _database_config(db_path)
    key = f"{backend}:{url}"

    if _engine is not None and _engine_key == key:
        return _engine

    if _engine is not None:
        _engine.dispose()

    if backend == "sqlite":
        engine = create_engine(
            url,
            connect_args={
                "check_same_thread": False,
                "timeout": 10,
            },
            pool_pre_ping=True,
        )

        @event.listens_for(engine, "connect")
        def enable_sqlite_foreign_keys(
            dbapi_connection,
            connection_record,
        ):
            cursor = dbapi_connection.cursor()

            try:
                cursor.execute("PRAGMA foreign_keys = ON")
            finally:
                cursor.close()

    else:
        engine = create_engine(
            url,
            pool_pre_ping=True,
            pool_recycle=300,
        )

    _engine = engine
    _engine_key = key

    return engine


class CompatibleRow:
    """Provide SQLite-like positional and named row access."""

    def __init__(self, row):
        self._mapping = row._mapping

    def __getitem__(self, key):
        if isinstance(key, int):
            return tuple(self._mapping.values())[key]

        return self._mapping[key]

    def __iter__(self):
        return iter(self._mapping.values())

    def __len__(self):
        return len(self._mapping)

    def keys(self):
        return self._mapping.keys()


class CompatibleResult:
    """Preserve fetchone, fetchall and rowcount access."""

    def __init__(self, result):
        self._result = result
        self.rowcount = result.rowcount

        # DDL and DML statements do not need an open result cursor.
        if not result.returns_rows:
            result.close()

    def fetchone(self):
        try:
            row = self._result.fetchone()

            return (
                CompatibleRow(row)
                if row is not None
                else None
            )
        finally:
            self._result.close()

    def fetchall(self):
        try:
            return [
                CompatibleRow(row)
                for row in self._result.fetchall()
            ]
        finally:
            self._result.close()


class CompatibleConnection:
    """Translate legacy positional SQL parameters to SQLAlchemy binds."""

    def __init__(self, connection):
        self._connection = connection

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        # The outer transaction context owns commit and rollback.
        return False

    def execute(self, statement, parameters=None):
        if not isinstance(statement, str):
            raise TypeError("SQL statement must be text.")

        parameters = parameters or ()

        if isinstance(parameters, dict):
            result = self._connection.execute(
                text(statement),
                parameters,
            )
            return CompatibleResult(result)

        if not isinstance(parameters, (tuple, list)):
            raise TypeError(
                "SQL parameters must be a tuple, list or dict."
            )

        parts = statement.split("?")

        if len(parts) - 1 != len(parameters):
            raise ValueError(
                "SQL placeholder count does not match parameters."
            )

        if parameters:
            converted = parts[0]
            binds = {}

            for index, value in enumerate(parameters):
                key = f"p{index}"

                converted += f":{key}" + parts[index + 1]
                binds[key] = value

            statement = converted
        else:
            binds = {}

        result = self._connection.execute(
            text(statement),
            binds,
        )

        return CompatibleResult(result)


@contextmanager
def connect(db_path: Path | None = None):
    """Open a transaction and reliably close its connection."""
    engine = get_engine(db_path)

    with engine.begin() as connection:
        yield CompatibleConnection(connection)


def dispose_engine() -> None:
    """Dispose the cached engine, primarily for tests and shutdown."""
    global _engine, _engine_key

    if _engine is not None:
        _engine.dispose()

    _engine = None
    _engine_key = None
