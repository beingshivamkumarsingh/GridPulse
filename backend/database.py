
"""SQLite persistence for GridPulse simulation and customer workspaces."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4


DB_PATH = Path(
    os.getenv(
        "GRIDPULSE_DB",
        Path(__file__).resolve().parents[1] / "gridpulse.db",
    )
)


def _utc_now():
    return datetime.now(timezone.utc).isoformat()


def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA foreign_keys = ON")
    return con


def init_db():
    with connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS telemetry_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
            frequency_hz REAL NOT NULL, voltage_v REAL NOT NULL,
            solar_kw REAL NOT NULL, load_kw REAL NOT NULL,
            thd_percent REAL NOT NULL, rocof_hz_s REAL NOT NULL,
            predicted_freq_15s REAL NOT NULL,
            conformal_worst_case_floor REAL NOT NULL,
            is_anomaly INTEGER NOT NULL, breaker_state TEXT NOT NULL,
            scenario TEXT NOT NULL
        )""")

        con.execute("""CREATE TABLE IF NOT EXISTS breaker_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
            event TEXT NOT NULL, reason TEXT NOT NULL,
            frequency_hz REAL NOT NULL, predicted_floor_hz REAL NOT NULL,
            scenario TEXT NOT NULL
        )""")

        con.execute("""
            CREATE TABLE IF NOT EXISTS customer_workspaces (
                workspace_id TEXT PRIMARY KEY,
                name TEXT NOT NULL CHECK(length(name) BETWEEN 1 AND 100),
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'inactive')),
                created_at TEXT NOT NULL
            )
        """)

        con.execute("""
            CREATE TABLE IF NOT EXISTS customer_datasets (
                dataset_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_format TEXT NOT NULL
                    CHECK(file_format IN ('csv', 'xlsx', 'json')),
                row_count INTEGER NOT NULL CHECK(row_count >= 0),
                column_count INTEGER NOT NULL CHECK(column_count >= 0),
                file_size_bytes INTEGER NOT NULL CHECK(file_size_bytes >= 0),
                uploaded_at TEXT NOT NULL,
                FOREIGN KEY(workspace_id)
                    REFERENCES customer_workspaces(workspace_id)
                    ON DELETE CASCADE
            )
        """)

        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp "
            "ON telemetry_logs(timestamp)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_events_timestamp "
            "ON breaker_events(timestamp)"
        )
        con.execute(
            "CREATE INDEX IF NOT EXISTS idx_customer_datasets_workspace "
            "ON customer_datasets(workspace_id, uploaded_at)"
        )


# ---------------------------------------------------------
# EXISTING SIMULATOR PERSISTENCE
# ---------------------------------------------------------

def log_telemetry(row: dict):
    keys = [
        "timestamp", "frequency_hz", "voltage_v", "solar_kw",
        "load_kw", "thd_percent", "rocof_hz_s",
        "predicted_freq_15s", "conformal_worst_case_floor",
        "is_anomaly", "breaker_state", "scenario",
    ]

    with connect() as con:
        con.execute(
            f"INSERT INTO telemetry_logs ({','.join(keys)}) "
            f"VALUES ({','.join('?' for _ in keys)})",
            [int(row[k]) if k == "is_anomaly" else row[k] for k in keys],
        )


def log_breaker_event(event: str, reason: str, row: dict):
    with connect() as con:
        con.execute(
            """INSERT INTO breaker_events
            (timestamp,event,reason,frequency_hz,predicted_floor_hz,scenario)
            VALUES (?,?,?,?,?,?)""",
            (
                row["timestamp"], event, reason, row["frequency_hz"],
                row["conformal_worst_case_floor"], row["scenario"],
            ),
        )


def recent_events(limit: int = 20):
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM breaker_events ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 100)),),
        ).fetchall()
        return [dict(row) for row in rows]


def counts():
    with connect() as con:
        return {
            "telemetry_rows": con.execute(
                "SELECT COUNT(*) FROM telemetry_logs"
            ).fetchone()[0],
            "breaker_events": con.execute(
                "SELECT COUNT(*) FROM breaker_events"
            ).fetchone()[0],
        }


# ---------------------------------------------------------
# CUSTOMER WORKSPACE PERSISTENCE
# ---------------------------------------------------------

def create_workspace(name: str) -> dict:
    if not isinstance(name, str):
        raise ValueError("Workspace name must be text.")

    name = name.strip()

    if not name or len(name) > 100:
        raise ValueError(
            "Workspace name must contain between 1 and 100 characters."
        )

    workspace = {
        "workspace_id": str(uuid4()),
        "name": name,
        "status": "active",
        "created_at": _utc_now(),
    }

    with connect() as con:
        con.execute(
            """INSERT INTO customer_workspaces
            (workspace_id, name, status, created_at)
            VALUES (?, ?, ?, ?)""",
            (
                workspace["workspace_id"],
                workspace["name"],
                workspace["status"],
                workspace["created_at"],
            ),
        )

    return workspace


def get_workspace(workspace_id: str):
    with connect() as con:
        row = con.execute(
            "SELECT * FROM customer_workspaces WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchone()

    return dict(row) if row else None


def list_workspaces():
    with connect() as con:
        rows = con.execute(
            "SELECT * FROM customer_workspaces ORDER BY created_at DESC"
        ).fetchall()

    return [dict(row) for row in rows]


def set_workspace_status(workspace_id: str, status: str) -> bool:
    if status not in {"active", "inactive"}:
        raise ValueError("Workspace status must be active or inactive.")

    with connect() as con:
        cursor = con.execute(
            """UPDATE customer_workspaces
            SET status = ? WHERE workspace_id = ?""",
            (status, workspace_id),
        )

    return cursor.rowcount == 1


def register_customer_dataset(
    workspace_id: str,
    filename: str,
    file_format: str,
    row_count: int,
    column_count: int,
    file_size_bytes: int,
) -> dict:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A valid filename is required.")

    file_format = file_format.lower().lstrip(".")

    if file_format not in {"csv", "xlsx", "json"}:
        raise ValueError("Unsupported customer dataset format.")

    for field, value in (
        ("row_count", row_count),
        ("column_count", column_count),
        ("file_size_bytes", file_size_bytes),
    ):
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise ValueError(f"{field} must be a non-negative integer.")

    dataset = {
        "dataset_id": str(uuid4()),
        "workspace_id": workspace_id,
        "filename": filename.strip(),
        "file_format": file_format,
        "row_count": row_count,
        "column_count": column_count,
        "file_size_bytes": file_size_bytes,
        "uploaded_at": _utc_now(),
    }

    with connect() as con:
        workspace = con.execute(
            """SELECT status FROM customer_workspaces
            WHERE workspace_id = ?""",
            (workspace_id,),
        ).fetchone()

        if workspace is None:
            raise ValueError("Workspace does not exist.")

        if workspace["status"] != "active":
            raise ValueError("Cannot register datasets in an inactive workspace.")

        con.execute(
            """INSERT INTO customer_datasets
            (dataset_id, workspace_id, filename, file_format,
             row_count, column_count, file_size_bytes, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            tuple(dataset.values()),
        )

    return dataset


def list_customer_datasets(workspace_id: str):
    with connect() as con:
        workspace = con.execute(
            "SELECT 1 FROM customer_workspaces WHERE workspace_id = ?",
            (workspace_id,),
        ).fetchone()

        if workspace is None:
            raise ValueError("Workspace does not exist.")

        rows = con.execute(
            """SELECT * FROM customer_datasets
            WHERE workspace_id = ?
            ORDER BY uploaded_at DESC""",
            (workspace_id,),
        ).fetchall()

    return [dict(row) for row in rows]
