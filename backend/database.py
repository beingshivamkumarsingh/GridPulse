
"""SQLite persistence for GridPulse simulation and customer workspaces."""
from __future__ import annotations

import os
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
from contextlib import closing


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
    return closing(con)


def init_db():
    with connect() as connection, connection as con:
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

        # Authentication accounts.
        con.execute("""
            CREATE TABLE IF NOT EXISTS customer_users (
                user_id TEXT PRIMARY KEY,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
        """)

        # Random bearer tokens are stored only as SHA-256 hashes.
        con.execute("""
            CREATE TABLE IF NOT EXISTS auth_tokens (
                token_hash TEXT PRIMARY KEY,
                user_id TEXT NOT NULL,
                created_at TEXT NOT NULL,
                expires_at TEXT NOT NULL,
                revoked_at TEXT,
                FOREIGN KEY(user_id)
                    REFERENCES customer_users(user_id)
                    ON DELETE CASCADE
            )
        """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_auth_tokens_user
            ON auth_tokens(user_id, expires_at)
        """)

        # Additive migration: existing workspaces remain unowned.
        workspace_columns = {
            row["name"]
            for row in con.execute(
                "PRAGMA table_info(customer_workspaces)"
            ).fetchall()
        }

        if "owner_user_id" not in workspace_columns:
            con.execute("""
                ALTER TABLE customer_workspaces
                ADD COLUMN owner_user_id TEXT
                REFERENCES customer_users(user_id)
            """)

        con.execute("""
            CREATE INDEX IF NOT EXISTS idx_customer_workspaces_owner
            ON customer_workspaces(owner_user_id, created_at)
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

    with connect() as connection, connection as con:
        con.execute(
            f"INSERT INTO telemetry_logs ({','.join(keys)}) "
            f"VALUES ({','.join('?' for _ in keys)})",
            [int(row[k]) if k == "is_anomaly" else row[k] for k in keys],
        )


def log_breaker_event(event: str, reason: str, row: dict):
    with connect() as connection, connection as con:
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
    with connect() as connection, connection as con:
        rows = con.execute(
            "SELECT * FROM breaker_events ORDER BY id DESC LIMIT ?",
            (max(1, min(int(limit), 100)),),
        ).fetchall()
        return [dict(row) for row in rows]


def counts():
    with connect() as connection, connection as con:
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

def create_workspace(name: str, owner_user_id: str) -> dict:
    if not isinstance(name, str):
        raise ValueError("Workspace name must be text.")

    name = name.strip()

    if not name or len(name) > 100:
        raise ValueError(
            "Workspace name must contain between 1 and 100 characters."
        )

    if not isinstance(owner_user_id, str) or not owner_user_id:
        raise ValueError("A valid workspace owner is required.")

    workspace = {
        "workspace_id": str(uuid4()),
        "name": name,
        "status": "active",
        "created_at": _utc_now(),
        "owner_user_id": owner_user_id,
    }

    try:
        with connect() as connection, connection as con:
            con.execute(
                """INSERT INTO customer_workspaces
                (workspace_id, name, status, created_at, owner_user_id)
                VALUES (?, ?, ?, ?, ?)""",
                (
                    workspace["workspace_id"],
                    workspace["name"],
                    workspace["status"],
                    workspace["created_at"],
                    workspace["owner_user_id"],
                ),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("Workspace owner does not exist.") from exc

    return workspace


def get_workspace(workspace_id: str, owner_user_id: str):
    with connect() as connection, connection as con:
        row = con.execute(
            """SELECT * FROM customer_workspaces
            WHERE workspace_id = ? AND owner_user_id = ?""",
            (workspace_id, owner_user_id),
        ).fetchone()

    return dict(row) if row else None


def list_workspaces(owner_user_id: str):
    with connect() as connection, connection as con:
        rows = con.execute(
            """SELECT * FROM customer_workspaces
            WHERE owner_user_id = ?
            ORDER BY created_at DESC""",
            (owner_user_id,),
        ).fetchall()

    return [dict(row) for row in rows]


def set_workspace_status(
    workspace_id: str,
    status: str,
    owner_user_id: str,
) -> bool:
    if status not in {"active", "inactive"}:
        raise ValueError("Workspace status must be active or inactive.")

    with connect() as connection, connection as con:
        cursor = con.execute(
            """UPDATE customer_workspaces
            SET status = ?
            WHERE workspace_id = ? AND owner_user_id = ?""",
            (status, workspace_id, owner_user_id),
        )

    return cursor.rowcount == 1


def register_customer_dataset(
    workspace_id: str,
    filename: str,
    file_format: str,
    row_count: int,
    column_count: int,
    file_size_bytes: int,
    owner_user_id: str,
) -> dict:
    if not isinstance(filename, str) or not filename.strip():
        raise ValueError("A valid filename is required.")

    if not isinstance(file_format, str):
        raise ValueError("Unsupported customer dataset format.")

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

    if not isinstance(owner_user_id, str) or not owner_user_id:
        raise ValueError("A valid workspace owner is required.")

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

    with connect() as connection, connection as con:
        workspace = con.execute(
            """SELECT status FROM customer_workspaces
            WHERE workspace_id = ? AND owner_user_id = ?""",
            (workspace_id, owner_user_id),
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


def list_customer_datasets(workspace_id: str, owner_user_id: str):
    with connect() as connection, connection as con:
        workspace = con.execute(
            """SELECT 1 FROM customer_workspaces
            WHERE workspace_id = ? AND owner_user_id = ?""",
            (workspace_id, owner_user_id),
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


# ---------------------------------------------------------
# CUSTOMER AUTHENTICATION PERSISTENCE
# ---------------------------------------------------------

def create_customer_user(email: str, password: str) -> dict:
    """Create a customer account using an Argon2id password hash."""
    import re
    from argon2 import PasswordHasher

    if not isinstance(email, str):
        raise ValueError("A valid email address is required.")

    email = email.strip().lower()

    if (
        len(email) > 254
        or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email)
    ):
        raise ValueError("A valid email address is required.")

    if not isinstance(password, str) or not 12 <= len(password) <= 128:
        raise ValueError(
            "Password must contain between 12 and 128 characters."
        )

    user = {
        "user_id": str(uuid4()),
        "email": email,
        "password_hash": PasswordHasher().hash(password),
        "created_at": _utc_now(),
    }

    try:
        with connect() as connection, connection as con:
            con.execute(
                """INSERT INTO customer_users
                (user_id, email, password_hash, created_at)
                VALUES (?, ?, ?, ?)""",
                (
                    user["user_id"],
                    user["email"],
                    user["password_hash"],
                    user["created_at"],
                ),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("An account with this email already exists.") from exc

    return {
        "user_id": user["user_id"],
        "email": user["email"],
        "created_at": user["created_at"],
    }


def get_customer_user_by_email(email: str):
    """Internal login lookup. Includes password_hash; never expose directly."""
    if not isinstance(email, str):
        return None

    email = email.strip().lower()

    with connect() as connection, connection as con:
        row = con.execute(
            """SELECT user_id, email, password_hash, created_at
            FROM customer_users WHERE email = ?""",
            (email,),
        ).fetchone()

    return dict(row) if row else None


def verify_customer_password(password_hash: str, password: str) -> bool:
    """Verify a password against its stored Argon2 hash."""
    from argon2 import PasswordHasher
    from argon2.exceptions import (
        InvalidHashError,
        VerificationError,
        VerifyMismatchError,
    )

    try:
        return PasswordHasher().verify(password_hash, password)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def create_auth_token(user_id: str, expires_in_hours: int = 12) -> dict:
    """Create a random bearer token; persist only its SHA-256 hash."""
    import hashlib
    import secrets
    from datetime import timedelta

    if (
        isinstance(expires_in_hours, bool)
        or not isinstance(expires_in_hours, int)
        or not 1 <= expires_in_hours <= 168
    ):
        raise ValueError("Token lifetime must be between 1 and 168 hours.")

    token = secrets.token_urlsafe(32)
    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    created_at = datetime.now(timezone.utc)
    expires_at = created_at + timedelta(hours=expires_in_hours)

    with connect() as connection, connection as con:
        user = con.execute(
            "SELECT 1 FROM customer_users WHERE user_id = ?",
            (user_id,),
        ).fetchone()

        if user is None:
            raise ValueError("Customer account does not exist.")

        con.execute(
            """INSERT INTO auth_tokens
            (token_hash, user_id, created_at, expires_at)
            VALUES (?, ?, ?, ?)""",
            (
                token_hash,
                user_id,
                created_at.isoformat(),
                expires_at.isoformat(),
            ),
        )

    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_at": expires_at.isoformat(),
    }


def get_user_by_auth_token(token: str):
    """Return a public user only for a valid, unrevoked, unexpired token."""
    import hashlib

    if not isinstance(token, str) or not token:
        return None

    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()
    now = _utc_now()

    with connect() as connection, connection as con:
        row = con.execute(
            """SELECT u.user_id, u.email, u.created_at
            FROM auth_tokens AS t
            JOIN customer_users AS u ON u.user_id = t.user_id
            WHERE t.token_hash = ?
              AND t.revoked_at IS NULL
              AND t.expires_at > ?""",
            (token_hash, now),
        ).fetchone()

    return dict(row) if row else None


def revoke_auth_token(token: str) -> bool:
    """Revoke a bearer token without storing or logging its raw value."""
    import hashlib

    if not isinstance(token, str) or not token:
        return False

    token_hash = hashlib.sha256(token.encode("utf-8")).hexdigest()

    with connect() as connection, connection as con:
        cursor = con.execute(
            """UPDATE auth_tokens
            SET revoked_at = ?
            WHERE token_hash = ? AND revoked_at IS NULL""",
            (_utc_now(), token_hash),
        )

    return cursor.rowcount == 1
