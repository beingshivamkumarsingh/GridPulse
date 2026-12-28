"""Small SQLite persistence layer. Database path can be overridden for tests."""
from __future__ import annotations
import os, sqlite3
from pathlib import Path
from datetime import datetime, timezone

DB_PATH = Path(os.getenv("GRIDPULSE_DB", Path(__file__).resolve().parents[1] / "gridpulse.db"))

def connect():
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.row_factory = sqlite3.Row
    return con

def init_db():
    with connect() as con:
        con.execute("""CREATE TABLE IF NOT EXISTS telemetry_logs (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
            frequency_hz REAL NOT NULL, voltage_v REAL NOT NULL, solar_kw REAL NOT NULL,
            load_kw REAL NOT NULL, thd_percent REAL NOT NULL, rocof_hz_s REAL NOT NULL,
            predicted_freq_15s REAL NOT NULL, conformal_worst_case_floor REAL NOT NULL,
            is_anomaly INTEGER NOT NULL, breaker_state TEXT NOT NULL, scenario TEXT NOT NULL
        )""")
        con.execute("""CREATE TABLE IF NOT EXISTS breaker_events (
            id INTEGER PRIMARY KEY AUTOINCREMENT, timestamp TEXT NOT NULL,
            event TEXT NOT NULL, reason TEXT NOT NULL, frequency_hz REAL NOT NULL,
            predicted_floor_hz REAL NOT NULL, scenario TEXT NOT NULL
        )""")
        con.execute("CREATE INDEX IF NOT EXISTS idx_telemetry_timestamp ON telemetry_logs(timestamp)")
        con.execute("CREATE INDEX IF NOT EXISTS idx_events_timestamp ON breaker_events(timestamp)")

def log_telemetry(row: dict):
    keys = ["timestamp","frequency_hz","voltage_v","solar_kw","load_kw","thd_percent",
            "rocof_hz_s","predicted_freq_15s","conformal_worst_case_floor",
            "is_anomaly","breaker_state","scenario"]
    with connect() as con:
        con.execute(f"INSERT INTO telemetry_logs ({','.join(keys)}) VALUES ({','.join('?' for _ in keys)})",
                    [int(row[k]) if k == "is_anomaly" else row[k] for k in keys])

def log_breaker_event(event: str, reason: str, row: dict):
    with connect() as con:
        con.execute("""INSERT INTO breaker_events
            (timestamp,event,reason,frequency_hz,predicted_floor_hz,scenario)
            VALUES (?,?,?,?,?,?)""",
            (row["timestamp"], event, reason, row["frequency_hz"],
             row["conformal_worst_case_floor"], row["scenario"]))

def recent_events(limit: int = 20):
    with connect() as con:
        rows = con.execute("SELECT * FROM breaker_events ORDER BY id DESC LIMIT ?",
                           (max(1, min(int(limit), 100)),)).fetchall()
        return [dict(r) for r in rows]

def counts():
    with connect() as con:
        return {
            "telemetry_rows": con.execute("SELECT COUNT(*) FROM telemetry_logs").fetchone()[0],
            "breaker_events": con.execute("SELECT COUNT(*) FROM breaker_events").fetchone()[0],
        }
