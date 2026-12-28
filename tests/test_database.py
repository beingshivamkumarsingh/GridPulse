from backend import database


def sample_row():
    return {
        "timestamp": "2026-12-28T10:00:00+00:00",
        "frequency_hz": 50.02,
        "voltage_v": 230.1,
        "solar_kw": 55.0,
        "load_kw": 48.0,
        "thd_percent": 2.1,
        "rocof_hz_s": 0.001,
        "predicted_freq_15s": 50.01,
        "conformal_worst_case_floor": 49.95,
        "is_anomaly": False,
        "breaker_state": "GRID_CONNECTED",
        "scenario": "normal",
    }


def setup_test_database(monkeypatch, tmp_path):
    test_db = tmp_path / "gridpulse_test.db"
    monkeypatch.setattr(database, "DB_PATH", test_db)
    database.init_db()
    return test_db


def test_database_initialization(monkeypatch, tmp_path):
    test_db = setup_test_database(monkeypatch, tmp_path)

    assert test_db.exists()

    counts = database.counts()
    assert counts["telemetry_rows"] == 0
    assert counts["breaker_events"] == 0


def test_telemetry_persistence(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    database.log_telemetry(sample_row())

    counts = database.counts()
    assert counts["telemetry_rows"] == 1


def test_breaker_event_persistence(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    row = sample_row()
    row["breaker_state"] = "ISLANDED"
    row["scenario"] = "load_surge"

    database.log_breaker_event(
        "TRIP_TO_ISLANDED",
        "ISOLATION_FOREST_ANOMALY",
        row,
    )

    events = database.recent_events()

    assert len(events) == 1
    assert events[0]["event"] == "TRIP_TO_ISLANDED"
    assert events[0]["reason"] == "ISOLATION_FOREST_ANOMALY"
    assert events[0]["scenario"] == "load_surge"


def test_recent_events_limit(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    for index in range(5):
        row = sample_row()
        row["timestamp"] = f"2026-12-28T10:00:0{index}+00:00"
        database.log_breaker_event("TRIP_TO_ISLANDED", "TEST", row)

    events = database.recent_events(limit=2)

    assert len(events) == 2
    assert events[0]["timestamp"].endswith("04+00:00")
    assert events[1]["timestamp"].endswith("03+00:00")


def test_database_counts_after_multiple_inserts(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)

    database.log_telemetry(sample_row())
    database.log_telemetry(sample_row())

    row = sample_row()
    database.log_breaker_event("TRIP_TO_ISLANDED", "TEST", row)

    counts = database.counts()

    assert counts["telemetry_rows"] == 2
    assert counts["breaker_events"] == 1

# ---------------------------------------------------------
# ---------------------------------------------------------
# CUSTOMER WORKSPACE TESTS - OWNER ISOLATION
# ---------------------------------------------------------

def create_test_owner(email="alpha@example.com"):
    user = database.create_customer_user(
        email,
        "TestPassword!123",
    )
    return user["user_id"]


def test_create_workspace(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)
    owner_id = create_test_owner()

    workspace = database.create_workspace("Customer Alpha", owner_id)

    assert workspace["name"] == "Customer Alpha"
    assert workspace["status"] == "active"
    assert database.get_workspace(
        workspace["workspace_id"], owner_id
    ) == workspace


def test_create_workspace_rejects_invalid_names(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)
    owner_id = create_test_owner()

    for name in ("", "   ", "x" * 101, None):
        import pytest

        with pytest.raises(ValueError):
            database.create_workspace(name, owner_id)


def test_workspace_status_can_be_changed(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)
    owner_id = create_test_owner()

    workspace = database.create_workspace("Customer Alpha", owner_id)
    workspace_id = workspace["workspace_id"]

    assert database.set_workspace_status(
        workspace_id, "inactive", owner_id
    )
    assert database.get_workspace(
        workspace_id, owner_id
    )["status"] == "inactive"

    assert not database.set_workspace_status(
        "missing-id", "active", owner_id
    )


def test_register_and_list_customer_datasets(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)
    owner_id = create_test_owner()

    workspace = database.create_workspace("Customer Alpha", owner_id)

    dataset = database.register_customer_dataset(
        workspace_id=workspace["workspace_id"],
        filename="grid_data.csv",
        file_format="csv",
        row_count=120,
        column_count=8,
        file_size_bytes=4096,
        owner_user_id=owner_id,
    )

    datasets = database.list_customer_datasets(
        workspace["workspace_id"], owner_id
    )

    assert len(datasets) == 1
    assert datasets[0]["dataset_id"] == dataset["dataset_id"]
    assert datasets[0]["row_count"] == 120
    assert datasets[0]["file_format"] == "csv"


def test_customer_datasets_are_workspace_isolated(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)
    owner_a = create_test_owner("a@example.com")
    owner_b = create_test_owner("b@example.com")

    workspace_a = database.create_workspace("Customer A", owner_a)
    workspace_b = database.create_workspace("Customer B", owner_b)

    database.register_customer_dataset(
        workspace_a["workspace_id"],
        "a.csv", "csv", 10, 3, 100,
        owner_user_id=owner_a,
    )

    database.register_customer_dataset(
        workspace_b["workspace_id"],
        "b.csv", "csv", 20, 4, 200,
        owner_user_id=owner_b,
    )

    datasets_a = database.list_customer_datasets(
        workspace_a["workspace_id"], owner_a
    )
    datasets_b = database.list_customer_datasets(
        workspace_b["workspace_id"], owner_b
    )

    assert [item["filename"] for item in datasets_a] == ["a.csv"]
    assert [item["filename"] for item in datasets_b] == ["b.csv"]


def test_workspace_cannot_be_read_by_another_owner(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)
    owner_a = create_test_owner("a@example.com")
    owner_b = create_test_owner("b@example.com")

    workspace = database.create_workspace("Private Workspace", owner_a)

    assert database.get_workspace(
        workspace["workspace_id"], owner_b
    ) is None


def test_another_owner_cannot_change_workspace_status(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)
    owner_a = create_test_owner("a@example.com")
    owner_b = create_test_owner("b@example.com")

    workspace = database.create_workspace("Private Workspace", owner_a)

    assert not database.set_workspace_status(
        workspace["workspace_id"], "inactive", owner_b
    )
    assert database.get_workspace(
        workspace["workspace_id"], owner_a
    )["status"] == "active"


def test_dataset_registration_rejects_missing_workspace(
    monkeypatch, tmp_path
):
    setup_test_database(monkeypatch, tmp_path)
    owner_id = create_test_owner()

    import pytest

    with pytest.raises(ValueError, match="does not exist"):
        database.register_customer_dataset(
            "missing-workspace",
            "data.csv", "csv", 10, 3, 100,
            owner_user_id=owner_id,
        )


def test_inactive_workspace_rejects_dataset_registration(
    monkeypatch, tmp_path
):
    setup_test_database(monkeypatch, tmp_path)
    owner_id = create_test_owner()

    workspace = database.create_workspace("Customer A", owner_id)

    database.set_workspace_status(
        workspace["workspace_id"], "inactive", owner_id
    )

    import pytest

    with pytest.raises(ValueError, match="inactive"):
        database.register_customer_dataset(
            workspace["workspace_id"],
            "data.csv", "csv", 10, 3, 100,
            owner_user_id=owner_id,
        )


def test_dataset_registration_rejects_invalid_metadata(
    monkeypatch, tmp_path
):
    setup_test_database(monkeypatch, tmp_path)
    owner_id = create_test_owner()

    workspace = database.create_workspace("Customer A", owner_id)

    import pytest

    with pytest.raises(ValueError):
        database.register_customer_dataset(
            workspace["workspace_id"],
            "data.exe", "exe", 10, 3, 100,
            owner_user_id=owner_id,
        )

    with pytest.raises(ValueError):
        database.register_customer_dataset(
            workspace["workspace_id"],
            "data.csv", "csv", -1, 3, 100,
            owner_user_id=owner_id,
        )


def test_listing_unknown_workspace_is_rejected(monkeypatch, tmp_path):
    setup_test_database(monkeypatch, tmp_path)
    owner_id = create_test_owner()

    import pytest

    with pytest.raises(ValueError, match="does not exist"):
        database.list_customer_datasets(
            "missing-workspace", owner_id
        )
def test_legacy_workspace_migration_preserves_data_without_claiming(
    monkeypatch, tmp_path
):
    import sqlite3
    import pytest

    # Build a database using the exact pre-authentication schema.
    test_db = tmp_path / "legacy_gridpulse.db"

    legacy_workspace = (
        "legacy-workspace-001",
        "Legacy Customer",
        "active",
        "2026-12-01T10:00:00+00:00",
    )

    legacy_dataset = (
        "legacy-dataset-001",
        legacy_workspace[0],
        "historical-grid.csv",
        "csv",
        120,
        8,
        4096,
        "2026-12-02T10:00:00+00:00",
    )

    with sqlite3.connect(test_db) as con:
        con.execute("""
            CREATE TABLE customer_workspaces (
                workspace_id TEXT PRIMARY KEY,
                name TEXT NOT NULL
                    CHECK(length(name) BETWEEN 1 AND 100),
                status TEXT NOT NULL DEFAULT 'active'
                    CHECK(status IN ('active', 'inactive')),
                created_at TEXT NOT NULL
            )
        """)

        con.execute("""
            CREATE TABLE customer_datasets (
                dataset_id TEXT PRIMARY KEY,
                workspace_id TEXT NOT NULL,
                filename TEXT NOT NULL,
                file_format TEXT NOT NULL
                    CHECK(file_format IN ('csv', 'xlsx', 'json')),
                row_count INTEGER NOT NULL CHECK(row_count >= 0),
                column_count INTEGER NOT NULL CHECK(column_count >= 0),
                file_size_bytes INTEGER NOT NULL
                    CHECK(file_size_bytes >= 0),
                uploaded_at TEXT NOT NULL,
                FOREIGN KEY(workspace_id)
                    REFERENCES customer_workspaces(workspace_id)
                    ON DELETE CASCADE
            )
        """)

        con.execute("""
            CREATE INDEX idx_customer_datasets_workspace
            ON customer_datasets(workspace_id, uploaded_at)
        """)

        con.execute("""
            INSERT INTO customer_workspaces
            (workspace_id, name, status, created_at)
            VALUES (?, ?, ?, ?)
        """, legacy_workspace)

        con.execute("""
            INSERT INTO customer_datasets
            (dataset_id, workspace_id, filename, file_format,
             row_count, column_count, file_size_bytes, uploaded_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, legacy_dataset)

    monkeypatch.setattr(database, "DB_PATH", test_db)

    # Run the migration against the legacy database.
    database.init_db()

    # A newly registered user must not inherit legacy ownership.
    user = database.create_customer_user(
        "migration-test@example.com",
        "SecureMigrationPassword123!"
    )
    user_id = user["user_id"]

    assert database.get_workspace(
        legacy_workspace[0], user_id
    ) is None

    assert database.list_workspaces(user_id) == []

    with pytest.raises(ValueError, match="does not exist"):
        database.list_customer_datasets(legacy_workspace[0], user_id)

    # Confirm the original records and NULL ownership directly.
    with sqlite3.connect(test_db) as con:
        workspace_row = con.execute("""
            SELECT workspace_id, name, status, created_at, owner_user_id
            FROM customer_workspaces
            WHERE workspace_id = ?
        """, (legacy_workspace[0],)).fetchone()

        dataset_row = con.execute("""
            SELECT dataset_id, workspace_id, filename, file_format,
                   row_count, column_count, file_size_bytes, uploaded_at
            FROM customer_datasets
            WHERE dataset_id = ?
        """, (legacy_dataset[0],)).fetchone()

    assert workspace_row == (*legacy_workspace, None)
    assert dataset_row == legacy_dataset

    # Re-running initialization must not claim or alter legacy records.
    database.init_db()

    with sqlite3.connect(test_db) as con:
        repeated_workspace_row = con.execute("""
            SELECT workspace_id, name, status, created_at, owner_user_id
            FROM customer_workspaces
            WHERE workspace_id = ?
        """, (legacy_workspace[0],)).fetchone()

        repeated_dataset_row = con.execute("""
            SELECT dataset_id, workspace_id, filename, file_format,
                   row_count, column_count, file_size_bytes, uploaded_at
            FROM customer_datasets
            WHERE dataset_id = ?
        """, (legacy_dataset[0],)).fetchone()

    assert repeated_workspace_row == (*legacy_workspace, None)
    assert repeated_dataset_row == legacy_dataset
