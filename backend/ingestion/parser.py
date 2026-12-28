
"""Safe parsing and schema detection for customer-uploaded GridPulse datasets."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass
from io import BytesIO, StringIO
from pathlib import Path
from typing import Any

import pandas as pd


MAX_UPLOAD_BYTES = 20 * 1024 * 1024  # 20 MB
MAX_ROWS = 500_000
MAX_COLUMNS = 200

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".json"}

FIELD_ALIASES = {
    "timestamp": {
        "timestamp", "time", "datetime", "date_time", "date",
        "time_stamp", "recorded_at", "reading_time",
    },
    "transformer_id": {
        "transformer_id", "transformer", "asset_id",
        "equipment_id", "transformer_name",
    },
    "rated_capacity_kva": {
        "rated_capacity_kva", "transformer_rating_kva",
        "transformer_capacity_kva", "rated_kva",
        "capacity_kva", "nameplate_capacity_kva",
    },
    "frequency_hz": {
        "frequency", "frequency_hz", "freq", "freq_hz",
        "grid_frequency", "system_frequency",
    },
    "voltage_v": {
        "voltage", "voltage_v", "voltage_volts", "volts",
        "line_voltage", "phase_voltage",
    },
    "current_a": {
        "current", "current_a", "current_amps", "amps",
        "amperage", "line_current",
    },
    "load_kw": {
        "load", "load_kw", "demand", "demand_kw",
        "active_load", "active_power", "active_power_kw",
    },
    "solar_kw": {
        "solar", "solar_kw", "solar_power", "solar_generation",
        "solar_generation_kw", "pv_power", "pv_kw",
    },
    "wind_kw": {
        "wind", "wind_kw", "wind_power", "wind_generation",
        "wind_generation_kw",
    },
    "power_kw": {
        "power", "power_kw", "real_power", "real_power_kw",
        "active_power_output",
    },
    "reactive_power_kvar": {
        "reactive_power", "reactive_power_kvar", "kvar",
        "reactive_kvar",
    },
    "oil_temperature_c": {
        "oil_temperature_c", "oil_temperature",
        "oil_temp", "top_oil_temperature",
        "top_oil_temp",
    },
    "winding_temperature_c": {
        "winding_temperature_c", "winding_temperature",
        "winding_temp", "hotspot_temperature",
        "hot_spot_temperature", "winding_hotspot_temperature",
    },
    "ambient_temperature_c": {
        "ambient_temperature_c", "ambient_temperature",
        "ambient_temp", "surrounding_temperature",
        "surrounding_temp",
    },
    "temperature_c": {
        "temperature", "temperature_c", "temp", "temp_c",
        "transformer_temperature",
    },
    "tap_position": {
        "tap_position", "tap_changer_position",
        "tap_number", "tap_setting",
        "on_load_tap_changer_position",
    },
    "thd_percent": {
        "thd", "thd_percent", "total_harmonic_distortion",
        "harmonic_distortion",
    },
    "power_factor": {
        "power_factor", "pf", "cos_phi", "cosphi",
    },
    "breaker_status": {
        "breaker_status", "breaker_state", "switch_status",
        "circuit_breaker_status",
    },
    "outage": {
        "outage", "outage_flag", "interruption",
        "interruption_flag", "power_interruption",
    },
    "fault_label": {
        "fault", "fault_type", "fault_label",
        "failure_type", "event_type",
    },
}


@dataclass
class ParsedDataset:
    """Normalized customer dataset and its detected schema."""

    dataframe: pd.DataFrame
    metadata: dict[str, Any]
    detected_fields: dict[str, str]
    dataset_type: str


class IngestionError(ValueError):
    """Raised when an uploaded dataset cannot be safely parsed."""


def _normalize_column_name(name: Any) -> str:
    """Normalize a column name for matching without changing its display name."""
    value = str(name).strip().lower()
    value = value.replace("-", "_").replace(" ", "_")
    value = value.replace("/", "_").replace(".", "_")

    while "__" in value:
        value = value.replace("__", "_")

    return value.strip("_")


def _load_csv(content: bytes) -> pd.DataFrame:
    """Load CSV and validate original headers before pandas modifies them."""

    decoded = None

    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            decoded = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise IngestionError(
            "The CSV file uses an unsupported text encoding."
        )

    # Validate original CSV headers before pandas renames them.
    try:
        reader = csv.reader(StringIO(decoded))
        headers = next(reader, None)
    except csv.Error as exc:
        raise IngestionError(
            f"Could not read CSV headers: {exc}"
        ) from exc

    if not headers:
        raise IngestionError("The CSV file is empty.")

    if any(not str(header).strip() for header in headers):
        raise IngestionError(
            "The dataset contains one or more empty column names."
        )

    normalized_headers = [
        _normalize_column_name(header)
        for header in headers
    ]

    if len(normalized_headers) != len(set(normalized_headers)):
        raise IngestionError(
            "The dataset contains duplicate column names."
        )

    try:
        return pd.read_csv(
            StringIO(decoded),
            on_bad_lines="error",
            low_memory=False,
        )
    except pd.errors.EmptyDataError as exc:
        raise IngestionError("The CSV file is empty.") from exc
    except (pd.errors.ParserError, csv.Error) as exc:
        raise IngestionError(
            f"Could not parse the CSV file: {exc}"
        ) from exc


def _load_xlsx(content: bytes) -> pd.DataFrame:
    """Load the first worksheet from an XLSX workbook."""
    try:
        return pd.read_excel(
            BytesIO(content),
            engine="openpyxl",
            sheet_name=0,
        )
    except Exception as exc:
        raise IngestionError(
            f"Could not read the Excel workbook: {exc}"
        ) from exc


def _load_json(content: bytes) -> pd.DataFrame:
    """Load JSON arrays or objects containing tabular records."""
    try:
        payload = json.loads(content.decode("utf-8-sig"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise IngestionError(
            f"Invalid JSON file: {exc}"
        ) from exc

    if isinstance(payload, list):
        records = payload

    elif isinstance(payload, dict):
        records = None

        for key in ("data", "records", "readings", "measurements"):
            if isinstance(payload.get(key), list):
                records = payload[key]
                break

        if records is None:
            records = [payload]

    else:
        raise IngestionError(
            "JSON must contain an array of records or an object."
        )

    if not records:
        raise IngestionError("The JSON file contains no records.")

    if not all(isinstance(record, dict) for record in records):
        raise IngestionError(
            "JSON records must be objects with named fields."
        )

    try:
        return pd.json_normalize(records, sep="_")
    except Exception as exc:
        raise IngestionError(
            f"Could not convert JSON records into a table: {exc}"
        ) from exc


def detect_schema(dataframe: pd.DataFrame) -> dict[str, str]:
    """
    Detect known GridPulse fields.

    Returns canonical field name -> original customer column name.
    Unknown columns are preserved in the dataframe.
    """
    normalized_columns = {
        _normalize_column_name(column): str(column)
        for column in dataframe.columns
    }

    detected: dict[str, str] = {}

    for canonical_name, aliases in FIELD_ALIASES.items():
        for alias in sorted(aliases):
            if alias in normalized_columns:
                detected[canonical_name] = normalized_columns[alias]
                break

    return detected


def _classify_dataset(detected_fields: dict[str, str]) -> str:
    """Provide a cautious classification based on detected columns."""
    fields = set(detected_fields)

    if "outage" in fields or "fault_label" in fields:
        return "operational_events_or_labeled_telemetry"

    if {
        "transformer_id",
        "rated_capacity_kva",
        "oil_temperature_c",
        "winding_temperature_c",
        "ambient_temperature_c",
        "tap_position",
    } & fields:
        return "transformer_telemetry"

    if {"frequency_hz", "voltage_v", "load_kw"} & fields:
        return "electrical_telemetry"

    if {"solar_kw", "wind_kw"} & fields:
        return "renewable_generation"

    if {
        "temperature_c",
        "oil_temperature_c",
        "winding_temperature_c",
        "ambient_temperature_c",
    } & fields:
        return "equipment_health"

    return "general_tabular_data"


def parse_uploaded_file(
    filename: str,
    content: bytes,
) -> ParsedDataset:
    """
    Parse a customer-uploaded CSV, XLSX, or JSON file.

    This function does not write files, access the NESO dataset,
    modify trained models, or trigger model retraining.
    """
    if not filename or not str(filename).strip():
        raise IngestionError("A filename is required.")

    # Reject path-like filenames rather than trusting user-supplied paths.
    if Path(filename).name != filename or "/" in filename or "\\" in filename:
        raise IngestionError("Invalid filename.")

    extension = Path(filename).suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise IngestionError(
            "Unsupported file format. Upload CSV, XLSX, or JSON."
        )

    if not isinstance(content, bytes) or not content:
        raise IngestionError("The uploaded file is empty.")

    if len(content) > MAX_UPLOAD_BYTES:
        raise IngestionError("The upload exceeds the 20 MB size limit.")

    try:
        if extension == ".csv":
            dataframe = _load_csv(content)
        elif extension == ".xlsx":
            dataframe = _load_xlsx(content)
        else:
            dataframe = _load_json(content)

    except IngestionError:
        raise
    except Exception as exc:
        raise IngestionError(
            f"Unable to process the uploaded file: {exc}"
        ) from exc

    if dataframe.empty:
        raise IngestionError("The uploaded file contains no data rows.")

    if len(dataframe) > MAX_ROWS:
        raise IngestionError(
            f"The dataset exceeds the {MAX_ROWS:,}-row limit."
        )

    if len(dataframe.columns) > MAX_COLUMNS:
        raise IngestionError(
            f"The dataset exceeds the {MAX_COLUMNS}-column limit."
        )

    if any(str(column).strip() == "" for column in dataframe.columns):
        raise IngestionError(
            "The dataset contains one or more empty column names."
        )

    normalized_columns = [
        _normalize_column_name(column)
        for column in dataframe.columns
    ]

    if len(normalized_columns) != len(set(normalized_columns)):
        raise IngestionError(
            "The dataset contains duplicate column names."
        )

    # Remove rows that are completely empty.
    dataframe = dataframe.dropna(how="all").reset_index(drop=True)

    if dataframe.empty:
        raise IngestionError(
            "The uploaded file contains no non-empty data rows."
        )

    detected_fields = detect_schema(dataframe)
    dataset_type = _classify_dataset(detected_fields)

    metadata = {
        "filename": Path(filename).name,
        "file_format": extension.lstrip("."),
        "file_size_bytes": len(content),
        "row_count": len(dataframe),
        "column_count": len(dataframe.columns),
        "columns": [str(column) for column in dataframe.columns],
        "detected_field_count": len(detected_fields),
        "detected_fields": detected_fields,
        "dataset_type": dataset_type,
    }

    return ParsedDataset(
        dataframe=dataframe,
        metadata=metadata,
        detected_fields=detected_fields,
        dataset_type=dataset_type,
    )
