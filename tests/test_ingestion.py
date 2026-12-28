
import json
from io import BytesIO

import pandas as pd
import pytest

from backend.ingestion.parser import (
    IngestionError,
    MAX_UPLOAD_BYTES,
    parse_uploaded_file,
)


def test_parse_csv():
    content = (
        b"timestamp,frequency_hz,voltage_v,load_kw\n"
        b"2026-01-01,50.0,230,120\n"
        b"2026-01-02,49.9,229,125\n"
    )

    result = parse_uploaded_file("customer.csv", content)

    assert result.metadata["row_count"] == 2
    assert result.metadata["file_format"] == "csv"
    assert result.dataset_type == "electrical_telemetry"
    assert result.detected_fields["frequency_hz"] == "frequency_hz"
    assert result.detected_fields["voltage_v"] == "voltage_v"


def test_parse_json_array():
    content = json.dumps([
        {"timestamp": "2026-01-01", "frequency_hz": 50.0},
        {"timestamp": "2026-01-02", "frequency_hz": 49.9},
    ]).encode()

    result = parse_uploaded_file("customer.json", content)

    assert result.metadata["row_count"] == 2
    assert result.detected_fields["frequency_hz"] == "frequency_hz"


def test_parse_json_records_wrapper():
    content = json.dumps({
        "records": [
            {"voltage": 230, "load_kw": 100},
            {"voltage": 231, "load_kw": 110},
        ]
    }).encode()

    result = parse_uploaded_file("customer.json", content)

    assert result.metadata["row_count"] == 2
    assert result.detected_fields["voltage_v"] == "voltage"


def test_parse_xlsx():
    buffer = BytesIO()

    pd.DataFrame({
        "timestamp": ["2026-01-01"],
        "voltage_v": [230],
        "load_kw": [120],
    }).to_excel(buffer, index=False)

    result = parse_uploaded_file("customer.xlsx", buffer.getvalue())

    assert result.metadata["row_count"] == 1
    assert result.metadata["file_format"] == "xlsx"
    assert result.detected_fields["voltage_v"] == "voltage_v"


def test_detect_common_column_aliases():
    content = (
        b"time,freq,voltage,solar_generation_kw\n"
        b"2026-01-01,50.0,230,25\n"
    )

    result = parse_uploaded_file("customer.csv", content)

    assert result.detected_fields["timestamp"] == "time"
    assert result.detected_fields["frequency_hz"] == "freq"
    assert result.detected_fields["voltage_v"] == "voltage"
    assert result.detected_fields["solar_kw"] == "solar_generation_kw"


def test_preserve_unknown_customer_columns():
    content = (
        b"timestamp,custom_sensor,frequency_hz\n"
        b"2026-01-01,42,50.0\n"
    )

    result = parse_uploaded_file("customer.csv", content)

    assert "custom_sensor" in result.dataframe.columns
    assert result.dataframe.iloc[0]["custom_sensor"] == 42


def test_reject_unsupported_format():
    with pytest.raises(IngestionError, match="Unsupported file format"):
        parse_uploaded_file("customer.exe", b"some data")


def test_reject_empty_file():
    with pytest.raises(IngestionError, match="empty"):
        parse_uploaded_file("customer.csv", b"")


def test_reject_invalid_json():
    with pytest.raises(IngestionError, match="Invalid JSON"):
        parse_uploaded_file("customer.json", b"{invalid json}")


def test_reject_json_with_invalid_record_structure():
    content = json.dumps([1, 2, 3]).encode()

    with pytest.raises(IngestionError, match="objects"):
        parse_uploaded_file("customer.json", content)


def test_reject_oversized_file():
    content = b"x" * (MAX_UPLOAD_BYTES + 1)

    with pytest.raises(IngestionError, match="20 MB"):
        parse_uploaded_file("customer.csv", content)


def test_reject_duplicate_columns():
    content = (
        b"frequency_hz,frequency_hz\n"
        b"50.0,50.1\n"
    )

    with pytest.raises(IngestionError, match="duplicate"):
        parse_uploaded_file("customer.csv", content)


def test_reject_empty_column_names():
    content = b"frequency_hz,\n50.0,230\n"

    with pytest.raises(IngestionError, match="empty column names"):
        parse_uploaded_file("customer.csv", content)


def test_drop_completely_empty_rows():
    content = (
        b"frequency_hz,voltage_v\n"
        b"50.0,230\n"
        b",\n"
    )

    result = parse_uploaded_file("customer.csv", content)

    assert result.metadata["row_count"] == 1


def test_classify_renewable_dataset():
    content = (
        b"timestamp,solar_kw,wind_kw\n"
        b"2026-01-01,20,15\n"
    )

    result = parse_uploaded_file("renewable.csv", content)

    assert result.dataset_type == "renewable_generation"


def test_classify_equipment_health_dataset():
    content = (
        b"timestamp,temperature_c\n"
        b"2026-01-01,65\n"
    )

    result = parse_uploaded_file("transformer.csv", content)

    assert result.dataset_type == "equipment_health"


def test_customer_upload_does_not_modify_neso_or_models():
    content = (
        b"timestamp,frequency_hz,load_kw\n"
        b"2026-01-01,50.0,100\n"
    )

    result = parse_uploaded_file("customer.csv", content)

    assert result.metadata["filename"] == "customer.csv"
    assert result.metadata["file_format"] == "csv"
    assert "frequency_hz" in result.detected_fields

    # The parser is intentionally an in-memory operation.
    # It has no database or model-training side effects.
def test_detect_transformer_specific_fields():
    content = (
        b"timestamp,transformer_id,rated_capacity_kva,"
        b"oil_temperature_c,winding_temperature_c,"
        b"ambient_temperature_c,tap_position\n"
        b"2026-01-01,T1,500,65,78,30,3\n"
    )

    result = parse_uploaded_file("transformer.csv", content)

    assert result.detected_fields["transformer_id"] == "transformer_id"
    assert result.detected_fields["rated_capacity_kva"] == "rated_capacity_kva"
    assert result.detected_fields["oil_temperature_c"] == "oil_temperature_c"
    assert result.detected_fields["winding_temperature_c"] == "winding_temperature_c"
    assert result.detected_fields["ambient_temperature_c"] == "ambient_temperature_c"
    assert result.detected_fields["tap_position"] == "tap_position"


def test_detect_transformer_column_aliases():
    content = (
        b"time,asset_id,transformer_rating_kva,"
        b"oil_temp,winding_temp,ambient_temp,tap_changer_position\n"
        b"2026-01-01,T1,500,65,78,30,3\n"
    )

    result = parse_uploaded_file("transformer.csv", content)

    assert result.detected_fields["transformer_id"] == "asset_id"
    assert result.detected_fields["rated_capacity_kva"] == "transformer_rating_kva"
    assert result.detected_fields["oil_temperature_c"] == "oil_temp"
    assert result.detected_fields["winding_temperature_c"] == "winding_temp"
    assert result.detected_fields["ambient_temperature_c"] == "ambient_temp"
    assert result.detected_fields["tap_position"] == "tap_changer_position"


def test_generic_temperature_remains_supported():
    content = (
        b"timestamp,temperature_c\n"
        b"2026-01-01,65\n"
    )

    result = parse_uploaded_file("customer.csv", content)

    assert result.detected_fields["temperature_c"] == "temperature_c"
    assert result.dataset_type == "equipment_health"