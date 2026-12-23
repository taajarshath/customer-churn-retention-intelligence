import pandas as pd
import pytest
from pandera.errors import SchemaErrors

from src.dataset_contract import COLUMNS, validate_records


@pytest.fixture
def valid_record():
    values = [
        "TEST-001", "Female", "0", "Yes", "No",
        "12", "Yes", "No", "DSL",
        "Yes", "No", "Yes", "No", "Yes", "No",
        "One year", "Yes", "Electronic check",
        "50.25", "603.00", "No",
    ]
    return pd.DataFrame([values], columns=COLUMNS, dtype=object)


def test_valid_record(valid_record):
    result = validate_records(valid_record)
    assert result.shape == (1, 21)


def test_raw_input_unchanged(valid_record):
    original = valid_record.copy(deep=True)
    validate_records(valid_record)
    pd.testing.assert_frame_equal(valid_record, original)


def test_nullable_total_charges(valid_record):
    valid_record.loc[0, "TotalCharges"] = " "
    result = validate_records(valid_record)
    assert result["TotalCharges"].isna().sum() == 1


@pytest.mark.parametrize("column,value", [
    ("customerID", ""),
    ("gender", "Unexpected"),
    ("SeniorCitizen", "2"),
    ("tenure", "-1"),
    ("PhoneService", "Unknown"),
    ("PhoneService", "No"),
    ("InternetService", "No"),
    ("Contract", "Invalid"),
    ("PaymentMethod", "Unknown"),
    ("MonthlyCharges", "-10"),
    ("MonthlyCharges", "0"),
    ("TotalCharges", "-100"),
    ("Churn", "Unknown"),
    ("Churn", ""),
])
def test_schema_rejects_invalid_values(valid_record, column, value):
    valid_record.loc[0, column] = value

    with pytest.raises(SchemaErrors):
        validate_records(valid_record)


@pytest.mark.parametrize("column,value", [
    ("tenure", "1.5"),
    ("SeniorCitizen", "0.5"),
    ("MonthlyCharges", "invalid"),
    ("MonthlyCharges", ""),
    ("TotalCharges", "NaN"),
    ("TotalCharges", "Infinity"),
])
def test_numeric_parser_rejects_invalid_values(valid_record, column, value):
    valid_record.loc[0, column] = value

    with pytest.raises(ValueError):
        validate_records(valid_record)


def test_missing_column(valid_record):
    frame = valid_record.drop(columns=["Churn"])

    with pytest.raises(ValueError):
        validate_records(frame)


def test_unexpected_column(valid_record):
    valid_record["Unexpected"] = "value"

    with pytest.raises(ValueError):
        validate_records(valid_record)


def test_duplicate_rows(valid_record):
    frame = pd.concat([valid_record, valid_record], ignore_index=True)

    with pytest.raises(ValueError):
        validate_records(frame)


def test_duplicate_customer_ids(valid_record):
    second = valid_record.copy(deep=True)
    second.loc[0, "tenure"] = "15"

    frame = pd.concat([valid_record, second], ignore_index=True)

    with pytest.raises(SchemaErrors):
        validate_records(frame)


def test_empty_dataset(valid_record):
    with pytest.raises(ValueError):
        validate_records(valid_record.iloc[0:0])
