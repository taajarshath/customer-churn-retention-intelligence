from pathlib import Path
from decimal import Decimal, InvalidOperation
import csv

import numpy as np
import pandas as pd
import pandera.pandas as pa


COLUMNS = [
    "customerID", "gender", "SeniorCitizen", "Partner",
    "Dependents", "tenure", "PhoneService", "MultipleLines",
    "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV",
    "StreamingMovies", "Contract", "PaperlessBilling",
    "PaymentMethod", "MonthlyCharges", "TotalCharges", "Churn",
]

BINARY = ["Yes", "No"]

INTERNET_SERVICES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]


def category(values):
    return pa.Column(object, pa.Check.isin(values), nullable=False)


rules = {
    "customerID": pa.Column(
        object,
        pa.Check(lambda s: s.map(
            lambda value: isinstance(value, str)
            and bool(value.strip())
            and value == value.strip()
        )),
        unique=True,
        nullable=False,
    ),
    "gender": category(["Female", "Male"]),
    "SeniorCitizen": pa.Column(int, pa.Check.isin([0, 1])),
    "Partner": category(BINARY),
    "Dependents": category(BINARY),
    "tenure": pa.Column(int, pa.Check.ge(0)),
    "PhoneService": category(BINARY),
    "MultipleLines": category(["Yes", "No", "No phone service"]),
    "InternetService": category(["DSL", "Fiber optic", "No"]),
}

for field in INTERNET_SERVICES:
    rules[field] = category(["Yes", "No", "No internet service"])

rules.update({
    "Contract": category([
        "Month-to-month", "One year", "Two year"
    ]),
    "PaperlessBilling": category(BINARY),
    "PaymentMethod": category([
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    ]),
    "MonthlyCharges": pa.Column(
        float,
        [pa.Check.gt(0), pa.Check(lambda s: np.isfinite(s))],
    ),
    "TotalCharges": pa.Column(
        float,
        [pa.Check.ge(0), pa.Check(lambda s: np.isfinite(s))],
        nullable=True,
    ),
    "Churn": category(BINARY),
})


def phone_consistency(frame):
    return (
        (frame["PhoneService"] == "No")
        == (frame["MultipleLines"] == "No phone service")
    )


def internet_consistency(frame):
    result = pd.Series(True, index=frame.index)

    for field in INTERNET_SERVICES:
        result &= (
            (frame["InternetService"] == "No")
            == (frame[field] == "No internet service")
        )

    return result


SCHEMA = pa.DataFrameSchema(
    rules,
    strict=True,
    ordered=True,
    coerce=False,
    checks=[
        pa.Check(phone_consistency),
        pa.Check(internet_consistency),
    ],
)


def parse_numeric(value, field, integer=False, nullable=False):
    text = str(value).strip()

    if not text:
        if nullable:
            return np.nan
        raise ValueError(f"Missing numeric value in {field}")

    try:
        number = Decimal(text)
    except InvalidOperation:
        raise ValueError(f"Invalid numeric value in {field}") from None

    if not number.is_finite():
        raise ValueError(f"Nonfinite numeric value in {field}")

    if integer:
        if number != number.to_integral_value():
            raise ValueError(f"Noninteger value in {field}")
        return int(number)

    return float(number)


def validate_records(frame):
    if list(frame.columns) != COLUMNS:
        raise ValueError("Unexpected dataset columns or column order")

    if frame.empty:
        raise ValueError("Dataset must not be empty")

    if frame.duplicated().any():
        raise ValueError("Exact duplicate records detected")

    # Create a temporary typed validation view.
    # Never change the supplied raw DataFrame.
    typed = frame.copy(deep=True)

    for field in ("SeniorCitizen", "tenure"):
        typed[field] = pd.Series(
            [
                parse_numeric(value, field, integer=True)
                for value in typed[field]
            ],
            index=typed.index,
            dtype="int64",
        )

    for field in ("MonthlyCharges", "TotalCharges"):
        typed[field] = pd.Series(
            [
                parse_numeric(
                    value,
                    field,
                    nullable=(field == "TotalCharges"),
                )
                for value in typed[field]
            ],
            index=typed.index,
            dtype="float64",
        )

    for field in COLUMNS:
        if field not in {
            "SeniorCitizen", "tenure", "MonthlyCharges", "TotalCharges"
        }:
            typed[field] = typed[field].astype(object)

    if typed.duplicated().any():
        raise ValueError("Duplicate typed records detected")

    return SCHEMA.validate(typed, lazy=True)


def validate_csv(path):
    with Path(path).open(
        "r", encoding="utf-8-sig", newline=""
    ) as file:
        reader = csv.reader(file, strict=True)
        header = next(reader)

        if header != COLUMNS:
            raise ValueError("Unexpected CSV header")

        rows = list(reader)

    if any(len(row) != len(COLUMNS) for row in rows):
        raise ValueError("Invalid CSV record width")

    raw = pd.DataFrame(rows, columns=header, dtype=object)

    return validate_records(raw)
