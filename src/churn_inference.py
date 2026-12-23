"""Validated batch inference for the frozen churn model."""

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

MODEL_SHA256 = "b652265359699c04543d5d0faf3ed777cb7adabc19d4b5652c80e907fab3f6a8"

THRESHOLD = 0.20

FEATURES = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges",
]

BINARY = {"Yes", "No"}

INTERNET_OPTIONS = {
    "Yes",
    "No",
    "No internet service",
}

CATEGORIES = {
    "gender": {"Male", "Female"},
    "Partner": BINARY,
    "Dependents": BINARY,
    "PhoneService": BINARY,
    "MultipleLines": {"Yes", "No", "No phone service"},
    "InternetService": {"DSL", "Fiber optic", "No"},
    "OnlineSecurity": INTERNET_OPTIONS,
    "OnlineBackup": INTERNET_OPTIONS,
    "DeviceProtection": INTERNET_OPTIONS,
    "TechSupport": INTERNET_OPTIONS,
    "StreamingTV": INTERNET_OPTIONS,
    "StreamingMovies": INTERNET_OPTIONS,
    "Contract": {"Month-to-month", "One year", "Two year"},
    "PaperlessBilling": BINARY,
    "PaymentMethod": {
        "Electronic check",
        "Mailed check",
        "Bank transfer (automatic)",
        "Credit card (automatic)",
    },
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_features(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise ValueError("An empty batch cannot be scored")

    if frame.columns.duplicated().any():
        raise ValueError("Duplicate feature names")

    if set(frame.columns) != set(FEATURES):
        raise ValueError("Input feature schema mismatch")

    result = frame.loc[:, FEATURES].copy()

    for feature, allowed in CATEGORIES.items():
        if not result[feature].isin(allowed).all():
            raise ValueError(f"Invalid category: {feature}")

    for feature in (
        "SeniorCitizen",
        "tenure",
        "MonthlyCharges",
        "TotalCharges",
    ):
        values = pd.to_numeric(result[feature], errors="raise")

        if np.isinf(values).any():
            raise ValueError(f"Non-finite numeric value: {feature}")

        if feature != "TotalCharges" and values.isna().any():
            raise ValueError(f"Missing numeric value: {feature}")

        if (values.dropna() < 0).any():
            raise ValueError(f"Negative numeric value: {feature}")

        result[feature] = values

    if not result["SeniorCitizen"].isin([0, 1]).all():
        raise ValueError("Invalid SeniorCitizen value")

    tenure = result["tenure"]

    if ((tenure > 72) | (tenure % 1 != 0)).any():
        raise ValueError("Invalid tenure")

    result["SeniorCitizen"] = result["SeniorCitizen"].astype(int)
    result["tenure"] = tenure.astype(int)

    no_phone = result["PhoneService"].eq("No")
    no_lines = result["MultipleLines"].eq("No phone service")

    if not no_phone.equals(no_lines):
        raise ValueError("Inconsistent phone service information")

    no_internet = result["InternetService"].eq("No")

    for feature in (
        "OnlineSecurity",
        "OnlineBackup",
        "DeviceProtection",
        "TechSupport",
        "StreamingTV",
        "StreamingMovies",
    ):
        unavailable = result[feature].eq("No internet service")

        if not no_internet.equals(unavailable):
            raise ValueError(f"Inconsistent service information: {feature}")

    missing_total = result["TotalCharges"].isna()

    if (missing_total & tenure.ne(0)).any():
        raise ValueError("Missing TotalCharges requires zero tenure")

    return result


def score_batch(model, frame: pd.DataFrame) -> pd.DataFrame:
    validated = validate_features(frame)

    classes = list(model.classes_)

    if classes != [0, 1]:
        raise ValueError("Unexpected model target classes")

    probabilities = np.asarray(
        model.predict_proba(validated),
        dtype=float,
    )

    if probabilities.shape != (len(validated), 2):
        raise ValueError("Unexpected prediction shape")

    if not np.isfinite(probabilities).all():
        raise ValueError("Non-finite prediction")

    if ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError("Probability outside valid range")

    if not np.allclose(probabilities.sum(axis=1), 1):
        raise ValueError("Invalid probability distribution")

    churn_probability = probabilities[:, 1]

    return pd.DataFrame(
        {
            "churn_probability": churn_probability,
            "churn_prediction": (churn_probability >= THRESHOLD).astype(int),
        }
    )


def synthetic_customers() -> pd.DataFrame:
    first = {
        "gender": "Female",
        "SeniorCitizen": 0,
        "Partner": "No",
        "Dependents": "No",
        "tenure": 3,
        "PhoneService": "Yes",
        "MultipleLines": "No",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "OnlineBackup": "No",
        "DeviceProtection": "No",
        "TechSupport": "No",
        "StreamingTV": "Yes",
        "StreamingMovies": "No",
        "Contract": "Month-to-month",
        "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check",
        "MonthlyCharges": 85.0,
        "TotalCharges": 255.0,
    }

    second = {
        **first,
        "tenure": 60,
        "Contract": "Two year",
        "Partner": "Yes",
        "OnlineSecurity": "Yes",
        "TechSupport": "Yes",
        "PaymentMethod": "Credit card (automatic)",
        "TotalCharges": 5100.0,
    }

    return pd.DataFrame([first, second], columns=FEATURES)
