"""Hypothetical retention planning using a registered model."""

import json
import math
import tempfile
from dataclasses import dataclass
from pathlib import Path

import mlflow
import mlflow.sklearn
import pandas as pd

from src.churn_inference import (
    MODEL_SHA256,
    THRESHOLD,
    score_batch,
    sha256,
    synthetic_customers,
)
from src.mlflow_registry import configure_tracking, model_manifest

HOME = Path.home() / ".local/share/churn-retention"
ROOT = HOME / "phase09"

MODEL_NAME = "customer-churn-classifier"
MODEL_VERSION = "1"
MODEL_URI = f"models:/{MODEL_NAME}/{MODEL_VERSION}"


@dataclass(frozen=True)
class Scenario:
    budget: int = 300
    contact_cost: int = 15
    relative_risk_reduction: float = 0.25
    months: int = 6
    contribution_margin: float = 0.40

    def __post_init__(self):
        if not isinstance(self.budget, int) or self.budget < 0:
            raise ValueError("Budget must be a nonnegative integer")

        if not isinstance(self.contact_cost, int) or self.contact_cost <= 0:
            raise ValueError("Contact cost must be a positive integer")

        if not isinstance(self.months, int) or not 1 <= self.months <= 36:
            raise ValueError("Months must be between 1 and 36")

        for value in (
            self.relative_risk_reduction,
            self.contribution_margin,
        ):
            if not math.isfinite(value) or not 0 <= value <= 1:
                raise ValueError("Scenario fractions must be between 0 and 1")


def load_registered_model():
    frozen_path = HOME / "phase08/frozen_candidate.joblib"

    if sha256(frozen_path) != MODEL_SHA256:
        raise ValueError("Frozen source artifact integrity mismatch")

    receipt = json.loads((ROOT / "registry_receipt.json").read_text())

    expected_manifest = json.loads((ROOT / "model_manifest.json").read_text())

    if receipt["model_uri"] != MODEL_URI:
        raise ValueError("Unexpected model version")

    if receipt["frozen_artifact_sha256"] != MODEL_SHA256:
        raise ValueError("Unexpected model provenance")

    if float(receipt["threshold"]) != THRESHOLD:
        raise ValueError("Unexpected decision threshold")

    client = configure_tracking()

    version = client.get_model_version(MODEL_NAME, MODEL_VERSION)

    if version.run_id != receipt["run_id"]:
        raise ValueError("Model registry lineage mismatch")

    with tempfile.TemporaryDirectory(dir=ROOT) as directory:
        downloaded = Path(
            mlflow.artifacts.download_artifacts(
                artifact_uri=MODEL_URI,
                dst_path=directory,
            )
        )

        if model_manifest(downloaded) != expected_manifest:
            raise ValueError("Registered model integrity mismatch")

        return mlflow.sklearn.load_model(str(downloaded))


def synthetic_portfolio():
    templates = synthetic_customers().to_dict("records")
    customers = []

    for index in range(24):
        row = dict(templates[index % 2])

        tenure = 1 + index * 3

        row["tenure"] = tenure
        row["MonthlyCharges"] = float(50 + index * 2)
        row["TotalCharges"] = tenure * row["MonthlyCharges"]

        row["Contract"] = [
            "Month-to-month",
            "One year",
            "Two year",
        ][index % 3]

        customers.append(row)

    frame = pd.DataFrame(customers)

    identifiers = [f"SYN-{i + 1:03d}" for i in range(len(frame))]

    return identifiers, frame


def score_portfolio():
    model = load_registered_model()
    identifiers, features = synthetic_portfolio()

    scores = score_batch(model, features)

    return pd.DataFrame(
        {
            "Customer": identifiers,
            "ChurnProbability": scores["churn_probability"],
            "MonthlyCharges": features["MonthlyCharges"],
        }
    )


def allocate_retention(portfolio, scenario):
    required = {
        "Customer",
        "ChurnProbability",
        "MonthlyCharges",
    }

    if not required.issubset(portfolio.columns):
        raise ValueError("Missing retention portfolio fields")

    if portfolio["Customer"].isna().any():
        raise ValueError("Missing customer identifier")

    if portfolio["Customer"].duplicated().any():
        raise ValueError("Duplicate customer identifier")

    result = portfolio.copy()

    for column in ("ChurnProbability", "MonthlyCharges"):
        result[column] = pd.to_numeric(
            result[column],
            errors="raise",
        )

        if not result[column].map(math.isfinite).all():
            raise ValueError("Non-finite portfolio value")

    if not result["ChurnProbability"].between(0, 1).all():
        raise ValueError("Invalid churn score")

    if (result["MonthlyCharges"] < 0).any():
        raise ValueError("Invalid monthly charge")

    result["HypotheticalRetainedValue"] = (
        result["MonthlyCharges"] * scenario.months * scenario.contribution_margin
    )

    result["ExpectedAvoidedChurn"] = (
        result["ChurnProbability"] * scenario.relative_risk_reduction
    )

    result["ExpectedBenefit"] = (
        result["ExpectedAvoidedChurn"] * result["HypotheticalRetainedValue"]
    )

    result["ExpectedNetBenefit"] = result["ExpectedBenefit"] - scenario.contact_cost

    result = result.sort_values(
        ["ExpectedNetBenefit", "Customer"],
        ascending=[False, True],
    ).reset_index(drop=True)

    eligible = result[
        (result["ChurnProbability"] >= THRESHOLD) & (result["ExpectedNetBenefit"] > 0)
    ]

    available_slots = scenario.budget // scenario.contact_cost
    chosen = eligible.head(available_slots)

    result["Selected"] = result["Customer"].isin(chosen["Customer"])

    selected = result[result["Selected"]]

    spent = len(selected) * scenario.contact_cost
    benefit = float(selected["ExpectedBenefit"].sum())
    avoided = float(selected["ExpectedAvoidedChurn"].sum())

    summary = {
        "customers": len(result),
        "high_risk_customers": int((result["ChurnProbability"] >= THRESHOLD).sum()),
        "eligible_customers": len(eligible),
        "selected_customers": len(selected),
        "budget": scenario.budget,
        "budget_used": spent,
        "budget_remaining": scenario.budget - spent,
        "hypothetical_expected_benefit": benefit,
        "hypothetical_net_benefit": benefit - spent,
        "hypothetical_avoided_churn": avoided,
    }

    if spent > scenario.budget:
        raise ValueError("Budget allocation exceeded limit")

    return result, summary
