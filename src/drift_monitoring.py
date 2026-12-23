"""Descriptive synthetic data and prediction drift simulation."""

import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from scipy.stats import ks_2samp

from src.churn_inference import (
    FEATURES,
    score_batch,
    validate_features,
)
from src.retention_engine import (
    load_registered_model,
    synthetic_portfolio,
)

NUMERICAL = {"tenure", "MonthlyCharges", "TotalCharges"}
LIMIT = 0.25


def categorical_distance(reference, current):
    first = reference.value_counts(normalize=True, dropna=False)
    second = current.value_counts(normalize=True, dropna=False)

    first, second = first.align(second, fill_value=0)

    return float(0.5 * (first - second).abs().sum())


def numerical_distance(reference, current):
    first = reference.dropna()
    second = current.dropna()

    if first.empty or second.empty:
        return float(first.empty != second.empty)

    return float(ks_2samp(first, second).statistic)


def compare(reference, current):
    reference = validate_features(reference)
    current = validate_features(current)

    results = []

    for feature in FEATURES:
        if feature in NUMERICAL:
            method = "KS statistic"
            distance = numerical_distance(
                reference[feature],
                current[feature],
            )
        else:
            method = "Total variation distance"
            distance = categorical_distance(
                reference[feature],
                current[feature],
            )

        missing_change = abs(
            reference[feature].isna().mean() - current[feature].isna().mean()
        )

        results.append(
            {
                "Feature": feature,
                "Method": method,
                "Distance": distance,
                "MissingRateChange": float(missing_change),
                "SyntheticAlert": max(distance, missing_change) >= LIMIT,
            }
        )

    return pd.DataFrame(results)


def main():
    _, reference = synthetic_portfolio()

    shifted = reference.copy()
    shifted["tenure"] = 1
    shifted["MonthlyCharges"] += 20
    shifted["TotalCharges"] = shifted["tenure"] * shifted["MonthlyCharges"]
    shifted["Contract"] = "Month-to-month"

    stable = compare(reference, reference.copy())
    drift = compare(reference, shifted)

    if stable["SyntheticAlert"].any():
        raise ValueError("Unexpected identical-sample drift alert")

    if not drift["SyntheticAlert"].any():
        raise ValueError("Expected synthetic shift was not detected")

    model = load_registered_model()

    original = score_batch(model, reference)
    changed = score_batch(model, shifted)

    score_distance = numerical_distance(
        original["churn_probability"],
        changed["churn_probability"],
    )

    output = Path("reports/monitoring")
    output.mkdir(exist_ok=False)

    stable.to_csv(output / "stable_reference.csv", index=False)
    drift.to_csv(output / "synthetic_drift.csv", index=False)

    summary = {
        "reference_rows": len(reference),
        "shifted_rows": len(shifted),
        "features": len(FEATURES),
        "stable_alerts": int(stable["SyntheticAlert"].sum()),
        "synthetic_drift_alerts": int(drift["SyntheticAlert"].sum()),
        "prediction_score_ks": score_distance,
        "alert_threshold": LIMIT,
        "simulation_only": True,
        "actual_model_performance_measured": False,
        "holdout_re_evaluated": False,
    }

    (output / "drift_summary.json").write_text(
        json.dumps(summary, indent=2),
        encoding="utf-8",
    )

    drift = drift.sort_values("Distance", ascending=True)

    figure = go.Figure(
        go.Bar(
            x=drift["Distance"],
            y=drift["Feature"],
            orientation="h",
            marker_color=[
                "#dc2626" if alert else "#0f766e" for alert in drift["SyntheticAlert"]
            ],
        )
    )

    figure.add_vline(x=LIMIT, line_dash="dash")

    figure.update_layout(
        title="Synthetic Data Drift — Illustrative Monitoring",
        template="plotly_white",
        height=650,
        xaxis_title="Descriptive distribution distance",
        margin={"l": 160, "r": 40, "t": 70, "b": 50},
    )

    figure.write_html(
        str(output / "DRIFT_DASHBOARD.html"),
        include_plotlyjs=True,
        full_html=True,
    )

    print("PASS | Identical reference control")
    print("PASS | Synthetic feature shift detection")
    print("PASS | Frozen registered model scoring")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
