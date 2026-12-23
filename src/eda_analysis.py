import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from scipy import stats

from src.dataset_contract import validate_csv

RAW = Path("data/Telco-Customer-Churn.csv")
OUTPUT = Path("reports/eda")

RAW_SHA256 = (
    "16320c9c1ec72448db59aa0a26a0b954"
    "01046bef5d02fd3aeb906448e3055e91"
)

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def numeric_summary(frame):
    rows = []

    groups = {
        "Overall": frame,
        "Churned": frame[frame["Churn"] == "Yes"],
        "Retained": frame[frame["Churn"] == "No"],
    }

    for group, subset in groups.items():
        for column in NUMERIC:
            values = subset[column].dropna()

            rows.append({
                "Group": group,
                "Feature": column,
                "Count": len(values),
                "Missing": int(subset[column].isna().sum()),
                "Mean": values.mean(),
                "Std": values.std(),
                "Min": values.min(),
                "Q1": values.quantile(0.25),
                "Median": values.median(),
                "Q3": values.quantile(0.75),
                "Max": values.max(),
            })

    return pd.DataFrame(rows)


def categorical_summary(frame, categorical):
    rows = []

    for column in categorical:
        summary = (
            frame.groupby(column, dropna=False)["Churn"]
            .agg(
                Customers="size",
                Churned=lambda values: (values == "Yes").sum()
            )
            .reset_index()
        )

        for _, row in summary.iterrows():
            customers = int(row["Customers"])
            churned = int(row["Churned"])

            rows.append({
                "Feature": column,
                "Category": str(row[column]),
                "Customers": customers,
                "Churned": churned,
                "Retained": customers - churned,
                "ChurnRatePct": 100 * churned / customers,
            })

    result = pd.DataFrame(rows)

    totals = result.groupby("Feature")["Customers"].sum()

    if not totals.eq(len(frame)).all():
        raise ValueError("Categorical reconciliation failed")

    return result


def holm_adjust(p_values):
    values = np.asarray(p_values, dtype=float)
    count = len(values)

    order = np.argsort(values)

    sorted_adjusted = np.maximum.accumulate(
        (count - np.arange(count)) * values[order]
    )

    adjusted = np.empty(count)
    adjusted[order] = np.minimum(sorted_adjusted, 1.0)

    return adjusted


def statistical_analysis(frame, categorical):
    rows = []

    for column in categorical:

        table = pd.crosstab(
            frame[column],
            frame["Churn"]
        )

        chi2, p_value, _dof, expected = (
            stats.chi2_contingency(
                table,
                correction=False
            )
        )

        n = int(table.to_numpy().sum())

        minimum_dimension = min(
            table.shape[0] - 1,
            table.shape[1] - 1
        )

        effect = np.sqrt(
            chi2 / (n * minimum_dimension)
        )

        rows.append({
            "Feature": column,
            "Test": "Chi-square independence",
            "Statistic": chi2,
            "PValue": p_value,
            "EffectType": "Cramers V",
            "EffectSize": effect,
            "SampleSize": n,
            "Assumptions": (
                "Expected counts >= 5"
                if expected.min() >= 5
                else "Small expected counts; interpret cautiously"
            ),
        })

    for column in NUMERIC:

        yes = frame.loc[
            frame["Churn"] == "Yes", column
        ].dropna()

        no = frame.loc[
            frame["Churn"] == "No", column
        ].dropna()

        result = stats.mannwhitneyu(
            yes,
            no,
            alternative="two-sided",
            method="asymptotic"
        )

        effect = (
            2 * result.statistic / (len(yes) * len(no))
            - 1
        )

        rows.append({
            "Feature": column,
            "Test": "Mann-Whitney U",
            "Statistic": result.statistic,
            "PValue": result.pvalue,
            "EffectType": "Rank-biserial correlation",
            "EffectSize": effect,
            "SampleSize": len(yes) + len(no),
            "Assumptions": (
                "Assumes independent observations; "
                "asymptotic test with ties"
            ),
        })

    results = pd.DataFrame(rows)

    results["HolmAdjustedP"] = holm_adjust(
        results["PValue"]
    )

    results["SignificantAt005"] = (
        results["HolmAdjustedP"] < 0.05
    )

    if not results["PValue"].between(0, 1).all():
        raise ValueError("Invalid p-value")

    if not results["HolmAdjustedP"].between(0, 1).all():
        raise ValueError("Invalid adjusted p-value")

    if not results["EffectSize"].between(
        -1.00000001, 1.00000001
    ).all():
        raise ValueError("Invalid effect size")

    return results


def create_charts(frame, categories, correlation):
    figures = []

    counts = frame["Churn"].value_counts()

    figure = go.Figure(go.Bar(
        x=["Churned", "Retained"],
        y=[int(counts["Yes"]), int(counts["No"])],
        marker_color=["#dc2626", "#16a34a"],
    ))

    figure.update_layout(
        title="Customer Churn Distribution",
        yaxis_title="Customers"
    )

    figures.append(figure)

    for column in [
        "Contract",
        "InternetService",
        "PaymentMethod",
        "TechSupport",
    ]:
        subset = categories[
            categories["Feature"] == column
        ]

        figure = go.Figure(go.Bar(
            x=subset["Category"].tolist(),
            y=subset["ChurnRatePct"].tolist(),
            customdata=subset[
                ["Customers", "Churned"]
            ].to_numpy().tolist(),
            hovertemplate=(
                "%{x}<br>"
                "Churn rate: %{y:.2f}%<br>"
                "Customers: %{customdata[0]}<br>"
                "Churned: %{customdata[1]}"
                "<extra></extra>"
            ),
        ))

        figure.update_layout(
            title=f"Observed Churn Rate by {column}",
            yaxis_title="Churn rate (%)",
            yaxis_range=[0, 100]
        )

        figures.append(figure)

    for column in NUMERIC:

        nonblank = frame[column].dropna()

        edges = np.linspace(
            nonblank.min(),
            nonblank.max(),
            21
        )

        centers = (
            edges[:-1] + edges[1:]
        ) / 2

        figure = go.Figure()

        for label, color in [
            ("Yes", "#dc2626"),
            ("No", "#2563eb"),
        ]:

            values = frame.loc[
                frame["Churn"] == label, column
            ].dropna()

            counts, _ = np.histogram(
                values,
                bins=edges
            )

            percentages = (
                100 * counts / len(values)
            )

            figure.add_trace(go.Bar(
                x=centers.tolist(),
                y=percentages.tolist(),
                name=f"Churn: {label}",
                marker_color=color,
                opacity=0.65,
            ))

        figure.update_layout(
            title=f"{column} Distribution by Churn",
            xaxis_title=column,
            yaxis_title="Within-group percentage",
            barmode="overlay",
        )

        figures.append(figure)

    figure = go.Figure(go.Heatmap(
        x=correlation.columns.tolist(),
        y=correlation.index.tolist(),
        z=correlation.to_numpy().tolist(),
        colorscale="RdBu",
        zmin=-1,
        zmax=1,
        text=np.round(
            correlation.to_numpy(), 2
        ).tolist(),
        texttemplate="%{text}",
    ))

    figure.update_layout(
        title="Numeric Features - Spearman Correlation"
    )

    figures.append(figure)

    return figures


def main():

    if sha256(RAW) != RAW_SHA256:
        raise ValueError("Raw dataset integrity mismatch")

    frame = validate_csv(RAW)

    if frame.shape != (7043, 21):
        raise ValueError("Unexpected dataset dimensions")

    if frame["TotalCharges"].isna().sum() != 11:
        raise ValueError("Unexpected missing count")

    if frame["Churn"].value_counts().to_dict() != {
        "No": 5174, "Yes": 1869
    }:
        raise ValueError("Unexpected target distribution")

    print("PASS | Validated dataset and integrity")

    categorical = [
        name for name in frame.columns
        if name not in NUMERIC + ["customerID", "Churn"]
    ]

    numbers = numeric_summary(frame)
    categories = categorical_summary(frame, categorical)

    tests = statistical_analysis(frame, categorical)

    correlation = frame[NUMERIC].corr(
        method="spearman"
    )

    print("PASS | Numeric and categorical analysis")
    print("PASS | Statistical tests and Holm correction")

    figures = create_charts(
        frame, categories, correlation
    )

    if OUTPUT.exists():
        raise FileExistsError("EDA output already exists")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    numbers.to_csv(
        OUTPUT / "numeric_summary.csv",
        index=False
    )

    categories.to_csv(
        OUTPUT / "categorical_summary.csv",
        index=False
    )

    tests.to_csv(
        OUTPUT / "statistical_tests.csv",
        index=False
    )

    correlation.to_csv(
        OUTPUT / "spearman_correlation.csv"
    )

    parts = [
        "<html><head><title>Customer Churn EDA</title>",
        "<meta charset='utf-8'></head><body>",
        "<h1>Customer Churn Exploratory Data Analysis</h1>",
        "<p>Illustrative dataset: 7,043 customer records.</p>",
        (
            "<p>All results are descriptive snapshot associations. "
            "They do not establish causation, future outcomes, "
            "retention uplift, or deployment performance.</p>"
        ),
        (
            "<p>Tests are exploratory. Holm adjustment controls "
            "multiple comparisons within the selected test family. "
            "Population representativeness is not established.</p>"
        ),
        (
            "<p>TotalCharges analysis excludes 11 missing values. "
            "Missingness is associated with zero tenure, so complete-case "
            "results must be interpreted with caution.</p>"
        ),
        (
            "<p>Full-dataset EDA must not be used to choose features, "
            "models or thresholds based on eventual holdout results.</p>"
        ),
    ]

    for index, figure in enumerate(figures):
        parts.append(figure.to_html(
            full_html=False,
            include_plotlyjs=(index == 0),
        ))

    parts.append("<h2>Numeric Summary</h2>")

    parts.append(
        numbers.round(4).to_html(
            index=False,
            escape=True
        )
    )

    parts.append("<h2>Statistical Tests</h2>")

    parts.append(
        tests.to_html(
            index=False,
            escape=True
        )
    )

    parts.append("</body></html>")

    with (OUTPUT / "EDA_REPORT.html").open(
        "x", encoding="utf-8"
    ) as file:
        file.write("\n".join(parts))

    if sha256(RAW) != RAW_SHA256:
        raise ValueError("Raw dataset changed")

    print("PASS | Aggregate reports and interactive charts generated")
    print("PASS | Raw dataset unchanged")

    print()
    print("NUMERIC SUMMARY")
    print(numbers.round(3).to_string(index=False))

    print()
    print("STATISTICAL ANALYSIS")

    print(tests[
        [
            "Feature",
            "Test",
            "SampleSize",
            "HolmAdjustedP",
            "EffectSize",
            "SignificantAt005",
        ]
    ].to_string(index=False))

    print()
    print(f"Numeric features: {len(NUMERIC)}")
    print(f"Categorical features: {len(categorical)}")
    print(f"Statistical tests: {len(tests)}")
    print(f"Interactive charts: {len(figures)}")

    print()
    print("GENERATED REPORTS")

    for path in sorted(OUTPUT.iterdir()):
        print(f"{path.name} | {path.stat().st_size} bytes")

    print("STATUS: EDA IMPLEMENTATION VERIFIED")


if __name__ == "__main__":
    main()
