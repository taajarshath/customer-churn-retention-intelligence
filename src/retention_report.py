"""Generate a self-contained interactive hypothetical scenario report."""

import json
from itertools import product
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.retention_engine import (
    MODEL_URI,
    Scenario,
    allocate_retention,
    score_portfolio,
)

OUT = Path("reports/retention")


def main():
    portfolio = score_portfolio()

    scenarios = [
        Scenario(
            budget=budget,
            contact_cost=cost,
            relative_risk_reduction=effect,
        )
        for budget, cost, effect in product(
            [100, 300, 500],
            [10, 20],
            [0.10, 0.25, 0.40],
        )
    ]

    figure = make_subplots(
        rows=2,
        cols=1,
        specs=[
            [{"type": "bar"}],
            [{"type": "table"}],
        ],
        row_heights=[0.35, 0.65],
        vertical_spacing=0.10,
    )

    summaries = []
    buttons = []

    for index, scenario in enumerate(scenarios):
        ranking, summary = allocate_retention(portfolio, scenario)

        summaries.append(
            {
                "contact_cost": scenario.contact_cost,
                "assumed_relative_risk_reduction": (scenario.relative_risk_reduction),
                "assumed_months": scenario.months,
                "assumed_contribution_margin": scenario.contribution_margin,
                **summary,
            }
        )

        figure.add_trace(
            go.Bar(
                x=["Contact cost", "Expected benefit", "Net benefit"],
                y=[
                    summary["budget_used"],
                    summary["hypothetical_expected_benefit"],
                    summary["hypothetical_net_benefit"],
                ],
                marker_color=["#64748b", "#0f766e", "#2563eb"],
                visible=index == 0,
            ),
            row=1,
            col=1,
        )

        figure.add_trace(
            go.Table(
                header={
                    "values": [
                        "Synthetic customer",
                        "Churn score",
                        "Hypothetical net value",
                        "Selected",
                    ],
                    "fill_color": "#172554",
                    "font": {"color": "white"},
                    "height": 32,
                },
                cells={
                    "values": [
                        ranking["Customer"],
                        ranking["ChurnProbability"].round(3),
                        ranking["ExpectedNetBenefit"].round(2),
                        ranking["Selected"].map(
                            {
                                True: "Yes",
                                False: "No",
                            }
                        ),
                    ],
                    "fill_color": "#f1f5f9",
                    "font": {"color": "#172554"},
                    "height": 25,
                },
                visible=index == 0,
            ),
            row=2,
            col=1,
        )

        heading = (
            f"Budget {scenario.budget} | "
            f"Selected {summary['selected_customers']} | "
            f"Spent {summary['budget_used']} | "
            f"Net benefit {summary['hypothetical_net_benefit']:.2f}"
        )

        buttons.append(
            {
                "label": (
                    f"Budget {scenario.budget} / "
                    f"Cost {scenario.contact_cost} / "
                    f"Effect {scenario.relative_risk_reduction:.0%}"
                ),
                "method": "update",
                "args": [
                    {"visible": [i // 2 == index for i in range(len(scenarios) * 2)]},
                    {
                        "title": {
                            "text": (
                                "Retention Intelligence — Synthetic Simulation"
                                f"<br><sup>{heading}</sup>"
                            )
                        }
                    },
                ],
            }
        )

    figure.update_layout(
        title=(
            "Retention Intelligence — Synthetic Simulation"
            "<br><sup>Select a hypothetical scenario</sup>"
        ),
        template="plotly_white",
        height=1300,
        showlegend=False,
        margin={"t": 170, "l": 40, "r": 40, "b": 100},
        updatemenus=[
            {
                "buttons": buttons,
                "direction": "down",
                "x": 0,
                "y": 1.08,
                "xanchor": "left",
            }
        ],
    )

    figure.update_yaxes(title_text="Illustrative monetary units", row=1)

    figure.add_annotation(
        text=(
            "Synthetic customers only. Assumed six-month contribution "
            "window and 40% margin. No proven intervention effect."
        ),
        x=0,
        y=-0.035,
        xref="paper",
        yref="paper",
        showarrow=False,
        xanchor="left",
    )

    figure.write_html(
        str(OUT / "RETENTION_DASHBOARD.html"),
        include_plotlyjs=True,
        full_html=True,
        auto_open=False,
    )

    pd.DataFrame(summaries).to_csv(
        OUT / "scenario_comparison.csv",
        index=False,
    )

    _, default = allocate_retention(portfolio, Scenario())

    metadata = {
        "model_uri": MODEL_URI,
        "synthetic_customers": len(portfolio),
        "scenarios": len(scenarios),
        "default_scenario": default,
        "holdout_re_evaluated": False,
        "actual_intervention_outcomes_available": False,
    }

    (OUT / "retention_summary.json").write_text(
        json.dumps(metadata, indent=2),
        encoding="utf-8",
    )

    print("PASS | Registered model version 1 loaded and verified")
    print("PASS | Synthetic portfolio scored")
    print("PASS | Interactive scenario dashboard generated")

    print("\nDEFAULT HYPOTHETICAL BUSINESS SCENARIO")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
