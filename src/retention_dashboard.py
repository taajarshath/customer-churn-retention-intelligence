"""Local interactive retention decision-support dashboard."""

import plotly.express as px
import streamlit as st

from src.retention_engine import (
    MODEL_URI,
    Scenario,
    allocate_retention,
    score_portfolio,
)

st.set_page_config(
    page_title="Retention Intelligence",
    layout="wide",
)

st.title("Customer Retention Intelligence")
st.caption(f"Registered model: {MODEL_URI}")

st.warning(
    "Synthetic customer portfolio. All intervention effects, "
    "costs and benefits are hypothetical scenario assumptions."
)


@st.cache_data
def get_portfolio():
    return score_portfolio()


with st.sidebar:
    st.header("Scenario assumptions")

    budget = st.number_input(
        "Retention budget",
        min_value=0,
        max_value=10000,
        value=300,
        step=10,
    )

    cost = st.number_input(
        "Cost per customer",
        min_value=1,
        max_value=1000,
        value=15,
    )

    effect = st.slider(
        "Assumed relative churn-risk reduction (%)",
        min_value=0,
        max_value=100,
        value=25,
    )

    months = st.slider(
        "Contribution window (months)",
        1,
        36,
        6,
    )

    margin = st.slider(
        "Assumed contribution margin (%)",
        0,
        100,
        40,
    )

scenario = Scenario(
    budget=budget,
    contact_cost=cost,
    relative_risk_reduction=effect / 100,
    months=months,
    contribution_margin=margin / 100,
)

ranking, summary = allocate_retention(get_portfolio(), scenario)

first, second, third, fourth = st.columns(4)

first.metric("Selected customers", summary["selected_customers"])
second.metric("Budget used", summary["budget_used"])
third.metric("Budget remaining", summary["budget_remaining"])
fourth.metric(
    "Hypothetical net benefit",
    f"{summary['hypothetical_net_benefit']:.2f}",
)

st.subheader("Customer risk and retention prioritization")

figure = px.bar(
    ranking,
    x="Customer",
    y="ChurnProbability",
    color="Selected",
    color_discrete_map={True: "#0f766e", False: "#cbd5e1"},
    hover_data=["ExpectedNetBenefit"],
)

st.plotly_chart(figure)

st.dataframe(
    ranking.round(4),
    hide_index=True,
)

st.caption(
    "Model scores are not calibrated future-event probabilities. "
    "Scenario estimates do not establish actual savings or causal uplift."
)
