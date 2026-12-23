import pandas as pd
import pytest

from src.retention_engine import Scenario, allocate_retention


@pytest.fixture
def portfolio():
    return pd.DataFrame(
        {
            "Customer": ["A", "B", "C"],
            "ChurnProbability": [0.8, 0.6, 0.1],
            "MonthlyCharges": [100.0, 100.0, 100.0],
        }
    )


def test_exact_business_calculation(portfolio):
    scenario = Scenario(
        budget=20,
        contact_cost=10,
        relative_risk_reduction=0.5,
        months=1,
        contribution_margin=1.0,
    )

    result, summary = allocate_retention(portfolio, scenario)

    assert summary["selected_customers"] == 2
    assert summary["budget_used"] == 20
    assert summary["hypothetical_expected_benefit"] == pytest.approx(70)
    assert summary["hypothetical_net_benefit"] == pytest.approx(50)
    assert not result.loc[result["Customer"].eq("C"), "Selected"].any()


def test_zero_budget(portfolio):
    _, summary = allocate_retention(portfolio, Scenario(budget=0))

    assert summary["selected_customers"] == 0
    assert summary["budget_used"] == 0


def test_budget_limit(portfolio):
    scenario = Scenario(budget=16, contact_cost=15)
    _, summary = allocate_retention(portfolio, scenario)

    assert summary["selected_customers"] <= 1
    assert summary["budget_used"] <= 16


def test_zero_intervention_effect(portfolio):
    _, summary = allocate_retention(
        portfolio,
        Scenario(relative_risk_reduction=0),
    )

    assert summary["selected_customers"] == 0


def test_zero_margin(portfolio):
    _, summary = allocate_retention(
        portfolio,
        Scenario(contribution_margin=0),
    )

    assert summary["selected_customers"] == 0


def test_unaffordable_contact(portfolio):
    _, summary = allocate_retention(
        portfolio,
        Scenario(budget=10, contact_cost=15),
    )

    assert summary["selected_customers"] == 0


def test_duplicate_customer(portfolio):
    invalid = pd.concat([portfolio, portfolio])

    with pytest.raises(ValueError):
        allocate_retention(invalid, Scenario())


def test_invalid_probability(portfolio):
    invalid = portfolio.assign(ChurnProbability=1.5)

    with pytest.raises(ValueError):
        allocate_retention(invalid, Scenario())


def test_negative_charges(portfolio):
    with pytest.raises(ValueError):
        allocate_retention(
            portfolio.assign(MonthlyCharges=-5),
            Scenario(),
        )


@pytest.mark.parametrize(
    "arguments",
    [
        {"budget": -1},
        {"contact_cost": 0},
        {"months": 0},
        {"months": 37},
        {"relative_risk_reduction": 1.1},
        {"contribution_margin": -0.1},
        {"contribution_margin": float("nan")},
    ],
)
def test_invalid_scenario(arguments):
    with pytest.raises(ValueError):
        Scenario(**arguments)
