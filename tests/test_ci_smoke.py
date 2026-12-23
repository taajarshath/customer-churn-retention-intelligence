"""Model-independent CI tests using synthetic data only."""

import numpy as np
import pytest
from pydantic import ValidationError

from src.api_schemas import CustomerInput
from src.churn_inference import score_batch, synthetic_customers
from src.drift_monitoring import compare
from src.retention_engine import synthetic_portfolio


class SyntheticClassifier:
    classes_ = np.array([0, 1])

    def predict_proba(self, frame):
        return np.tile([0.7, 0.3], (len(frame), 1))


def test_valid_api_schema():
    customer = synthetic_customers().to_dict("records")[0]
    validated = CustomerInput.model_validate(customer)
    assert validated.tenure >= 0


def test_invalid_api_schema():
    customer = synthetic_customers().to_dict("records")[0]
    customer["tenure"] = -1

    with pytest.raises(ValidationError):
        CustomerInput.model_validate(customer)


def test_synthetic_inference():
    scores = score_batch(
        SyntheticClassifier(),
        synthetic_customers(),
    )

    assert scores["churn_probability"].tolist() == [0.3, 0.3]
    assert scores["churn_prediction"].tolist() == [1, 1]


def test_identical_data_control():
    _, reference = synthetic_portfolio()
    result = compare(reference, reference.copy())
    assert not result["SyntheticAlert"].any()


def test_synthetic_distribution_shift():
    _, reference = synthetic_portfolio()

    shifted = reference.copy()
    shifted["tenure"] = 1
    shifted["TotalCharges"] = shifted["MonthlyCharges"]

    result = compare(reference, shifted)
    assert result["SyntheticAlert"].any()
