import numpy as np
import pandas as pd
import pytest

from src.ml_foundation import (
    CATEGORICAL,
    FEATURES,
    NUMERIC,
    make_baseline,
    make_preprocessor,
    split_dataset,
)


@pytest.fixture
def synthetic_frame():

    records = []

    for index in range(20):

        row = dict.fromkeys(CATEGORICAL, "No")

        row.update({
            "customerID": f"SYNTH-{index:03d}",
            "SeniorCitizen": index % 2,
            "tenure": index,
            "MonthlyCharges": 40.0 + index,
            "TotalCharges": float(index * 40),
            "Churn": "Yes" if index % 4 == 0 else "No",
        })

        records.append(row)

    return pd.DataFrame(records)


def test_split_dimensions(synthetic_frame):

    train_x, holdout_x, train_y, holdout_y = (
        split_dataset(synthetic_frame)
    )

    assert train_x.shape == (16, 19)
    assert holdout_x.shape == (4, 19)
    assert len(train_y) == 16
    assert len(holdout_y) == 4


def test_no_partition_overlap(synthetic_frame):

    train_x, holdout_x, _, _ = (
        split_dataset(synthetic_frame)
    )

    assert set(train_x.index).isdisjoint(
        holdout_x.index
    )


def test_split_reproducibility(synthetic_frame):

    first = split_dataset(synthetic_frame)
    second = split_dataset(synthetic_frame)

    for left, right in zip(first, second, strict=True):
        assert left.equals(right)


def test_stratification(synthetic_frame):

    _, _, train_y, holdout_y = (
        split_dataset(synthetic_frame)
    )

    assert train_y.mean() == pytest.approx(0.25)
    assert holdout_y.mean() == pytest.approx(0.25)


def test_identifier_and_target_excluded(synthetic_frame):

    train_x, _, _, _ = split_dataset(synthetic_frame)

    assert "customerID" not in train_x.columns
    assert "Churn" not in train_x.columns
    assert list(train_x.columns) == FEATURES


def test_duplicate_customer_rejected(synthetic_frame):

    synthetic_frame.loc[1, "customerID"] = (
        synthetic_frame.loc[0, "customerID"]
    )

    with pytest.raises(ValueError):
        split_dataset(synthetic_frame)


def test_training_only_median(synthetic_frame):

    train = synthetic_frame[FEATURES].iloc[:3].copy()

    train["TotalCharges"] = [
        10.0, 30.0, np.nan
    ]

    preprocessor = make_preprocessor()

    preprocessor.fit(train)

    imputer = (
        preprocessor.named_transformers_["numeric"]
        .named_steps["imputer"]
    )

    position = NUMERIC.index("TotalCharges")

    assert imputer.statistics_[position] == pytest.approx(
        20.0
    )

    probe = train.iloc[[0]].copy()
    probe["TotalCharges"] = 99999.0

    preprocessor.transform(probe)

    assert imputer.statistics_[position] == pytest.approx(
        20.0
    )


def test_unseen_category_handled(synthetic_frame):

    train = synthetic_frame[FEATURES].iloc[:10].copy()

    preprocessor = make_preprocessor().fit(train)

    probe = train.iloc[[0]].copy()
    probe["Contract"] = "Unseen synthetic contract"

    transformed = preprocessor.transform(probe)

    assert transformed.shape[0] == 1


def test_dummy_baseline(synthetic_frame):

    train_x, holdout_x, train_y, _ = (
        split_dataset(synthetic_frame)
    )

    baseline = make_baseline().fit(train_x, train_y)

    probabilities = baseline.predict_proba(holdout_x)

    assert probabilities.shape == (4, 2)

    assert np.allclose(probabilities.sum(axis=1), 1)

    assert np.allclose(probabilities[:, 1], 0.25)
