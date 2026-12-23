import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    StratifiedKFold,
    cross_validate,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    OneHotEncoder,
    StandardScaler,
)
from threadpoolctl import threadpool_limits

from src.dataset_contract import COLUMNS, validate_csv

RAW = Path("data/Telco-Customer-Churn.csv")
OUTPUT = Path("reports/ml_foundation")

SEED = 42
TEST_SIZE = 0.20
FOLDS = 5

EXPECTED_HASH = (
    "16320c9c1ec72448db59aa0a26a0b954"
    "01046bef5d02fd3aeb906448e3055e91"
)

FEATURES = [
    name for name in COLUMNS
    if name not in {"customerID", "Churn"}
]

NUMERIC = [
    "tenure",
    "MonthlyCharges",
    "TotalCharges",
]

CATEGORICAL = [
    name for name in FEATURES
    if name not in NUMERIC
]


def split_dataset(frame):

    if not frame.index.is_unique:
        raise ValueError("Dataset index is not unique")

    if not frame["customerID"].is_unique:
        raise ValueError("Customer identifiers are not unique")

    features = frame[FEATURES].copy()

    target = frame["Churn"].map({
        "No": 0,
        "Yes": 1,
    })

    if target.isna().any():
        raise ValueError("Invalid target values")

    train_ids, holdout_ids = train_test_split(
        frame.index.to_numpy(),
        test_size=TEST_SIZE,
        stratify=target,
        random_state=SEED,
        shuffle=True,
    )

    if set(train_ids) & set(holdout_ids):
        raise ValueError("Train and holdout overlap")

    if len(train_ids) + len(holdout_ids) != len(frame):
        raise ValueError("Split reconciliation failed")

    train_customers = set(
        frame.loc[train_ids, "customerID"]
    )

    holdout_customers = set(
        frame.loc[holdout_ids, "customerID"]
    )

    if train_customers & holdout_customers:
        raise ValueError("Customer leakage detected")

    return (
        features.loc[train_ids],
        features.loc[holdout_ids],
        target.loc[train_ids],
        target.loc[holdout_ids],
    )


def make_preprocessor():

    numeric_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="median")
        ),
        (
            "scaler",
            StandardScaler()
        ),
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer",
            SimpleImputer(strategy="most_frequent")
        ),
        (
            "encoder",
            OneHotEncoder(handle_unknown="ignore")
        ),
    ])

    return ColumnTransformer([
        (
            "numeric",
            numeric_pipeline,
            NUMERIC
        ),
        (
            "categorical",
            categorical_pipeline,
            CATEGORICAL
        ),
    ])


def make_baseline():

    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", DummyClassifier(strategy="prior")),
    ])


def make_cv():

    return StratifiedKFold(
        n_splits=FOLDS,
        shuffle=True,
        random_state=SEED,
    )


def evaluate_baseline(train_features, train_target):

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score,
            zero_division=0
        ),
        "recall": make_scorer(
            recall_score,
            zero_division=0
        ),
        "f1": make_scorer(
            f1_score,
            zero_division=0
        ),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    # Cross-validation clones and fits the complete pipeline
    # separately inside each training fold.
    with threadpool_limits(limits=1):
        results = cross_validate(
            make_baseline(),
            train_features,
            train_target,
            cv=make_cv(),
            scoring=scoring,
            n_jobs=1,
            error_score="raise",
            return_train_score=False,
        )

    scores = pd.DataFrame({
        metric: results[f"test_{metric}"]
        for metric in scoring
    })

    scores.insert(0, "Fold", range(1, FOLDS + 1))

    if not np.isfinite(
        scores.drop(columns="Fold").to_numpy()
    ).all():
        raise ValueError("Nonfinite baseline scores")

    for metric in scoring:
        if not scores[metric].between(0, 1).all():
            raise ValueError("Invalid baseline metric")

    return scores


def main():

    actual_hash = hashlib.sha256(
        RAW.read_bytes()
    ).hexdigest()

    if actual_hash != EXPECTED_HASH:
        raise ValueError("Raw dataset integrity mismatch")

    frame = validate_csv(RAW)

    train_x, holdout_x, train_y, holdout_y = (
        split_dataset(frame)
    )

    if train_x.shape != (5634, 19):
        raise ValueError("Unexpected training dimensions")

    if holdout_x.shape != (1409, 19):
        raise ValueError("Unexpected holdout dimensions")

    print("PASS | Stratified split")
    print("PASS | Train and holdout customer disjointness")
    print("PASS | Customer ID and target excluded from inputs")

    print("\nSPLIT SUMMARY")
    print(f"Training rows: {len(train_x)}")
    print(f"Holdout rows: {len(holdout_x)}")
    print(f"Input features: {len(FEATURES)}")
    print(f"Training churn rate: {train_y.mean():.4%}")
    print(f"Holdout churn rate: {holdout_y.mean():.4%}")

    cv = make_cv()

    for fit_ids, validation_ids in cv.split(
        train_x, train_y
    ):
        if set(fit_ids) & set(validation_ids):
            raise ValueError("Cross-validation overlap")

        if train_y.iloc[fit_ids].nunique() != 2:
            raise ValueError("Missing class in training fold")

        if train_y.iloc[validation_ids].nunique() != 2:
            raise ValueError("Missing class in validation fold")

    print("PASS | Five stratified cross-validation folds")

    scores = evaluate_baseline(train_x, train_y)

    summary = scores.drop(columns="Fold").agg([
        "mean",
        "std",
    ])

    if OUTPUT.exists():
        raise FileExistsError("Foundation reports already exist")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    scores.to_csv(
        OUTPUT / "dummy_cv_scores.csv",
        index=False
    )

    summary.to_csv(
        OUTPUT / "dummy_cv_summary.csv"
    )

    metadata = {
        "random_seed": SEED,
        "test_size": TEST_SIZE,
        "cv_folds": FOLDS,
        "dataset_sha256": actual_hash,
        "training_rows": len(train_x),
        "holdout_rows": len(holdout_x),
        "training_churned": int(train_y.sum()),
        "holdout_churned": int(holdout_y.sum()),
        "feature_count": len(FEATURES),
        "features": FEATURES,
        "excluded_features": ["customerID", "Churn"],
        "baseline": "DummyClassifier(strategy=prior)",
        "evaluation_scope": "Training-only cross-validation",
        "holdout_evaluated": False,
        "full_snapshot_descriptive_eda_preceded_split": True,
    }

    with (OUTPUT / "split_metadata.json").open(
        "x",
        encoding="utf-8"
    ) as file:
        json.dump(metadata, file, indent=2)

    if hashlib.sha256(
        RAW.read_bytes()
    ).hexdigest() != EXPECTED_HASH:
        raise ValueError("Raw dataset changed")

    print("\nDUMMY CLASSIFIER CV RESULTS")
    print(scores.round(4).to_string(index=False))

    print("\nBASELINE METRIC SUMMARY")
    print(summary.round(4).to_string())

    print("\nPASS | Training-only baseline evaluated")
    print("PASS | Holdout not evaluated")
    print("PASS | Raw dataset unchanged")
    print("STATUS: ML FOUNDATION VERIFIED")


if __name__ == "__main__":
    main()
