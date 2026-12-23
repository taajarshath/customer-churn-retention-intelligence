import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    confusion_matrix,
    f1_score,
    make_scorer,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    cross_val_predict,
)
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

from src.dataset_contract import validate_csv
from src.ml_foundation import (
    EXPECTED_HASH,
    RAW,
    SEED,
    make_cv,
    make_preprocessor,
    split_dataset,
)

OUTPUT = Path("reports/model_training")


def make_candidates():

    return {
        "LogisticRegression": (
            LogisticRegression(
                max_iter=2000,
                random_state=SEED,
            ),
            {
                "classifier__C": [0.1, 1.0],
                "classifier__class_weight": [None, "balanced"],
            },
        ),
        "DecisionTree": (
            DecisionTreeClassifier(random_state=SEED),
            {
                "classifier__max_depth": [3, 6],
                "classifier__min_samples_leaf": [10, 30],
            },
        ),
        "RandomForest": (
            RandomForestClassifier(
                n_estimators=100,
                random_state=SEED,
                n_jobs=1,
            ),
            {
                "classifier__max_depth": [6, None],
                "classifier__min_samples_leaf": [2, 8],
            },
        ),
        "XGBoost": (
            XGBClassifier(
                random_state=SEED,
                n_jobs=1,
                tree_method="hist",
                device="cpu",
                learning_rate=0.05,
                eval_metric="logloss",
            ),
            {
                "classifier__max_depth": [2, 4],
                "classifier__n_estimators": [100, 200],
            },
        ),
    }


def make_pipeline(classifier):

    return Pipeline([
        ("preprocessor", make_preprocessor()),
        ("classifier", classifier),
    ])


def main():

    if hashlib.sha256(RAW.read_bytes()).hexdigest() != EXPECTED_HASH:
        raise ValueError("Dataset hash mismatch")

    frame = validate_csv(RAW)

    train_x, _, train_y, _ = split_dataset(frame)

    if train_x.shape != (5634, 19):
        raise ValueError("Unexpected training dimensions")

    metadata = json.loads(
        Path(
            "reports/ml_foundation/split_metadata.json"
        ).read_text(encoding="utf-8")
    )

    if (
        metadata["random_seed"] != SEED
        or metadata["dataset_sha256"] != EXPECTED_HASH
        or metadata["training_rows"] != len(train_x)
        or metadata["features"] != list(train_x.columns)
        or metadata["holdout_evaluated"]
    ):
        raise ValueError("Phase 06 split reconciliation failed")

    print("PASS | Phase 06 training split reconstructed")
    print("PASS | Holdout reserved")

    scoring = {
        "accuracy": "accuracy",
        "precision": make_scorer(
            precision_score, zero_division=0
        ),
        "recall": make_scorer(
            recall_score, zero_division=0
        ),
        "f1": make_scorer(
            f1_score, zero_division=0
        ),
        "roc_auc": "roc_auc",
        "average_precision": "average_precision",
    }

    baseline = pd.read_csv(
        "reports/ml_foundation/dummy_cv_summary.csv",
        index_col=0,
    ).loc["mean"]

    comparison = [{
        "Model": "DummyClassifier",
        **{
            metric: float(baseline[metric])
            for metric in scoring
        },
        "AveragePrecisionStd": np.nan,
    }]

    all_results = []
    confusion_rows = []
    best_parameters = {}

    candidates = make_candidates()

    with threadpool_limits(limits=1):

        for name, (classifier, grid) in candidates.items():

            print(f"\nTRAINING {name}", flush=True)

            pipeline = make_pipeline(classifier)

            search = GridSearchCV(
                estimator=pipeline,
                param_grid=grid,
                scoring=scoring,
                refit=False,
                cv=make_cv(),
                n_jobs=1,
                error_score="raise",
                return_train_score=False,
                verbose=1,
            )

            search.fit(train_x, train_y)

            results = search.cv_results_

            index = int(np.argmax(
                results["mean_test_average_precision"]
            ))

            params = results["params"][index]

            best_parameters[name] = params

            selected = {
                "Model": name,
                **{
                    metric: float(
                        results[f"mean_test_{metric}"][index]
                    )
                    for metric in scoring
                },
                "AveragePrecisionStd": float(
                    results[
                        "std_test_average_precision"
                    ][index]
                ),
            }

            comparison.append(selected)

            for config_index, configuration in enumerate(
                results["params"]
            ):

                all_results.append({
                    "Model": name,
                    "Parameters": json.dumps(
                        configuration, sort_keys=True
                    ),
                    **{
                        metric: float(
                            results[
                                f"mean_test_{metric}"
                            ][config_index]
                        )
                        for metric in scoring
                    },
                    "AveragePrecisionStd": float(
                        results[
                            "std_test_average_precision"
                        ][config_index]
                    ),
                })

            pipeline.set_params(**params)

            predictions = cross_val_predict(
                pipeline,
                train_x,
                train_y,
                cv=make_cv(),
                method="predict",
                n_jobs=1,
            )

            tn, fp, fn, tp = confusion_matrix(
                train_y,
                predictions,
                labels=[0, 1],
            ).ravel()

            if int(tn + fp + fn + tp) != len(train_y):
                raise ValueError("Confusion reconciliation failed")

            confusion_rows.append({
                "Model": name,
                "TN": int(tn),
                "FP": int(fp),
                "FN": int(fn),
                "TP": int(tp),
                "Scope": "Post-tuning training CV predictions",
            })

            print(f"Best parameters: {params}")
            print(
                "Mean CV average precision: "
                f"{selected['average_precision']:.4f}"
            )

    table = pd.DataFrame(comparison).sort_values(
        "average_precision",
        ascending=False,
    )

    tuning = pd.DataFrame(all_results)
    confusion = pd.DataFrame(confusion_rows)

    metrics = list(scoring)

    if len(tuning) != 16:
        raise ValueError("Configuration count mismatch")

    if not np.isfinite(
        tuning[metrics].to_numpy()
    ).all():
        raise ValueError("Nonfinite model metrics")

    if not tuning[metrics].apply(
        lambda column: column.between(0, 1).all()
    ).all():
        raise ValueError("Invalid metric range")

    winner = table.loc[
        table["Model"] != "DummyClassifier"
    ].iloc[0]

    name = str(winner["Model"])

    selection = {
        "selected_candidate": name,
        "primary_metric": "average_precision",
        "best_parameters": best_parameters[name],
        "training_rows": len(train_x),
        "random_seed": SEED,
        "cv_folds": 5,
        "configurations_evaluated": len(tuning),
        "holdout_evaluated": False,
        "selection_scope": "Training cross-validation",
        "cv_selection_bias_possible": True,
        "calibration_pending": True,
        "threshold_selection_pending": True,
    }

    if OUTPUT.exists():
        raise FileExistsError("Model training reports already exist")

    OUTPUT.mkdir(parents=True, exist_ok=False)

    table.to_csv(
        OUTPUT / "model_comparison.csv", index=False
    )

    tuning.to_csv(
        OUTPUT / "tuning_results.csv", index=False
    )

    confusion.to_csv(
        OUTPUT / "training_cv_confusion.csv", index=False
    )

    with (OUTPUT / "selected_candidate.json").open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(selection, file, indent=2)

    if hashlib.sha256(
        RAW.read_bytes()
    ).hexdigest() != EXPECTED_HASH:
        raise ValueError("Raw dataset changed")

    print("\nMODEL COMPARISON")
    print(table.round(4).to_string(index=False))

    print("\nTRAINING CV CONFUSION MATRICES")
    print(confusion.to_string(index=False))

    print("\nSELECTED CANDIDATE")
    print(json.dumps(selection, indent=2))

    print("\nPASS | Four candidate models evaluated")
    print("PASS | All 16 configurations evaluated")
    print("PASS | Confusion matrices reconciled")
    print("PASS | Holdout not evaluated")
    print("PASS | Raw dataset unchanged")
    print("STATUS: PHASE 07 TRAINING VERIFIED")


if __name__ == "__main__":
    main()
