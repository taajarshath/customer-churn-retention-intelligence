import hashlib
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.frozen import FrozenEstimator
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from threadpoolctl import threadpool_limits

from src.dataset_contract import validate_csv
from src.ml_foundation import (
    EXPECTED_HASH,
    RAW,
    SEED,
    split_dataset,
)
from src.model_training import (
    make_candidates,
    make_pipeline,
)

OUTPUT = Path("reports/model_evaluation")

LOCAL = (
    Path.home()
    / ".local/share/churn-retention/phase08"
)

ARTIFACT = LOCAL / "frozen_candidate.joblib"
POLICY_HASH = LOCAL / "policy.sha256"

FP_COST = 1
FN_COST = 5


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):

    with path.open("x", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def probabilities(model, features):

    values = model.predict_proba(features)[:, 1]

    if not np.isfinite(values).all():
        raise ValueError("Nonfinite model probabilities")

    if not np.all((values >= 0) & (values <= 1)):
        raise ValueError("Probability range mismatch")

    return values


def classification_metrics(target, scores, threshold):

    predictions = (scores >= threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        target, predictions, labels=[0, 1]
    ).ravel()

    return {
        "threshold": float(threshold),
        "accuracy": float(
            accuracy_score(target, predictions)
        ),
        "precision": float(
            precision_score(
                target, predictions, zero_division=0
            )
        ),
        "recall": float(
            recall_score(
                target, predictions, zero_division=0
            )
        ),
        "f1": float(
            f1_score(
                target, predictions, zero_division=0
            )
        ),
        "roc_auc": float(
            roc_auc_score(target, scores)
        ),
        "average_precision": float(
            average_precision_score(target, scores)
        ),
        "brier": float(
            brier_score_loss(target, scores)
        ),
        "log_loss": float(
            log_loss(target, scores, labels=[0, 1])
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
        "hypothetical_error_cost": int(
            FP_COST * fp + FN_COST * fn
        ),
    }


def optimize_threshold(target, scores):

    rows = []

    for threshold in np.linspace(0, 1, 101):

        predictions = (scores >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            target, predictions, labels=[0, 1]
        ).ravel()

        rows.append({
            "threshold": float(threshold),
            "TN": int(tn),
            "FP": int(fp),
            "FN": int(fn),
            "TP": int(tp),
            "hypothetical_cost": int(
                FP_COST * fp + FN_COST * fn
            ),
        })

    table = pd.DataFrame(rows)

    # Prefer the higher threshold if costs tie.
    best = table.sort_values(
        ["hypothetical_cost", "threshold"],
        ascending=[True, False],
    ).iloc[0]

    return float(best["threshold"]), table


def self_test():

    target = np.array([0, 1])
    scores = np.array([0.2, 0.8])

    threshold, table = optimize_threshold(target, scores)

    result = classification_metrics(
        target, scores, threshold
    )

    if result["hypothetical_error_cost"] != 0:
        raise ValueError("Threshold optimization test failed")

    if len(table) != 101:
        raise ValueError("Threshold grid test failed")

    print("PASS | Synthetic threshold and metric checks")


def load_split():

    if sha256(RAW) != EXPECTED_HASH:
        raise ValueError("Raw dataset hash mismatch")

    return split_dataset(validate_csv(RAW))


def prepare():

    if OUTPUT.exists() or LOCAL.exists():
        raise FileExistsError("Existing evaluation artifacts detected")

    selection_file = Path(
        "reports/model_training/selected_candidate.json"
    )

    if sha256(selection_file) != (
        "0217b73a2d43c51db820edc7fb951cdb76"
        "dc5d80a156dadfc08bbc2264864a13"
    ):
        raise ValueError("Phase 07 candidate file changed")

    selection = json.loads(
        selection_file.read_text(encoding="utf-8")
    )

    if (
        selection["selected_candidate"] != "XGBoost"
        or selection["holdout_evaluated"]
    ):
        raise ValueError("Unexpected selected candidate")

    train_x, _, train_y, _ = load_split()

    fit_x, remaining_x, fit_y, remaining_y = train_test_split(
        train_x,
        train_y,
        test_size=0.4,
        random_state=SEED,
        stratify=train_y,
    )

    calibration_x, policy_x, calibration_y, policy_y = (
        train_test_split(
            remaining_x,
            remaining_y,
            test_size=0.5,
            random_state=SEED,
            stratify=remaining_y,
        )
    )

    partitions = [
        set(fit_x.index),
        set(calibration_x.index),
        set(policy_x.index),
    ]

    for i in range(len(partitions)):
        for j in range(i + 1, len(partitions)):
            if partitions[i] & partitions[j]:
                raise ValueError("Training partition overlap")

    if sum(map(len, partitions)) != len(train_x):
        raise ValueError("Training partition reconciliation failed")

    print("PASS | Three disjoint training partitions")
    print(f"Model fitting rows: {len(fit_x)}")
    print(f"Calibration rows: {len(calibration_x)}")
    print(f"Policy validation rows: {len(policy_x)}")

    classifier, _ = make_candidates()["XGBoost"]

    base = make_pipeline(classifier).set_params(
        **selection["best_parameters"]
    )

    with threadpool_limits(limits=1):

        base.fit(fit_x, fit_y)

        calibrated = CalibratedClassifierCV(
            estimator=FrozenEstimator(base),
            method="sigmoid",
        )

        calibrated.fit(calibration_x, calibration_y)

        raw_scores = probabilities(base, policy_x)
        calibrated_scores = probabilities(calibrated, policy_x)

    raw_brier = float(
        brier_score_loss(policy_y, raw_scores)
    )

    calibrated_brier = float(
        brier_score_loss(policy_y, calibrated_scores)
    )

    if calibrated_brier <= raw_brier:
        chosen = calibrated
        chosen_scores = calibrated_scores
        method = "sigmoid"
    else:
        chosen = base
        chosen_scores = raw_scores
        method = "uncalibrated"

    calibration_report = {
        "selection_scope": "Policy validation partition",
        "raw_brier": raw_brier,
        "sigmoid_brier": calibrated_brier,
        "raw_log_loss": float(
            log_loss(policy_y, raw_scores, labels=[0, 1])
        ),
        "sigmoid_log_loss": float(
            log_loss(policy_y, calibrated_scores, labels=[0, 1])
        ),
        "selected_method": method,
    }

    threshold, table = optimize_threshold(
        policy_y, chosen_scores
    )

    default = classification_metrics(
        policy_y, chosen_scores, 0.5
    )

    optimized = classification_metrics(
        policy_y, chosen_scores, threshold
    )

    if optimized["hypothetical_error_cost"] > (
        default["hypothetical_error_cost"]
    ):
        raise ValueError("Threshold optimization inconsistency")

    OUTPUT.mkdir(parents=True, exist_ok=False)
    LOCAL.mkdir(parents=True, exist_ok=False, mode=0o700)

    joblib.dump({
        "base_model": base,
        "selected_model": chosen,
    }, ARTIFACT)

    policy = {
        "candidate": "XGBoost",
        "calibration_method": method,
        "threshold": threshold,
        "false_positive_cost": FP_COST,
        "false_negative_cost": FN_COST,
        "cost_type": "Hypothetical classification cost units",
        "model_fit_rows": len(fit_x),
        "calibration_rows": len(calibration_x),
        "policy_validation_rows": len(policy_x),
        "random_seed": SEED,
        "dataset_sha256": EXPECTED_HASH,
        "artifact_sha256": sha256(ARTIFACT),
        "hyperparameter_selection_used_original_training_cv": True,
        "holdout_evaluated_at_freeze": False,
    }

    policy_path = OUTPUT / "frozen_policy.json"

    write_json(policy_path, policy)

    POLICY_HASH.write_text(
        sha256(policy_path),
        encoding="utf-8"
    )

    write_json(
        OUTPUT / "calibration_comparison.json",
        calibration_report,
    )

    write_json(
        OUTPUT / "validation_metrics.json",
        {
            "default": default,
            "optimized": optimized,
        },
    )

    table.to_csv(
        OUTPUT / "threshold_search.csv",
        index=False
    )

    print("\nCALIBRATION COMPARISON")
    print(json.dumps(calibration_report, indent=2))

    print("\nFROZEN POLICY")
    print(json.dumps(policy, indent=2))

    print("\nVALIDATION THRESHOLD METRICS")
    print(pd.DataFrame([
        {"Policy": "Default", **default},
        {"Policy": "Optimized", **optimized},
    ]).to_string(index=False))

    print("\nPASS | Model and threshold frozen before holdout")
    print("STATUS: READY FOR FINAL HOLDOUT EVALUATION")


def subgroup_results(features, target, scores, threshold):

    rows = []

    predictions = (scores >= threshold).astype(int)
    actual = target.to_numpy()

    for feature in ["gender", "SeniorCitizen"]:

        for group in features[feature].unique():

            mask = features[feature].eq(group).to_numpy()

            observed = actual[mask]
            predicted = predictions[mask]

            tn, fp, fn, tp = confusion_matrix(
                observed, predicted, labels=[0, 1]
            ).ravel()

            rows.append({
                "Feature": feature,
                "Group": str(group),
                "Customers": int(mask.sum()),
                "ActualChurned": int(tp + fn),
                "ActualNonChurned": int(tn + fp),
                "Recall": (
                    float(tp / (tp + fn))
                    if tp + fn > 0 else None
                ),
                "FalsePositiveRate": (
                    float(fp / (fp + tn))
                    if fp + tn > 0 else None
                ),
                "Brier": float(
                    brier_score_loss(
                        observed, scores[mask]
                    )
                ),
                "SmallGroupCaution": bool(
                    min(tp + fn, fp + tn) < 30
                ),
            })

    return pd.DataFrame(rows)


def evaluate():

    policy_path = OUTPUT / "frozen_policy.json"

    if sha256(policy_path) != POLICY_HASH.read_text().strip():
        raise ValueError("Frozen policy integrity mismatch")

    policy = json.loads(
        policy_path.read_text(encoding="utf-8")
    )

    if sha256(ARTIFACT) != policy["artifact_sha256"]:
        raise ValueError("Frozen model integrity mismatch")

    if policy["holdout_evaluated_at_freeze"]:
        raise ValueError("Invalid frozen policy")

    marker = LOCAL / "holdout_evaluation_started"

    if marker.exists():
        raise SystemExit(
            "Holdout evaluation already attempted. "
            "Do not repeat without reviewing the evidence."
        )

    _, holdout_x, _, holdout_y = load_split()

    if len(holdout_x) != 1409:
        raise ValueError("Unexpected holdout dimensions")

    # Load only the locally generated hash-verified artifact.
    bundle = joblib.load(ARTIFACT)

    with marker.open("x", encoding="utf-8") as file:
        file.write("Evaluation started with frozen policy")

    scores = probabilities(
        bundle["selected_model"], holdout_x
    )

    threshold = policy["threshold"]

    default = classification_metrics(
        holdout_y, scores, 0.5
    )

    optimized = classification_metrics(
        holdout_y, scores, threshold
    )

    results = pd.DataFrame([
        {"Policy": "Default", **default},
        {"Policy": "Optimized", **optimized},
    ])

    for metrics in (default, optimized):

        count = sum(
            metrics[key]
            for key in ["TN", "FP", "FN", "TP"]
        )

        if count != len(holdout_y):
            raise ValueError("Holdout confusion mismatch")

    groups = subgroup_results(
        holdout_x, holdout_y, scores, threshold
    )

    bins = pd.DataFrame({
        "bin": np.minimum(
            (scores * 10).astype(int), 9
        ),
        "probability": scores,
        "observed": holdout_y.to_numpy(),
    }).groupby("bin").agg(
        Customers=("observed", "size"),
        MeanProbability=("probability", "mean"),
        ObservedChurnRate=("observed", "mean"),
    ).reset_index()

    results.to_csv(
        OUTPUT / "final_holdout_metrics.csv",
        index=False,
    )

    groups.to_csv(
        OUTPUT / "subgroup_evaluation.csv",
        index=False,
    )

    bins.to_csv(
        OUTPUT / "holdout_calibration_bins.csv",
        index=False,
    )

    write_json(
        OUTPUT / "final_evaluation_metadata.json",
        {
            "holdout_rows": len(holdout_y),
            "holdout_evaluated": True,
            "policy_unchanged": True,
            "selected_calibration": policy["calibration_method"],
            "threshold": threshold,
            "artifact_sha256": policy["artifact_sha256"],
            "full_snapshot_descriptive_eda_preceded_split": True,
            "cost_assumptions_hypothetical": True,
        },
    )

    print("\nFINAL HOLDOUT RESULTS")
    print(results.round(4).to_string(index=False))

    print("\nSUBGROUP EVALUATION")
    print(groups.round(4).to_string(index=False))

    print("\nPASS | Holdout evaluated using frozen model")
    print("PASS | Default and optimized policies compared")
    print("PASS | Subgroup evaluation generated")
    print("STATUS: FINAL HOLDOUT EVALUATION VERIFIED")


if __name__ == "__main__":

    if len(sys.argv) != 2:
        raise SystemExit("Use prepare or evaluate")

    if sys.argv[1] == "prepare":
        self_test()
        prepare()
    elif sys.argv[1] == "evaluate":
        evaluate()
    else:
        raise SystemExit("Unknown operation")
