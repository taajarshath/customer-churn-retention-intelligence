"""Register and verify the frozen local churn classifier."""

import importlib.metadata as md
import json
from pathlib import Path

import joblib
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from mlflow.models import infer_signature
from packaging.utils import canonicalize_name

from src.churn_inference import (
    MODEL_SHA256,
    THRESHOLD,
    score_batch,
    sha256,
    synthetic_customers,
)

HOME = Path.home() / ".local/share/churn-retention"
ROOT = HOME / "phase09"
FROZEN = HOME / "phase08/frozen_candidate.joblib"

EVALUATION = Path("reports/model_evaluation")
TRAINING = Path("reports/model_training")
REPORT = Path("reports/mlflow")

MODEL_NAME = "customer-churn-classifier"
EXPERIMENT = "customer-churn-retention-intelligence"


def configure_tracking():
    uri = f"sqlite:///{ROOT / 'mlflow.db'}"

    mlflow.set_tracking_uri(uri)
    mlflow.set_registry_uri(uri)

    return MlflowClient()


def model_manifest(directory):
    return {
        str(path.relative_to(directory)): sha256(path)
        for path in sorted(directory.rglob("*"))
        if path.is_file()
    }


def main():
    if sha256(FROZEN) != MODEL_SHA256:
        raise ValueError("Frozen model integrity failure")

    policy = json.loads((EVALUATION / "frozen_policy.json").read_text())

    if float(policy["threshold"]) != THRESHOLD:
        raise ValueError("Frozen threshold mismatch")

    if policy["artifact_sha256"] != MODEL_SHA256:
        raise ValueError("Artifact provenance mismatch")

    protected_files = [
        FROZEN,
        Path("data/Telco-Customer-Churn.csv"),
        EVALUATION / "frozen_policy.json",
        EVALUATION / "final_holdout_metrics.csv",
    ]

    before = {path: sha256(path) for path in protected_files}

    # Only deserialize the trusted, checksum-verified local artifact.
    frozen = joblib.load(FROZEN)
    model = frozen["selected_model"]

    samples = synthetic_customers()
    original_scores = score_batch(model, samples)

    ROOT.mkdir(parents=True, exist_ok=False)
    REPORT.mkdir(parents=True, exist_ok=False)

    client = configure_tracking()

    experiment_id = client.create_experiment(
        name=EXPERIMENT,
        artifact_location=(ROOT / "artifacts").as_uri(),
    )

    metrics = pd.read_csv(EVALUATION / "final_holdout_metrics.csv")

    require = {
        "Policy",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "brier",
        "log_loss",
    }

    if not require.issubset(metrics.columns):
        raise ValueError("Final metrics schema mismatch")

    runtime = sorted(
        {
            f"{canonicalize_name(d.metadata['Name'])}=={d.version}"
            for d in md.distributions()
            if canonicalize_name(d.metadata["Name"])
            not in {"pip", "setuptools", "wheel"}
        }
    )

    package_dir = ROOT / "model_package"

    mlflow.sklearn.save_model(
        sk_model=model,
        path=str(package_dir),
        serialization_format="cloudpickle",
        signature=infer_signature(
            samples,
            model.predict_proba(samples),
        ),
        pip_requirements=runtime,
        pyfunc_predict_fn="predict_proba",
    )

    manifest = model_manifest(package_dir)

    with mlflow.start_run(
        experiment_id=experiment_id,
        run_name="frozen-xgboost-final-policy",
    ) as run:
        run_id = run.info.run_id

        mlflow.log_params(
            {
                "candidate": policy["candidate"],
                "threshold": THRESHOLD,
                "random_seed": policy["random_seed"],
                "calibration_method": policy["calibration_method"],
                "model_fit_rows": policy["model_fit_rows"],
                "calibration_rows": policy["calibration_rows"],
                "policy_validation_rows": policy["policy_validation_rows"],
                "dataset_sha256": policy["dataset_sha256"],
                "frozen_artifact_sha256": MODEL_SHA256,
                "false_positive_cost": policy["false_positive_cost"],
                "false_negative_cost": policy["false_negative_cost"],
            }
        )

        estimator = model.steps[-1][1]

        for name, value in estimator.get_params().items():
            if value is None or isinstance(value, (str, int, float, bool)):
                mlflow.log_param(f"xgboost_{name}", value)

        for _, row in metrics.iterrows():
            prefix = str(row["Policy"]).lower()

            for metric in sorted(require - {"Policy"}):
                mlflow.log_metric(
                    f"holdout_{prefix}_{metric}",
                    float(row[metric]),
                )

        mlflow.log_metrics(
            {
                "training_cv_roc_auc": 0.8496,
                "training_cv_average_precision": 0.6706,
                "policy_validation_recall": 0.856187,
                "policy_validation_f1": 0.614646,
            }
        )

        mlflow.set_tags(
            {
                "project": "Customer Churn Retention Intelligence",
                "data_scope": "Illustrative customer snapshot",
                "evaluation_scope": "Previously recorded aggregate results",
                "holdout_re_evaluated": "false",
                "production_deployment": "false",
            }
        )

        for path in [
            TRAINING / "selected_candidate.json",
            TRAINING / "model_comparison.csv",
            EVALUATION / "frozen_policy.json",
            EVALUATION / "validation_metrics.json",
            EVALUATION / "calibration_comparison.json",
            EVALUATION / "final_holdout_metrics.csv",
            EVALUATION / "subgroup_evaluation.csv",
            Path("docs/MODEL_CARD.md"),
        ]:
            mlflow.log_artifact(str(path), "evidence")

        mlflow.log_artifact(str(FROZEN), "frozen_source")

        mlflow.log_artifacts(
            str(package_dir),
            artifact_path="model",
        )

        mlflow.log_dict(
            manifest,
            "evidence/model_manifest.json",
        )

    print("PASS | MLflow experiment and historical metrics recorded")

    version = mlflow.register_model(
        model_uri=f"runs:/{run_id}/model",
        name=MODEL_NAME,
    )

    model_uri = f"models:/{MODEL_NAME}/{version.version}"

    registered = client.get_model_version(
        MODEL_NAME,
        version.version,
    )

    if registered.run_id != run_id:
        raise ValueError("Registered model lineage mismatch")

    download_dir = ROOT / "verification"
    download_dir.mkdir()

    downloaded = Path(
        mlflow.artifacts.download_artifacts(
            artifact_uri=model_uri,
            dst_path=str(download_dir),
        )
    )

    if model_manifest(downloaded) != manifest:
        raise ValueError("Registered artifact integrity failure")

    restored = mlflow.sklearn.load_model(str(downloaded))
    restored_scores = score_batch(restored, samples)

    np.testing.assert_allclose(
        original_scores["churn_probability"],
        restored_scores["churn_probability"],
        rtol=0,
        atol=1e-10,
    )

    np.testing.assert_array_equal(
        original_scores["churn_prediction"],
        restored_scores["churn_prediction"],
    )

    print("PASS | Registered model lineage and artifact integrity")
    print("PASS | Registered model predictions match frozen model")

    # Reject invalid inputs without touching the real holdout.
    invalid_samples = [
        samples.drop(columns=["Contract"]),
        samples.assign(customerID="synthetic"),
        samples.assign(Contract="Invalid"),
        samples.assign(tenure=-1),
        samples.assign(MonthlyCharges=float("inf")),
        samples.assign(SeniorCitizen=3),
        samples.iloc[:0],
    ]

    failures = 0

    for invalid in invalid_samples:
        try:
            score_batch(restored, invalid)
        except ValueError:
            failures += 1
        else:
            raise AssertionError("Invalid input was accepted")

    print(f"PASS | {failures} invalid-input regression checks")

    restored_predictions = score_batch(restored, samples)

    np.testing.assert_allclose(
        restored_scores["churn_probability"],
        restored_predictions["churn_probability"],
        rtol=0,
        atol=1e-10,
    )

    receipt = {
        "experiment": EXPERIMENT,
        "run_id": run_id,
        "model_name": MODEL_NAME,
        "model_version": str(version.version),
        "model_uri": model_uri,
        "frozen_artifact_sha256": MODEL_SHA256,
        "threshold": THRESHOLD,
        "synthetic_test_rows": len(samples),
        "invalid_input_checks": failures,
        "registry_integrity_verified": True,
        "prediction_equivalence_verified": True,
        "holdout_re_evaluated": False,
        "backend": "Local SQLite",
        "production_deployment": False,
        "mlflow_version": mlflow.__version__,
    }

    (ROOT / "model_manifest.json").write_text(
        json.dumps(manifest, indent=2),
        encoding="utf-8",
    )

    (ROOT / "registry_receipt.json").write_text(
        json.dumps(receipt, indent=2),
        encoding="utf-8",
    )

    (REPORT / "registry_summary.json").write_text(
        json.dumps(receipt, indent=2),
        encoding="utf-8",
    )

    after = {path: sha256(path) for path in protected_files}

    if before != after:
        raise ValueError("Protected Phase 08 files changed")

    print("PASS | Frozen model and holdout results unchanged")

    print("\nREGISTRY SUMMARY")
    print(json.dumps(receipt, indent=2))

    print("\nSYNTHETIC BATCH PREDICTIONS")
    print(restored_scores.round(6).to_string(index=False))

    print("\nSTATUS: PHASE 09 MLFLOW IMPLEMENTATION VERIFIED")


if __name__ == "__main__":
    main()
