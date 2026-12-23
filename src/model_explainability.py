import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.model_selection import train_test_split
from xgboost import DMatrix

from src.ml_foundation import (
    CATEGORICAL,
    NUMERIC,
    SEED,
)
from src.model_evaluation import (
    ARTIFACT,
    OUTPUT,
    POLICY_HASH,
    load_split,
    sha256,
)

MODEL_CARD = Path("docs/MODEL_CARD.md")


def main():

    outputs = [
        OUTPUT / "shap_feature_importance.csv",
        OUTPUT / "shap_transformed_importance.csv",
        OUTPUT / "explainability_metadata.json",
        MODEL_CARD,
    ]

    if any(path.exists() for path in outputs):
        raise FileExistsError("Existing explanation outputs detected")

    policy_path = OUTPUT / "frozen_policy.json"

    if sha256(policy_path) != POLICY_HASH.read_text().strip():
        raise ValueError("Frozen policy integrity mismatch")

    policy = json.loads(
        policy_path.read_text(encoding="utf-8")
    )

    if sha256(ARTIFACT) != policy["artifact_sha256"]:
        raise ValueError("Frozen model integrity mismatch")

    evaluation_path = OUTPUT / "final_evaluation_metadata.json"

    evaluation = json.loads(
        evaluation_path.read_text(encoding="utf-8")
    )

    if (
        not evaluation["holdout_evaluated"]
        or not evaluation["policy_unchanged"]
        or evaluation["artifact_sha256"] != policy["artifact_sha256"]
        or evaluation["threshold"] != policy["threshold"]
    ):
        raise ValueError("Final evaluation evidence mismatch")

    holdout_report = OUTPUT / "final_holdout_metrics.csv"

    expected_report_hash = (
        "b446c0b110cea1ecc60c54ab726de5c9"
        "ad7afa7170e27bfbad4ec1dd72b89d21"
    )

    if sha256(holdout_report) != expected_report_hash:
        raise ValueError("Final holdout report changed")

    # Load only the locally created, hash-verified model.
    bundle = joblib.load(ARTIFACT)

    pipeline = bundle["base_model"]

    train_x, _, train_y, _ = load_split()

    _, remaining_x, _, remaining_y = train_test_split(
        train_x,
        train_y,
        test_size=0.4,
        random_state=SEED,
        stratify=train_y,
    )

    _, policy_x, _, _ = train_test_split(
        remaining_x,
        remaining_y,
        test_size=0.5,
        random_state=SEED,
        stratify=remaining_y,
    )

    sample = policy_x.sample(
        n=min(256, len(policy_x)),
        random_state=SEED,
    )

    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]

    transformed = preprocessor.transform(sample)

    names = preprocessor.get_feature_names_out()

    booster = classifier.get_booster()

    matrix = DMatrix(transformed)

    contributions = booster.predict(
        matrix,
        pred_contribs=True,
        approx_contribs=False,
    )

    margins = booster.predict(
        matrix,
        output_margin=True,
    )

    if contributions.shape != (
        len(sample), len(names) + 1
    ):
        raise ValueError("SHAP contribution shape mismatch")

    if not np.isfinite(contributions).all():
        raise ValueError("Nonfinite SHAP contributions")

    if not np.allclose(
        contributions.sum(axis=1),
        margins,
        rtol=1e-5,
        atol=1e-4,
    ):
        raise ValueError("TreeSHAP additivity check failed")

    expected_probabilities = pipeline.predict_proba(
        sample
    )[:, 1]

    if not np.allclose(
        expit(margins),
        expected_probabilities,
        rtol=1e-5,
        atol=1e-5,
    ):
        raise ValueError("Model prediction consistency failed")

    print("PASS | TreeSHAP additivity and prediction checks")

    values = contributions[:, :-1]

    transformed_importance = pd.DataFrame({
        "Feature": names,
        "MeanAbsoluteSHAP": np.abs(values).mean(axis=0),
    }).sort_values(
        "MeanAbsoluteSHAP",
        ascending=False,
    )

    grouped_indices = {}

    for index, name in enumerate(NUMERIC):
        grouped_indices[name] = [index]

    encoder = (
        preprocessor.named_transformers_["categorical"]
        .named_steps["encoder"]
    )

    start = len(NUMERIC)

    for name, categories in zip(
        CATEGORICAL, encoder.categories_, strict=True
    ):
        stop = start + len(categories)

        grouped_indices[name] = list(
            range(start, stop)
        )

        start = stop

    all_indices = [
        index
        for indices in grouped_indices.values()
        for index in indices
    ]

    if (
        len(grouped_indices) != 19
        or sorted(all_indices) != list(range(len(names)))
    ):
        raise ValueError("Original feature grouping mismatch")

    rows = []

    for name, indices in grouped_indices.items():

        combined = values[:, indices].sum(axis=1)

        rows.append({
            "Feature": name,
            "MeanAbsoluteGroupedSHAP": float(
                np.abs(combined).mean()
            ),
        })

    importance = pd.DataFrame(rows).sort_values(
        "MeanAbsoluteGroupedSHAP",
        ascending=False,
    )

    importance.to_csv(outputs[0], index=False)

    transformed_importance.to_csv(
        outputs[1], index=False
    )

    explanation = {
        "method": "XGBoost native exact TreeSHAP",
        "output_unit": "Raw model log-odds margin",
        "sample_rows": len(sample),
        "sample_source": "Training policy validation partition",
        "sampling_seed": SEED,
        "original_features": len(grouped_indices),
        "transformed_features": len(names),
        "additivity_verified": True,
        "individual_predictions_exported": False,
        "holdout_re_evaluated": False,
        "standalone_shap_package_used": False,
        "artifact_sha256": policy["artifact_sha256"],
    }

    with outputs[2].open(
        "x", encoding="utf-8"
    ) as file:
        json.dump(explanation, file, indent=2)

    results = pd.read_csv(holdout_report)

    default = results.loc[
        results["Policy"] == "Default"
    ].iloc[0]

    optimized = results.loc[
        results["Policy"] == "Optimized"
    ].iloc[0]

    reduction = (
        100 * (
            default["hypothetical_error_cost"]
            - optimized["hypothetical_error_cost"]
        )
        / default["hypothetical_error_cost"]
    )

    lines = [
        "# Customer Churn Model Card",
        "",
        "## Model Details",
        "",
        "- Model: XGBoost binary classifier.",
        "- CPU-only implementation.",
        "- Model fit rows: 3,380.",
        "- Candidate features: 19.",
        "- Random seed: 42.",
        "- Selected calibration policy: uncalibrated.",
        "- Selected decision threshold: 0.20.",
        "",
        "## Intended Use",
        "",
        "Illustrative churn-risk scoring and retention decision support.",
        "Not intended for autonomous decisions about individual customers.",
        "",
        "## Dataset",
        "",
        "IBM Telco illustrative customer snapshot, 7,043 records.",
        "Dataset provenance and redistribution limitations are documented separately.",
        "Raw customer-level data must not be publicly redistributed.",
        "",
        "## Training and Evaluation",
        "",
        "- Original training set: 5,634 customers.",
        "- Reserved holdout: 1,409 customers.",
        "- Calibration partition: 1,127 customers.",
        "- Policy validation partition: 1,127 customers.",
        "- Hyperparameters selected using original training cross-validation.",
        "- Calibration and threshold fixed before final holdout evaluation.",
        "- Full-snapshot descriptive EDA preceded splitting.",
        "",
        "## Final Holdout Performance",
        "",
        "| Metric | Default | Optimized |",
        "|---|---:|---:|",
    ]

    for metric in [
        "threshold",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "roc_auc",
        "average_precision",
        "brier",
        "log_loss",
        "TN",
        "FP",
        "FN",
        "TP",
        "hypothetical_error_cost",
    ]:
        lines.append(
            f"| {metric} | {default[metric]:.4f} "
            f"| {optimized[metric]:.4f} |"
        )

    lines.extend([
        "",
        "## Decision Cost Assumptions",
        "",
        "False positive: 1 hypothetical cost unit.",
        "False negative: 5 hypothetical cost units.",
        f"Observed hypothetical error-cost reduction: {reduction:.2f}%.",
        "This is not measured financial savings or retention uplift.",
        "",
        "## Explainability",
        "",
        "Native exact XGBoost TreeSHAP on 256 training-policy records.",
        "Contributions explain model log-odds, not causal effects.",
        "",
        "| Feature | Mean absolute grouped SHAP |",
        "|---|---:|",
    ])

    for row in importance.head(10).itertuples(index=False):
        lines.append(
            f"| {row.Feature} | "
            f"{row.MeanAbsoluteGroupedSHAP:.6f} |"
        )

    lines.extend([
        "",
        "## Responsible Evaluation and Limitations",
        "",
        "- Gender and senior-citizen subgroup metrics are separately reported.",
        "- Senior-citizen groups show different false-positive rates.",
        "- Subgroup differences do not establish fairness or discrimination.",
        "- Population representativeness is not established.",
        "- No causal interpretation or future-month forecasting claim.",
        "- Threshold optimization uses hypothetical costs.",
        "- No real-world retention intervention or uplift was tested.",
        "- Model performance monitoring requires subsequently observed outcomes.",
        (
            "- Native Windows runtime remains incompatible with its current "
            "application control policy; evaluation ran in local WSL 1."
        ),
        "- No production or cloud deployment has been verified.",
        "",
        "## Artifact Integrity",
        "",
        f"Local model SHA256: {policy['artifact_sha256']}",
        "",
    ])

    with MODEL_CARD.open(
        "x", encoding="utf-8"
    ) as file:
        file.write("\n".join(lines))

    if sha256(ARTIFACT) != policy["artifact_sha256"]:
        raise ValueError("Frozen model was modified")

    if sha256(holdout_report) != expected_report_hash:
        raise ValueError("Final holdout report was modified")

    print("\nTOP 10 MODEL ASSOCIATION FEATURES")
    print(importance.head(10).round(6).to_string(index=False))

    print("\nEXPLAINABILITY SUMMARY")
    print(json.dumps(explanation, indent=2))

    print("\nPASS | Model card created")
    print("PASS | Frozen model unchanged")
    print("PASS | Final holdout report unchanged")
    print("STATUS: PHASE 08 EXPLAINABILITY VERIFIED")


if __name__ == "__main__":
    main()
