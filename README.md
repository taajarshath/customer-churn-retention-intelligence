# Customer Churn Prediction & Retention Intelligence

[![Core Project CI](https://github.com/taajarshath/customer-churn-retention-intelligence/actions/workflows/core-ci.yml/badge.svg)](https://github.com/taajarshath/customer-churn-retention-intelligence/actions)


An end-to-end Data Science and local MLOps portfolio project.

## Business objective

Identify churn-associated customer profiles and support hypothetical
limited-budget retention decisions using an illustrative telecom
customer snapshot.

## Verified results

| Metric | Result |
|---|---:|
| Customer records | 7,043 |
| Observed churn rate | 26.54% |
| Final model | XGBoost |
| Holdout ROC-AUC | 0.8472 |
| Holdout average precision | 0.6605 |
| Selected decision threshold | 0.20 |
| Holdout recall | 85.56% |
| Holdout precision | 48.71% |
| Holdout F1-score | 62.08% |
| Local regression tests | 78 passed |
| Model-independent CI tests | 58 passed |

## Architecture

Data validation → MySQL → EDA → leakage-safe ML pipeline →
model evaluation and TreeSHAP → MLflow local registry →
retention simulation → FastAPI → monitoring.

## Original contributions

Dataset contract, SQL analysis, statistical EDA, training and
evaluation pipeline, hypothetical retention simulator, versioned
model serving, synthetic drift monitoring and CI workflow.

## Technology

Python 3.12 on Ubuntu WSL, Pandas, NumPy, Pandera, MySQL,
SQLAlchemy, SciPy, scikit-learn, XGBoost, MLflow Skinny,
Plotly, FastAPI, Pydantic, Uvicorn, Prometheus client,
pytest, Ruff and GitHub Actions.

## Demonstrations

- [Retention dashboard](reports/retention/RETENTION_DASHBOARD.html)
- [Synthetic drift dashboard](reports/monitoring/DRIFT_DASHBOARD.html)
- [Model card](docs/MODEL_CARD.md)
- [API guide](docs/API_GUIDE.md)
- [Monitoring guide](docs/MONITORING_GUIDE.md)

Download the self-contained HTML reports to view them locally.

## Reproducibility

Use an isolated Linux Python 3.12 environment. The reviewed
Linux dependency locks are provided in requirements/.
Run bash scripts/core_ci.sh after installing the locked packages.

The CI suite uses synthetic inputs and does not require a private
trained model or raw dataset.

Dataset-dependent training and actual model-serving tests require
the authorized dataset and a locally created, verified model registry.

## Limitations

The dataset is a static illustrative snapshot. Model scores are
uncalibrated and do not establish future-month churn probabilities.
Hypothetical retention benefits are not demonstrated causal uplift
or actual company savings.

Monitoring results are synthetic simulations. No production
deployment, live model performance or cloud monitoring is claimed.

Streamlit runtime, full MLflow server, Grafana, Docker and Kubernetes
are deferred or optional extensions.

## Attribution

Original upstream candidate:
https://github.com/pavanabm05/customer-churn-prediction

The upstream MIT license is retained. Original authorship is
acknowledged separately from this project's added modules.

Portfolio implementation by Taaj Arshath.


## Source attribution and reproduction

Starting repository: https://github.com/pavanabm05/customer-churn-prediction

Audited revision: 5bdea8b39e8564cf20c5605db63c7f31defbe3fc.

Original author: Pavana B M. The upstream MIT license is preserved.

Dataset acquisition details are documented in data/README.md.
The model-free CI command is `bash scripts/core_ci.sh` after installing the reviewed Linux dependencies using the workflow's pinned lock files.
Private model artifacts are excluded. Exact artifact reconstruction from the public repository alone has not been verified.

## System Architecture

```mermaid
flowchart TD
    A[IBM Telco Dataset] --> B[Data Validation]
    B --> C[MySQL Storage and SQL Analysis]
    B --> D[EDA and Statistical Analysis]
    B --> E[ML Preprocessing and Training]
    E --> F[Model Evaluation and Threshold Selection]
    F --> G[MLflow Model Registry]
    G --> H[FastAPI Prediction Service]
    G --> I[Retention Intelligence Simulator]
    H --> J[Prometheus Application Metrics]
    G --> K[Simulated Drift Analysis]
    L[GitHub Actions CI] -.-> E
    L -.-> H
```

## Visual Results

### Customer Churn Analysis

![Customer Churn Analysis](docs/images/churn_by_contract.svg)

### Machine Learning Model Comparison

![Model Comparison](docs/images/model_comparison.svg)

### Threshold Optimization

![Threshold Comparison](docs/images/threshold_comparison.svg)

### Retention Intelligence

![Retention Simulation](docs/images/retention_simulation.svg)

Scenario: budget 100, contact cost 10, assumed risk reduction 25%. Benefits are hypothetical.
