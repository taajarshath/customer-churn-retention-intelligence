#!/usr/bin/env bash

set -euo pipefail

python -m pip check

python -m ruff check \
    src/api_schemas.py \
    src/churn_api.py \
    src/churn_inference.py \
    src/retention_engine.py \
    src/drift_monitoring.py \
    src/monitoring_api.py \
    tests/test_ci_smoke.py

python -m pytest -q -p no:cacheprovider \
    tests/test_dataset_contract.py \
    tests/test_ml_foundation.py \
    tests/test_retention_engine.py \
    tests/test_ci_smoke.py
