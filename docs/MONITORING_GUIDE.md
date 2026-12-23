# Lightweight Model Monitoring

## Application Monitoring

The local API exposes Prometheus-format metrics at
the /metrics endpoint.

- HTTP request counters
- HTTP status-class counters
- Request latency histograms
- Registered model readiness gauge
- Structured application logging

## Local Execution

Activate the project Linux virtual environment and run:

    python -m uvicorn src.monitoring_api:app --host 127.0.0.1 --port 8000

Metrics URL: http://127.0.0.1:8000/metrics

## Drift Simulation

The simulation compares 24 reference records with
24 synthetically shifted records across 19 features.

- Stable reference alerts: 0
- Synthetic drift alerts: 4
- Prediction score KS statistic: 0.875
- Drift alert threshold: 0.25

## Limitations

- Drift results are synthetic, not production observations.
- Actual model performance requires outcome labels.
- The final holdout was not re-evaluated.
- Prometheus server and Grafana deployment are deferred.
- No production monitoring deployment is claimed.
