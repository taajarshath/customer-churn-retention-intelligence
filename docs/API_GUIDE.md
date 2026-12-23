# Customer Churn Model Serving API

Local startup:

python -m uvicorn src.churn_api:app --host 127.0.0.1 --port 8000 --no-access-log

Endpoints:

- GET /health
- GET /ready
- GET /model-info
- POST /predict
- POST /predict/batch
- GET /docs

Model version 1 and decision threshold 0.20 are preserved.
Batch requests accept 1 to 100 validated customers.
Logs exclude customer input and prediction values.

The service is a local portfolio demonstration.
Production authentication, rate limiting and HTTPS are not implemented.
Model scores are uncalibrated snapshot associations.
No future prediction accuracy or causal retention effect is established.
