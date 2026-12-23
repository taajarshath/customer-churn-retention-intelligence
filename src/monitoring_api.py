"""Local API monitoring."""

import time

from fastapi import Response
from prometheus_client import (
    CONTENT_TYPE_LATEST,
    CollectorRegistry,
    Counter,
    Gauge,
    Histogram,
    generate_latest,
)

from src.churn_api import app

REGISTRY = CollectorRegistry()

REQUESTS = Counter(
    "churn_http_requests_total",
    "Completed requests",
    ["route", "status_class"],
    registry=REGISTRY,
)

LATENCY = Histogram(
    "churn_http_request_duration_seconds",
    "Request duration",
    ["route"],
    registry=REGISTRY,
)

READY = Gauge(
    "churn_model_ready",
    "Model readiness",
    registry=REGISTRY,
)

ROUTES = {
    "/health",
    "/ready",
    "/model-info",
    "/predict",
    "/predict/batch",
    "/docs",
    "/openapi.json",
}


@app.middleware("http")
async def collect_metrics(request, call_next):
    path = request.url.path
    if path == "/metrics":
        return await call_next(request)

    route = path if path in ROUTES else "other"
    started = time.perf_counter()
    response = await call_next(request)

    REQUESTS.labels(
        route=route,
        status_class=f"{response.status_code // 100}xx",
    ).inc()

    LATENCY.labels(route=route).observe(time.perf_counter() - started)
    return response


@app.get("/metrics", include_in_schema=False)
def metrics():
    READY.set(int(getattr(app.state, "ready", False)))
    return Response(
        content=generate_latest(REGISTRY),
        media_type=CONTENT_TYPE_LATEST,
    )
