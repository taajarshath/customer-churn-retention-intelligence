import json
import logging
import threading
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from src.api_schemas import (
    BatchInput,
    BatchOutput,
    CustomerInput,
    PredictionOutput,
)
from src.churn_inference import (
    THRESHOLD,
    score_batch,
    validate_features,
)
from src.retention_engine import MODEL_URI, load_registered_model

LOGGER = logging.getLogger("uvicorn.error")


@asynccontextmanager
async def lifespan(application):
    application.state.model = load_registered_model()
    application.state.lock = threading.Lock()
    application.state.ready = True

    try:
        yield
    finally:
        application.state.ready = False
        application.state.model = None


app = FastAPI(
    title="Customer Churn Retention Intelligence API",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def request_logging(request, call_next):
    request_id = str(uuid.uuid4())
    started = time.perf_counter()

    try:
        response = await call_next(request)
    # API boundary: return a sanitized error without exposing internals.
    except Exception:  # noqa: BLE001
        response = JSONResponse(
            status_code=500,
            content={"detail": "Internal service error"},
        )

    response.headers["X-Request-ID"] = request_id

    LOGGER.info(
        json.dumps(
            {
                "event": "request_completed",
                "request_id": request_id,
                "status_code": response.status_code,
                "duration_ms": round(
                    (time.perf_counter() - started) * 1000,
                    3,
                ),
            }
        )
    )

    return response


@app.exception_handler(RequestValidationError)
async def validation_error(_request, exc):
    return JSONResponse(
        status_code=422,
        content={
            "detail": "Request validation failed",
            "error_count": len(exc.errors()),
        },
    )


@app.get("/health")
def health():
    return {"status": "healthy"}


@app.get("/ready")
def ready(request: Request):
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(503, "Model not ready")

    return {"status": "ready", "model_version": "1"}


@app.get("/model-info")
def model_info():
    return {
        "model_uri": MODEL_URI,
        "model_version": "1",
        "threshold": THRESHOLD,
        "features": 19,
        "calibration": "uncalibrated",
        "production_deployment": False,
    }


def predict_customers(request, customers):
    if not getattr(request.app.state, "ready", False):
        raise HTTPException(503, "Model not ready")

    frame = pd.DataFrame([customer.model_dump() for customer in customers])

    try:
        validated = validate_features(frame)
    except ValueError:
        raise HTTPException(
            422,
            "Inconsistent customer features",
        ) from None

    with request.app.state.lock:
        scores = score_batch(
            request.app.state.model,
            validated,
        )

    return [
        PredictionOutput(
            churn_probability=float(row["churn_probability"]),
            churn_prediction=int(row["churn_prediction"]),
            classification=(
                "High risk" if row["churn_prediction"] == 1 else "Below threshold"
            ),
            model_version="1",
            threshold=THRESHOLD,
        )
        for row in scores.to_dict("records")
    ]


@app.post("/predict", response_model=PredictionOutput)
def predict(customer: CustomerInput, request: Request):
    return predict_customers(request, [customer])[0]


@app.post("/predict/batch", response_model=BatchOutput)
def predict_batch(batch: BatchInput, request: Request):
    predictions = predict_customers(
        request,
        batch.customers,
    )

    return BatchOutput(
        count=len(predictions),
        predictions=predictions,
        model_version="1",
        threshold=THRESHOLD,
    )
