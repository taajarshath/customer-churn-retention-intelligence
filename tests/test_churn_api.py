import json
import socket
import subprocess
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import ProxyHandler, Request, build_opener

import pytest

from src.churn_inference import synthetic_customers

OPENER = build_opener(ProxyHandler({}))


def call(base, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()

    request = Request(
        base + path,
        data=data,
        headers={"Content-Type": "application/json"},
    )

    try:
        with OPENER.open(request, timeout=15) as response:
            return response.status, json.load(response)
    except HTTPError as error:
        with error:
            return error.code, json.load(error)


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]

    base = f"http://127.0.0.1:{port}"
    path = tmp_path_factory.mktemp("api") / "server.log"

    with path.open("w", encoding="utf-8") as log:
        process = subprocess.Popen(
            [
                sys.executable,
                "-m",
                "uvicorn",
                "src.churn_api:app",
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--no-access-log",
            ],
            stdout=log,
            stderr=subprocess.STDOUT,
        )

        try:
            for _ in range(180):
                if process.poll() is not None:
                    pytest.fail(path.read_text())

                try:
                    status, body = call(base, "/ready")

                    if status == 200 and body["status"] == "ready":
                        break

                except (URLError, TimeoutError):
                    pass

                time.sleep(0.5)
            else:
                pytest.fail("API startup timeout")

            yield base, path

        finally:
            if process.poll() is None:
                process.terminate()

                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=15)


@pytest.fixture
def customers():
    return synthetic_customers().to_dict("records")


@pytest.mark.parametrize(
    "path",
    ["/health", "/ready", "/model-info"],
)
def test_health_endpoints(server, path):
    status, _ = call(server[0], path)
    assert status == 200


def test_single(server, customers):
    status, body = call(server[0], "/predict", customers[0])
    assert status == 200
    assert body["model_version"] == "1"
    assert body["churn_prediction"] == 1
    assert body["churn_probability"] == pytest.approx(
        0.730879,
        abs=1e-6,
    )


def test_batch(server, customers):
    status, body = call(
        server[0],
        "/predict/batch",
        {"customers": customers},
    )

    assert status == 200
    assert body["count"] == 2
    assert body["predictions"][1]["churn_prediction"] == 0


def test_prediction_consistency(server, customers):
    _, single = call(server[0], "/predict", customers[0])

    _, batch = call(
        server[0],
        "/predict/batch",
        {"customers": customers},
    )

    assert single == batch["predictions"][0]


def test_missing_total_zero_tenure(server, customers):
    customer = {
        **customers[0],
        "tenure": 0,
        "TotalCharges": None,
    }

    status, body = call(server[0], "/predict", customer)

    assert status == 200
    assert 0 <= body["churn_probability"] <= 1


def test_missing_feature(server, customers):
    customer = dict(customers[0])
    customer.pop("Contract")

    status, _ = call(server[0], "/predict", customer)
    assert status == 422


def test_extra_feature(server, customers):
    customer = {**customers[0], "customerID": "private-marker"}

    status, body = call(server[0], "/predict", customer)

    assert status == 422
    assert "private-marker" not in json.dumps(body)


@pytest.mark.parametrize(
    "change",
    [
        {"tenure": -1},
        {"tenure": 73},
        {"tenure": "5"},
        {"tenure": True},
        {"SeniorCitizen": 3},
        {"Contract": "Invalid"},
        {"MonthlyCharges": -1},
        {"TotalCharges": None},
        {"PhoneService": "No", "MultipleLines": "Yes"},
        {"InternetService": "No", "OnlineSecurity": "Yes"},
    ],
)
def test_invalid_inputs(server, customers, change):
    status, _ = call(
        server[0],
        "/predict",
        {**customers[0], **change},
    )

    assert status == 422


@pytest.mark.parametrize("count", [0, 101])
def test_batch_limits(server, customers, count):
    status, _ = call(
        server[0],
        "/predict/batch",
        {"customers": [customers[0]] * count},
    )

    assert status == 422


def test_invalid_batch(server, customers):
    status, _ = call(
        server[0],
        "/predict/batch",
        {"customers": [{**customers[0], "tenure": -1}]},
    )

    assert status == 422


def test_openapi(server):
    status, body = call(server[0], "/openapi.json")

    assert status == 200
    assert "/predict" in body["paths"]


def test_swagger(server):
    with OPENER.open(server[0] + "/docs", timeout=10) as response:
        assert response.status == 200
        assert "swagger" in response.read().decode().lower()


def test_private_logging(server, customers):
    customer = {
        **customers[0],
        "customerID": "private-test-marker",
    }

    status, _ = call(server[0], "/predict", customer)

    assert status == 422
    assert "private-test-marker" not in server[1].read_text()
