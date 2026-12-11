"""Contract tests for the FastAPI intrusion-detection service.

The suite exercises the HTTP surface end to end through
``fastapi.testclient.TestClient``: request validation, inference for the
documented Normal and DoS examples, categorical handling for unseen values, and
the three service-introspection endpoints.  A single module-scoped client is
used so the application's lifespan handler - which preloads ``model.pkl``,
``scaler.pkl`` and ``metadata.json`` - runs exactly once for the whole module.

Assertions are deterministic: classification tests check the decision
(``is_threat`` / ``threat_type``) and the documented confidence bounds, never an
exact probability.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.preprocess import FEATURES, LABELS

#: Valid payloads verified against the trained model.
NORMAL_PAYLOAD: dict[str, Any] = {
    "duration": 0,
    "protocol_type": "tcp",
    "service": "http",
    "flag": "SF",
    "src_bytes": 232,
    "dst_bytes": 8153,
    "count": 5,
    "srv_count": 5,
    "serror_rate": 0.2,
    "dst_host_srv_count": 255,
}

DOS_PAYLOAD: dict[str, Any] = {
    "duration": 0,
    "protocol_type": "tcp",
    "service": "private",
    "flag": "S0",
    "src_bytes": 0,
    "dst_bytes": 0,
    "count": 123,
    "srv_count": 6,
    "serror_rate": 1.0,
    "dst_host_srv_count": 26,
}

#: Keys every successful prediction response must contain.
PREDICTION_KEYS = {"is_threat", "threat_type", "confidence"}

#: Endpoints advertised by ``GET /``.
EXPECTED_ENDPOINTS = {"/", "/health", "/api/v1/predict", "/api/v1/metadata"}


@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    """Return a TestClient bound to the real app with lifespan executed once.

    Using the context manager (rather than instantiating ``TestClient`` bare)
    triggers FastAPI startup/shutdown, so model and metadata preloading follows
    the production code path.
    """
    with TestClient(app) as test_client:
        yield test_client


def _post_prediction(client: TestClient, payload: dict[str, Any]) -> Any:
    """POST ``payload`` to the prediction endpoint and return the response."""
    return client.post("/api/v1/predict", json=payload)


# ---------------------------------------------------------------------------
# Prediction: documented golden paths
# ---------------------------------------------------------------------------


def test_predict_normal_connection(client: TestClient) -> None:
    """A known-benign connection is classified as Normal, not a threat."""
    response = _post_prediction(client, NORMAL_PAYLOAD)

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == PREDICTION_KEYS
    assert body["is_threat"] is False
    assert body["threat_type"] == "Normal"
    assert 0.0 <= body["confidence"] <= 1.0


def test_predict_dos_connection(client: TestClient) -> None:
    """A known denial-of-service connection is flagged as a high-confidence DoS."""
    response = _post_prediction(client, DOS_PAYLOAD)

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == PREDICTION_KEYS
    assert body["is_threat"] is True
    assert body["threat_type"] == "DoS"
    # The verified payload scores 1.0; assert only the meaningful threshold.
    assert body["confidence"] > 0.5


# ---------------------------------------------------------------------------
# Prediction: request validation
# ---------------------------------------------------------------------------


def test_predict_missing_required_field_returns_422(client: TestClient) -> None:
    """Omitting a required feature (src_bytes) is rejected with HTTP 422."""
    payload = dict(NORMAL_PAYLOAD)
    del payload["src_bytes"]

    response = _post_prediction(client, payload)

    assert response.status_code == 422, response.text
    locations = {str(part) for error in response.json()["detail"] for part in error["loc"]}
    assert "src_bytes" in locations


def test_predict_negative_src_bytes_returns_422(client: TestClient) -> None:
    """A negative byte count violates the ``ge=0`` constraint -> HTTP 422."""
    payload = {**NORMAL_PAYLOAD, "src_bytes": -1}

    response = _post_prediction(client, payload)

    assert response.status_code == 422, response.text


def test_predict_serror_rate_above_one_returns_422(client: TestClient) -> None:
    """A rate outside the documented 0..1 range is rejected -> HTTP 422."""
    payload = {**NORMAL_PAYLOAD, "serror_rate": 1.5}

    response = _post_prediction(client, payload)

    assert response.status_code == 422, response.text


def test_predict_rejects_extra_field(client: TestClient) -> None:
    """The schema uses ``extra="forbid"``, so unknown fields -> HTTP 422."""
    payload = {**NORMAL_PAYLOAD, "unexpected_field": "unexpected_value"}

    response = _post_prediction(client, payload)

    assert response.status_code == 422, response.text
    locations = {str(part) for error in response.json()["detail"] for part in error["loc"]}
    assert "unexpected_field" in locations


def test_predict_unknown_categorical_value_is_accepted(client: TestClient) -> None:
    """Unseen categorical values are encoded as unknown and still classified."""
    payload = {**NORMAL_PAYLOAD, "service": "not_a_real_service"}

    response = _post_prediction(client, payload)

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == PREDICTION_KEYS
    assert body["threat_type"] in set(LABELS)
    assert body["is_threat"] is (body["threat_type"] != "Normal")
    assert 0.0 <= body["confidence"] <= 1.0


# ---------------------------------------------------------------------------
# Service introspection endpoints
# ---------------------------------------------------------------------------


def test_health_reports_model_loaded(client: TestClient) -> None:
    """GET /health is 200 and reports the preloaded artifacts."""
    response = client.get("/health")

    assert response.status_code == 200, response.text
    assert response.json() == {"status": "ok", "model_loaded": True}


def test_root_returns_service_info(client: TestClient) -> None:
    """GET / exposes the service version and the advertised endpoint list."""
    response = client.get("/")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["version"], "version must be a non-empty string"
    assert body["version"].count(".") == 2, body["version"]
    assert isinstance(body["endpoints"], list)
    assert EXPECTED_ENDPOINTS.issubset(set(body["endpoints"]))


def test_metadata_exposes_feature_contract(client: TestClient) -> None:
    """GET /api/v1/metadata returns exactly the ten features and five labels."""
    response = client.get("/api/v1/metadata")

    assert response.status_code == 200, response.text
    body = response.json()

    assert len(body["features"]) == len(FEATURES) == 10
    assert set(body["features"]) == set(FEATURES)
    for name, spec in body["features"].items():
        assert spec["kind"] in {"numeric", "categorical"}, name
        assert spec["description"], name

    assert body["labels"] == list(LABELS)
    assert set(body["labels"]) == {"Normal", "DoS", "Probe", "R2L", "U2R"}
