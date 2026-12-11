from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import pytest
from fastapi.testclient import TestClient

from src.main import app
from src.preprocess import FEATURES, LABELS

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

PREDICTION_KEYS = {"is_threat", "threat_type", "confidence"}

EXPECTED_ENDPOINTS = {"/", "/demo", "/health", "/api/v1/predict", "/api/v1/metadata"}

@pytest.fixture(scope="module")
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client

def _post_prediction(client: TestClient, payload: dict[str, Any]) -> Any:
    return client.post("/api/v1/predict", json=payload)

def test_predict_normal_connection(client: TestClient) -> None:
    response = _post_prediction(client, NORMAL_PAYLOAD)

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == PREDICTION_KEYS
    assert body["is_threat"] is False
    assert body["threat_type"] == "Normal"
    assert 0.0 <= body["confidence"] <= 1.0

def test_predict_dos_connection(client: TestClient) -> None:
    response = _post_prediction(client, DOS_PAYLOAD)

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == PREDICTION_KEYS
    assert body["is_threat"] is True
    assert body["threat_type"] == "DoS"
    assert body["confidence"] > 0.5

def test_predict_missing_required_field_returns_422(client: TestClient) -> None:
    payload = dict(NORMAL_PAYLOAD)
    del payload["src_bytes"]

    response = _post_prediction(client, payload)

    assert response.status_code == 422, response.text
    locations = {str(part) for error in response.json()["detail"] for part in error["loc"]}
    assert "src_bytes" in locations

def test_predict_negative_src_bytes_returns_422(client: TestClient) -> None:
    payload = {**NORMAL_PAYLOAD, "src_bytes": -1}

    response = _post_prediction(client, payload)

    assert response.status_code == 422, response.text

def test_predict_serror_rate_above_one_returns_422(client: TestClient) -> None:
    payload = {**NORMAL_PAYLOAD, "serror_rate": 1.5}

    response = _post_prediction(client, payload)

    assert response.status_code == 422, response.text

def test_predict_rejects_extra_field(client: TestClient) -> None:
    payload = {**NORMAL_PAYLOAD, "unexpected_field": "unexpected_value"}

    response = _post_prediction(client, payload)

    assert response.status_code == 422, response.text
    locations = {str(part) for error in response.json()["detail"] for part in error["loc"]}
    assert "unexpected_field" in locations

def test_predict_unknown_categorical_value_is_accepted(client: TestClient) -> None:
    payload = {**NORMAL_PAYLOAD, "service": "not_a_real_service"}

    response = _post_prediction(client, payload)

    assert response.status_code == 200, response.text
    body = response.json()
    assert set(body) == PREDICTION_KEYS
    assert body["threat_type"] in set(LABELS)
    assert body["is_threat"] is (body["threat_type"] != "Normal")
    assert 0.0 <= body["confidence"] <= 1.0

def test_health_reports_model_loaded(client: TestClient) -> None:
    response = client.get("/health")

    assert response.status_code == 200, response.text
    assert response.json() == {"status": "ok", "model_loaded": True}

def test_root_returns_service_info(client: TestClient) -> None:
    response = client.get("/")

    assert response.status_code == 200, response.text
    body = response.json()
    assert body["version"], "version must be a non-empty string"
    assert body["version"].count(".") == 2, body["version"]
    assert isinstance(body["endpoints"], list)
    assert EXPECTED_ENDPOINTS.issubset(set(body["endpoints"]))


def test_demo_page_is_served(client: TestClient) -> None:
    response = client.get("/demo")

    assert response.status_code == 200, response.text
    assert "Network threat check" in response.text

def test_metadata_exposes_feature_contract(client: TestClient) -> None:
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
