from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

NORMAL_PREDICTION_EXAMPLE: dict[str, Any] = {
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

class PredictionRequest(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={"example": NORMAL_PREDICTION_EXAMPLE},
    )

    duration: float = Field(
        ...,
        ge=0.0,
        description="Length of the connection in seconds.",
    )
    protocol_type: str = Field(
        ...,
        min_length=1,
        description="Transport protocol of the connection, e.g. tcp, udp, icmp.",
    )
    service: str = Field(
        ...,
        min_length=1,
        description=(
            "Destination service (port) of the connection, e.g. http, private, "
            "domain_u. Unknown service names are accepted."
        ),
    )
    flag: str = Field(
        ...,
        min_length=1,
        description=(
            "TCP connection status flag summarising the handshake, e.g. SF, S0, REJ."
        ),
    )
    src_bytes: float = Field(
        ...,
        ge=0.0,
        description="Number of bytes sent from the source (client) to the destination.",
    )
    dst_bytes: float = Field(
        ...,
        ge=0.0,
        description="Number of bytes sent from the destination (server) to the source.",
    )
    count: float = Field(
        ...,
        ge=0.0,
        description=(
            "Number of connections to the same destination host in the past two "
            "seconds."
        ),
    )
    srv_count: float = Field(
        ...,
        ge=0.0,
        description="Number of connections to the same service in the past two seconds.",
    )
    serror_rate: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description=(
            "Fraction of connections to the same host that have SYN errors "
            "(0.0-1.0)."
        ),
    )
    dst_host_srv_count: float = Field(
        ...,
        ge=0.0,
        description=(
            "Number of connections to the same destination host and service in the "
            "past 100 connections."
        ),
    )

class PredictionResponse(BaseModel):
    is_threat: bool = Field(
        ...,
        description="True when the predicted class is anything other than Normal.",
    )
    threat_type: str = Field(
        ...,
        description="Predicted class: Normal, DoS, Probe, R2L or U2R.",
    )
    confidence: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Probability assigned to the predicted class.",
    )

class HealthResponse(BaseModel):
    status: Literal["ok"] = Field(
        default="ok",
        description="Service status; always 'ok' when the process is serving requests.",
    )
    model_loaded: bool = Field(
        ...,
        description="Whether the model and preprocessor artifacts are available.",
    )

class FeatureSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    kind: str = Field(..., description="Feature kind: 'numeric' or 'categorical'.")
    description: str = Field(..., description="What the feature represents.")
    example: Any = Field(..., description="An example value for the feature.")

class MetadataResponse(BaseModel):
    features: dict[str, FeatureSpec] = Field(
        ...,
        description="Feature contract keyed by feature name (src.preprocess.FEATURE_SPEC).",
    )
    labels: list[str] = Field(
        ...,
        description="Class labels in reporting order.",
    )
    trained_at: str = Field(
        ...,
        description="ISO-8601 timestamp recorded when the model was trained.",
    )
    metrics: dict[str, Any] = Field(
        ...,
        description="Evaluation metrics recorded in metadata.json.",
    )
    hyperparameters: dict[str, Any] = Field(
        ...,
        description="Hyperparameters used to fit the model.",
    )
    feature_importance: dict[str, float] = Field(
        ...,
        description="Per-feature importance scores recorded in metadata.json.",
    )

class RootResponse(BaseModel):
    service: str = Field(..., description="Human-readable service name.")
    name: str = Field(..., description="Service name (alias of 'service').")
    version: str = Field(..., description="API version.")
    docs_url: str = Field(..., description="Relative URL of the interactive docs.")
    endpoints: list[str] = Field(
        ...,
        description="Relative paths of the exposed API endpoints.",
    )

__all__ = [
    "NORMAL_PREDICTION_EXAMPLE",
    "FeatureSpec",
    "HealthResponse",
    "MetadataResponse",
    "PredictionRequest",
    "PredictionResponse",
    "RootResponse",
]
