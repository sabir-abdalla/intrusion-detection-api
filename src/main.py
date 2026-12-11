from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse

from src.model_loader import (
    ModelNotLoadedError,
    get_metadata,
    load_artifacts,
    predict as run_prediction,
)
from src.preprocess import FEATURE_SPEC, LABELS
from src.schemas import (
    HealthResponse,
    MetadataResponse,
    PredictionRequest,
    PredictionResponse,
    RootResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

SERVICE_NAME = "AI Threat Detection API"
API_VERSION = "1.0.0"

DESCRIPTION = """
Inference service for an NSL-KDD intrusion-detection model (Random Forest).

The service classifies a single network connection into one of five classes:
Normal, DoS, Probe, R2L or U2R.  The ten accepted features are defined by the
shared preprocessing contract in ``src.preprocess``; categorical values that were
not seen during training are accepted and encoded as all-zero indicator blocks.
""".strip()

STATIC_DIR = Path(__file__).resolve().parent / "static"

@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    try:
        load_artifacts()
        logger.info("Model artifacts preloaded during startup.")
    except ModelNotLoadedError as exc:
        logger.warning(
            "Model artifacts are unavailable at startup; prediction and metadata "
            "endpoints will return HTTP 503 until they are provided: %s",
            exc,
        )
    except Exception:
        logger.warning(
            "Unexpected error while preloading model artifacts; the API will "
            "continue with lazy loading.",
            exc_info=True,
        )

    try:
        get_metadata()
        logger.info("Model metadata preloaded during startup.")
    except ModelNotLoadedError as exc:
        logger.warning(
            "Model metadata is unavailable at startup; /api/v1/metadata will "
            "return HTTP 503 until it is provided: %s",
            exc,
        )
    except Exception:
        logger.warning(
            "Unexpected error while preloading model metadata.",
            exc_info=True,
        )

    yield

    logger.info("AI Threat Detection API shutting down.")

app = FastAPI(
    title=SERVICE_NAME,
    version=API_VERSION,
    description=DESCRIPTION,
    lifespan=lifespan,
)

@app.exception_handler(ModelNotLoadedError)
async def model_not_loaded_exception_handler(
    request: Request, exc: ModelNotLoadedError
) -> JSONResponse:
    logger.error(
        "Model unavailable while handling %s %s: %s",
        request.method,
        request.url.path,
        exc,
    )
    return JSONResponse(
        status_code=503,
        content={
            "detail": str(exc)
            or "Model artifacts are not available; prediction is disabled."
        },
    )

@app.exception_handler(Exception)
async def unhandled_exception_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    logger.error(
        "Unhandled exception while handling %s %s: %s",
        request.method,
        request.url.path,
        exc,
        exc_info=exc,
    )
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error."},
    )

@app.get("/demo", include_in_schema=False)
def demo_page() -> FileResponse:
    return FileResponse(STATIC_DIR / "demo.html")

@app.get(
    "/",
    response_model=RootResponse,
    summary="Service information",
    tags=["service"],
)
def read_root() -> RootResponse:
    return RootResponse(
        service=SERVICE_NAME,
        name=SERVICE_NAME,
        version=app.version,
        docs_url=app.docs_url or "/docs",
        endpoints=[
            "/",
            "/demo",
            "/health",
            "/api/v1/predict",
            "/api/v1/metadata",
        ],
    )

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    tags=["service"],
)
def health_check() -> HealthResponse:
    try:
        load_artifacts()
        model_loaded = True
    except ModelNotLoadedError as exc:
        logger.warning("Health check: model not loaded: %s", exc)
        model_loaded = False

    return HealthResponse(status="ok", model_loaded=model_loaded)

@app.post(
    "/api/v1/predict",
    response_model=PredictionResponse,
    summary="Classify a network connection",
    tags=["inference"],
)
def predict_connection(
    payload: PredictionRequest,
) -> PredictionResponse | JSONResponse:
    try:
        threat_type, confidence = run_prediction(payload.model_dump())
    except ModelNotLoadedError:
        raise
    except Exception:
        logger.exception(
            "Inference failed for protocol_type=%r service=%r flag=%r.",
            payload.protocol_type,
            payload.service,
            payload.flag,
        )
        return JSONResponse(
            status_code=500,
            content={"detail": "Internal server error during inference."},
        )

    is_threat = threat_type != "Normal"
    logger.info(
        "Prediction: threat_type=%s confidence=%.4f is_threat=%s",
        threat_type,
        confidence,
        is_threat,
    )
    return PredictionResponse(
        is_threat=is_threat,
        threat_type=threat_type,
        confidence=confidence,
    )

@app.get(
    "/api/v1/metadata",
    response_model=MetadataResponse,
    summary="Model metadata",
    tags=["inference"],
)
def metadata_endpoint() -> MetadataResponse:
    metadata = get_metadata()
    load_artifacts()

    return MetadataResponse(
        features=FEATURE_SPEC,
        labels=list(LABELS),
        trained_at=metadata["trained_at"],
        metrics=metadata["metrics"],
        hyperparameters=metadata["hyperparameters"],
        feature_importance={
            str(name): float(value)
            for name, value in metadata["feature_importance"].items()
        },
    )
