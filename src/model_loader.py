"""Thread-safe lazy loading of the NSL-KDD model artifacts.

The module deliberately performs **no** file I/O at import time: importing it is
always safe, even when ``model.pkl``, ``scaler.pkl`` or ``metadata.json`` are
missing.  Artifacts are loaded on first use through :func:`load_artifacts`,
:func:`get_model`, :func:`get_preprocessor` or :func:`get_metadata`, guarded by a
process-wide :class:`threading.Lock` so concurrent first requests only load them
once.

Paths default to the project root and can be overridden with the ``MODEL_PATH``,
``SCALER_PATH`` and ``METADATA_PATH`` environment variables.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import pandas as pd

from src.preprocess import FEATURES, Preprocessor

logger = logging.getLogger(__name__)

#: Repository root (the directory containing ``model.pkl`` and ``scaler.pkl``).
PROJECT_ROOT: Final[Path] = Path(__file__).resolve().parents[1]

DEFAULT_MODEL_PATH: Final[Path] = PROJECT_ROOT / "model.pkl"
DEFAULT_SCALER_PATH: Final[Path] = PROJECT_ROOT / "scaler.pkl"
DEFAULT_METADATA_PATH: Final[Path] = PROJECT_ROOT / "metadata.json"

#: Keys that must be present in ``metadata.json`` for ``/api/v1/metadata``.
REQUIRED_METADATA_KEYS: Final[tuple[str, ...]] = (
    "trained_at",
    "metrics",
    "hyperparameters",
    "feature_importance",
)

_LOCK = threading.Lock()

_model: Any | None = None
_preprocessor: Preprocessor | None = None
_metadata: dict[str, Any] | None = None


class ModelNotLoadedError(RuntimeError):
    """Raised when the model artifacts are missing, unreadable or inconsistent.

    The message is written for operators: it names the offending path(s) and
    explains how to fix the deployment (run training or set the environment
    overrides).
    """


def _resolve_path(env_var: str, default: Path) -> Path:
    """Resolve an artifact path, honouring an optional environment override.

    Relative overrides are interpreted relative to :data:`PROJECT_ROOT` so that
    the service behaves the same regardless of the process working directory.
    """
    raw = os.environ.get(env_var, "").strip()
    if not raw:
        return default
    candidate = Path(raw).expanduser()
    if not candidate.is_absolute():
        candidate = PROJECT_ROOT / candidate
    return candidate.resolve()


def get_model_path() -> Path:
    """Return the resolved path of ``model.pkl`` (``MODEL_PATH`` override)."""
    return _resolve_path("MODEL_PATH", DEFAULT_MODEL_PATH)


def get_preprocessor_path() -> Path:
    """Return the resolved path of ``scaler.pkl`` (``SCALER_PATH`` override)."""
    return _resolve_path("SCALER_PATH", DEFAULT_SCALER_PATH)


def get_metadata_path() -> Path:
    """Return the resolved path of ``metadata.json`` (``METADATA_PATH`` override)."""
    return _resolve_path("METADATA_PATH", DEFAULT_METADATA_PATH)


def _missing_artifacts_message(missing: list[Path]) -> str:
    """Build an actionable error message for missing artifact files."""
    paths = ", ".join(f"'{path}'" for path in missing)
    return (
        f"Model artifact(s) not found: {paths}. The inference service requires "
        "model.pkl and scaler.pkl in the project root. Run the training pipeline "
        "to regenerate them, or point the MODEL_PATH and SCALER_PATH environment "
        "variables at valid artifact files."
    )


def _validate_loaded_artifacts(model: Any, preprocessor: Any) -> None:
    """Check that two loaded artifacts can be used together for inference.

    Raises:
        ModelNotLoadedError: If either object lacks the required inference
            methods, exposes no classes, or disagrees about the encoded feature
            count.
    """
    if not callable(getattr(model, "predict", None)) or not callable(
        getattr(model, "predict_proba", None)
    ):
        raise ModelNotLoadedError(
            "The loaded model does not expose both predict() and predict_proba(); "
            "make sure model.pkl contains a fitted scikit-learn classifier."
        )
    if not callable(getattr(preprocessor, "transform", None)):
        raise ModelNotLoadedError(
            "The loaded preprocessor does not expose transform(); make sure "
            "scaler.pkl contains a fitted src.preprocess.Preprocessor."
        )

    classes = getattr(model, "classes_", None)
    if classes is None or len(classes) == 0:
        raise ModelNotLoadedError(
            "The loaded model has no classes_; make sure model.pkl contains a "
            "fitted classifier."
        )

    expected_features = getattr(model, "n_features_in_", None)
    if expected_features is not None and callable(
        getattr(preprocessor, "get_feature_names_out", None)
    ):
        try:
            produced_features = len(preprocessor.get_feature_names_out())
        except Exception as exc:  # pragma: no cover - defensive
            raise ModelNotLoadedError(
                "Could not inspect the fitted preprocessor's output feature names; "
                "scaler.pkl may be corrupt or from an incompatible version."
            ) from exc
        if produced_features != int(expected_features):
            raise ModelNotLoadedError(
                "Model and preprocessor artifacts are out of sync: the "
                f"preprocessor produces {produced_features} features but the model "
                f"expects {int(expected_features)}. Regenerate both artifacts with "
                "the training pipeline."
            )


def load_artifacts() -> None:
    """Load the model and preprocessor into the process-wide cache.

    The function is idempotent and thread-safe.  It loads both artifacts before
    publishing either one, so callers never observe a half-initialised state.
    Metadata is loaded separately by :func:`get_metadata`, because predictions do
    not depend on it.

    Raises:
        ModelNotLoadedError: If a file is missing, cannot be unpickled, or is
            incompatible with the other artifact.
    """
    global _model, _preprocessor

    if _model is not None and _preprocessor is not None:
        return

    with _LOCK:
        # Double-checked locking: another thread may have loaded while waiting.
        if _model is not None and _preprocessor is not None:
            return

        model_path = get_model_path()
        scaler_path = get_preprocessor_path()
        missing = [path for path in (model_path, scaler_path) if not path.is_file()]
        if missing:
            raise ModelNotLoadedError(_missing_artifacts_message(missing))

        try:
            loaded_model = joblib.load(model_path)
            loaded_preprocessor = joblib.load(scaler_path)
        except Exception as exc:
            raise ModelNotLoadedError(
                "Failed to load model artifacts "
                f"('{model_path}', '{scaler_path}'): {exc}. Verify that both files "
                "are valid joblib pickles produced by the training pipeline."
            ) from exc

        _validate_loaded_artifacts(loaded_model, loaded_preprocessor)

        _model = loaded_model
        _preprocessor = loaded_preprocessor
        logger.info(
            "Loaded model from '%s' and preprocessor from '%s'.",
            model_path,
            scaler_path,
        )


def get_model() -> Any:
    """Return the cached fitted classifier, loading it on first use.

    Raises:
        ModelNotLoadedError: If the artifacts are unavailable.
    """
    if _model is None:
        load_artifacts()
    if _model is None:  # pragma: no cover - load_artifacts raises instead
        raise ModelNotLoadedError(_missing_artifacts_message([get_model_path()]))
    return _model


def get_preprocessor() -> Preprocessor:
    """Return the cached fitted preprocessor, loading it on first use.

    Raises:
        ModelNotLoadedError: If the artifacts are unavailable.
    """
    if _preprocessor is None:
        load_artifacts()
    if _preprocessor is None:  # pragma: no cover - load_artifacts raises instead
        raise ModelNotLoadedError(_missing_artifacts_message([get_preprocessor_path()]))
    return _preprocessor


def get_metadata() -> dict[str, Any]:
    """Return the cached contents of ``metadata.json``, loading it on first use.

    Raises:
        ModelNotLoadedError: If the file is missing, is not valid JSON, or does
            not contain the keys required by the metadata endpoint.
    """
    global _metadata

    if _metadata is not None:
        return _metadata

    with _LOCK:
        if _metadata is not None:
            return _metadata

        metadata_path = get_metadata_path()
        if not metadata_path.is_file():
            raise ModelNotLoadedError(
                f"Model metadata not found: '{metadata_path}'. The metadata "
                "endpoint requires metadata.json in the project root; regenerate "
                "it with the training pipeline or set METADATA_PATH."
            )

        try:
            with metadata_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except (OSError, ValueError) as exc:
            raise ModelNotLoadedError(
                f"Could not read model metadata from '{metadata_path}': {exc}. "
                "Ensure metadata.json is valid JSON produced by the training "
                "pipeline."
            ) from exc

        if not isinstance(payload, dict):
            raise ModelNotLoadedError(
                f"Model metadata in '{metadata_path}' must be a JSON object."
            )

        missing_keys = [key for key in REQUIRED_METADATA_KEYS if key not in payload]
        if missing_keys:
            raise ModelNotLoadedError(
                f"Model metadata in '{metadata_path}' is incomplete; missing key(s): "
                + ", ".join(missing_keys)
                + ". Regenerate metadata.json with the training pipeline."
            )

        if not isinstance(payload.get("trained_at"), str) or not all(
            isinstance(payload.get(key), dict)
            for key in ("metrics", "hyperparameters", "feature_importance")
        ):
            raise ModelNotLoadedError(
                f"Model metadata in '{metadata_path}' has invalid value types: "
                "'trained_at' must be a string and 'metrics', 'hyperparameters' and "
                "'feature_importance' must be objects."
            )

        _metadata = payload
        logger.info("Loaded model metadata from '%s'.", metadata_path)
        return _metadata


def predict(features: Mapping[str, Any]) -> tuple[str, float]:
    """Classify a single connection.

    Args:
        features: Mapping containing every name in :data:`src.preprocess.FEATURES`.

    Returns:
        ``(label, confidence)`` where ``label`` is the class predicted by the
        fitted model (e.g. ``"Normal"``) and ``confidence`` is the probability of
        that class according to ``predict_proba``.  Probability columns are mapped
        through ``model.classes_`` rather than :data:`src.preprocess.LABELS`,
        because scikit-learn sorts classes alphabetically.

    Raises:
        ValueError: If a required feature is missing from ``features``.
        ModelNotLoadedError: If the model artifacts are unavailable.
        RuntimeError: If the model returns a malformed probability matrix.
    """
    model = get_model()
    preprocessor = get_preprocessor()

    missing = [name for name in FEATURES if name not in features]
    if missing:
        raise ValueError(
            "Missing required feature(s): " + ", ".join(missing)
        )

    row = {name: features[name] for name in FEATURES}
    frame = pd.DataFrame([row], columns=FEATURES)

    matrix = preprocessor.transform(frame)
    prediction = model.predict(matrix)
    probabilities = np.asarray(model.predict_proba(matrix), dtype=np.float64)

    classes = [str(label) for label in model.classes_]
    if probabilities.ndim != 2 or probabilities.shape[0] != 1:
        raise RuntimeError(
            "Model predict_proba() returned an unexpected shape: "
            f"{probabilities.shape}; expected (1, n_classes)."
        )
    if probabilities.shape[1] != len(classes):
        raise RuntimeError(
            "Model predict_proba() returned "
            f"{probabilities.shape[1]} columns but model.classes_ has "
            f"{len(classes)} entries."
        )

    scores = dict(zip(classes, probabilities[0], strict=True))
    label = str(prediction[0])
    confidence = float(scores.get(label, float(probabilities[0].max())))
    confidence = min(max(confidence, 0.0), 1.0)

    logger.debug("Predicted %s with confidence %.6f.", label, confidence)
    return label, confidence


def is_model_loaded() -> bool:
    """Return whether both model and preprocessor are currently cached."""
    return _model is not None and _preprocessor is not None


def reset_artifacts() -> None:
    """Clear the artifact cache.

    Primarily useful for tests and for reloading artifacts in a running process;
    the next access lazily reloads them.
    """
    global _model, _preprocessor, _metadata
    with _LOCK:
        _model = None
        _preprocessor = None
        _metadata = None


__all__ = [
    "DEFAULT_METADATA_PATH",
    "DEFAULT_MODEL_PATH",
    "DEFAULT_SCALER_PATH",
    "ModelNotLoadedError",
    "PROJECT_ROOT",
    "get_metadata",
    "get_metadata_path",
    "get_model",
    "get_model_path",
    "get_preprocessor",
    "get_preprocessor_path",
    "is_model_loaded",
    "load_artifacts",
    "predict",
    "reset_artifacts",
]
