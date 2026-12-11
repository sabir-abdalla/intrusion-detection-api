"""Train and evaluate the NSL-KDD intrusion detection model.

Run from the project root::

    .\\.venv\\Scripts\\python.exe -m src.train

The script loads the canonical train/test splits (downloading them when absent),
fits the shared :class:`~src.preprocess.Preprocessor`, trains a random forest,
reports metrics on ``KDDTest+`` and writes the production artifacts:

* ``model.pkl``   - fitted ``RandomForestClassifier``
* ``scaler.pkl``  - fitted ``Preprocessor`` (encoder + scaler)
* ``metadata.json`` - features, labels, hyperparameters and test metrics
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if __package__ in (None, "") and str(PROJECT_ROOT) not in sys.path:
    # Allow ``python src/train.py`` in addition to ``python -m src.train``.
    sys.path.insert(0, str(PROJECT_ROOT))

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)

from src.preprocess import (
    CATEGORICAL_FEATURES,
    FEATURES,
    LABELS,
    NUMERIC_FEATURES,
    Preprocessor,
    load_nsl_kdd,
    map_label,
)

DATA_DIR = PROJECT_ROOT / "data"
TRAIN_FILE = DATA_DIR / "KDDTrain+.txt"
TEST_FILE = DATA_DIR / "KDDTest+.txt"
MODEL_PATH = PROJECT_ROOT / "model.pkl"
SCALER_PATH = PROJECT_ROOT / "scaler.pkl"
METADATA_PATH = PROJECT_ROOT / "metadata.json"

RANDOM_STATE = 42
#: Exact estimator configuration captured in ``metadata.json``.
RF_PARAMS: dict[str, Any] = {
    "n_estimators": 200,
    "random_state": RANDOM_STATE,
    "n_jobs": -1,
    "class_weight": "balanced",
}


def _load_downloader() -> ModuleType:
    """Import ``data/download_data.py`` by path (``data`` is not a package)."""
    module_path = DATA_DIR / "download_data.py"
    spec = importlib.util.spec_from_file_location("nsl_kdd_download", module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load dataset downloader from {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def ensure_dataset() -> None:
    """Download the train/test files when either is missing or empty."""
    missing = [
        path.name
        for path in (TRAIN_FILE, TEST_FILE)
        if not path.is_file() or path.stat().st_size == 0
    ]
    if not missing:
        return
    print(f"Missing dataset file(s): {', '.join(missing)} - downloading...")
    _load_downloader().run(data_dir=DATA_DIR)


def load_split(path: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Load one split and return ``(features, mapped_labels)``.

    Args:
        path: Dataset file path.

    Returns:
        Feature DataFrame with :data:`FEATURES` columns and a label array.

    Raises:
        ValueError: If a raw class value is not part of the NSL-KDD taxonomy.
    """
    frame = load_nsl_kdd(path)
    features = frame.loc[:, FEATURES].copy()
    labels = np.asarray([map_label(value) for value in frame["class"]], dtype=object)
    unknown = sorted(set(labels) - set(LABELS))
    if unknown:  # pragma: no cover - map_label already raises for unknown names
        raise ValueError(f"Unexpected mapped labels: {unknown}")
    return features, labels


def aggregate_feature_importances(
    preprocessor: Preprocessor, model: RandomForestClassifier
) -> dict[str, float]:
    """Sum one-hot encoded impurity importances back to the input features.

    Args:
        preprocessor: Fitted preprocessor used to build the model matrix.
        model: Fitted random forest with ``feature_importances_``.

    Returns:
        Mapping of every entry in :data:`FEATURES` to its total importance.
        Values sum to ``1.0`` (up to floating point error).
    """
    importances = np.asarray(model.feature_importances_, dtype=np.float64)
    encoded_names = preprocessor.get_feature_names_out()
    if len(encoded_names) != len(importances):
        raise ValueError(
            "Encoded feature names and model importances have different lengths: "
            f"{len(encoded_names)} vs {len(importances)}."
        )

    numeric = set(preprocessor.numeric_features)
    totals = {feature: 0.0 for feature in FEATURES}
    for name, value in zip(encoded_names, importances):
        owner: str | None = None
        if name in numeric:
            owner = name
        else:
            for feature in preprocessor.categorical_features:
                if name.startswith(f"{feature}_"):
                    owner = feature
                    break
        if owner is None:
            raise ValueError(f"Cannot attribute encoded feature {name!r} to an input feature.")
        totals[owner] += float(value)
    return {feature: totals[feature] for feature in FEATURES}


def evaluate(
    model: RandomForestClassifier, X_test: np.ndarray, y_test: np.ndarray
) -> dict[str, Any]:
    """Compute accuracy, macro F1, per-class metrics and the confusion matrix."""
    y_pred = model.predict(X_test)

    report = classification_report(
        y_test,
        y_pred,
        labels=LABELS,
        output_dict=True,
        zero_division=0,
    )
    per_class = {
        label: {
            "precision": float(report[label]["precision"]),
            "recall": float(report[label]["recall"]),
            "f1": float(report[label]["f1-score"]),
            "support": int(report[label]["support"]),
        }
        for label in LABELS
    }
    matrix = confusion_matrix(y_test, y_pred, labels=LABELS)
    return {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "macro_f1": float(
            f1_score(y_test, y_pred, labels=LABELS, average="macro", zero_division=0)
        ),
        "per_class": per_class,
        "confusion_matrix": matrix.astype(int).tolist(),
    }


def build_metadata(
    *,
    metrics: dict[str, Any],
    feature_importance: dict[str, float],
    train_rows: int,
    test_rows: int,
) -> dict[str, Any]:
    """Assemble the ``metadata.json`` payload required by the API contract."""
    trained_at = (
        datetime.now(timezone.utc)
        .isoformat(timespec="seconds")
        .replace("+00:00", "Z")
    )
    return {
        "model": "RandomForestClassifier",
        "trained_at": trained_at,
        "features": FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "numeric_features": NUMERIC_FEATURES,
        "labels": LABELS,
        "dataset": {
            "train_rows": int(train_rows),
            "test_rows": int(test_rows),
            "train_file": "data/KDDTrain+.txt",
            "test_file": "data/KDDTest+.txt",
        },
        "hyperparameters": dict(RF_PARAMS),
        "metrics": metrics,
        "feature_importance": feature_importance,
    }


def _print_header(title: str) -> None:
    """Print a compact section header."""
    print()
    print("=" * 72)
    print(title)
    print("=" * 72)


def _print_metrics(prefix: str, metrics: dict[str, Any]) -> None:
    """Print accuracy, macro F1 and the per-class table."""
    print(f"{prefix} accuracy : {metrics['accuracy']:.4f}")
    print(f"{prefix} macro F1 : {metrics['macro_f1']:.4f}")
    print()
    print(f"{'label':<10}{'precision':>11}{'recall':>10}{'f1':>10}{'support':>10}")
    print("-" * 51)
    for label in LABELS:
        row = metrics["per_class"][label]
        print(
            f"{label:<10}{row['precision']:>11.4f}{row['recall']:>10.4f}"
            f"{row['f1']:>10.4f}{row['support']:>10d}"
        )


def _print_confusion_matrix(metrics: dict[str, Any]) -> None:
    """Print the confusion matrix with row/column labels."""
    print()
    print("Confusion matrix (rows = true, columns = predicted):")
    label_width = max(len(label) for label in LABELS) + 2
    print(" " * (label_width + 2) + "".join(f"{label:>{label_width}}" for label in LABELS))
    for label, row in zip(LABELS, metrics["confusion_matrix"]):
        print(f"{label:<{label_width}}" + "".join(f"{value:>{label_width}d}" for value in row))


def _print_feature_importance(feature_importance: dict[str, float]) -> None:
    """Print feature importances, highest first."""
    print()
    print("Feature importance (one-hot importances aggregated per input feature):")
    ordered = sorted(feature_importance.items(), key=lambda item: item[1], reverse=True)
    for feature, value in ordered:
        print(f"  {feature:<22}{value:>9.4f}")


def main() -> int:
    """Train, evaluate and persist the model.  Returns a process exit code."""
    started = time.perf_counter()
    print(f"Project root: {PROJECT_ROOT}")

    ensure_dataset()

    _print_header("Loading NSL-KDD data")
    X_train, y_train = load_split(TRAIN_FILE)
    X_test, y_test = load_split(TEST_FILE)
    print(f"Train rows: {len(X_train):,}  ({TRAIN_FILE.name})")
    print(f"Test rows : {len(X_test):,}  ({TEST_FILE.name})")
    print("Train label counts: " + ", ".join(
        f"{label}={int((y_train == label).sum()):,}" for label in LABELS
    ))
    print("Test label counts : " + ", ".join(
        f"{label}={int((y_test == label).sum()):,}" for label in LABELS
    ))

    _print_header("Preprocessing")
    preprocessor = Preprocessor()
    X_train_matrix = preprocessor.fit_transform(X_train)
    X_test_matrix = preprocessor.transform(X_test)
    print(f"Encoded features: {X_train_matrix.shape[1]}")
    print(f"Train matrix shape: {X_train_matrix.shape}")
    print(f"Test matrix shape : {X_test_matrix.shape}")

    _print_header("Training RandomForestClassifier")
    print(f"Hyperparameters: {RF_PARAMS}")
    model = RandomForestClassifier(**RF_PARAMS)
    fit_started = time.perf_counter()
    model.fit(X_train_matrix, y_train)
    print(f"Fit time: {time.perf_counter() - fit_started:.1f}s")
    print(f"Estimator classes: {list(model.classes_)}")

    _print_header("Evaluation on KDDTest+")
    test_metrics = evaluate(model, X_test_matrix, y_test)
    y_train_pred = model.predict(X_train_matrix)
    train_accuracy = float(accuracy_score(y_train, y_train_pred))
    train_macro_f1 = float(
        f1_score(y_train, y_train_pred, labels=LABELS, average="macro", zero_division=0)
    )
    print(f"Train accuracy : {train_accuracy:.4f}")
    print(f"Train macro F1 : {train_macro_f1:.4f}")
    print()
    _print_metrics("Test", test_metrics)
    _print_confusion_matrix(test_metrics)

    feature_importance = aggregate_feature_importances(preprocessor, model)
    _print_feature_importance(feature_importance)

    _print_header("Saving artifacts")
    joblib.dump(model, MODEL_PATH)
    preprocessor.save(SCALER_PATH)
    metadata = build_metadata(
        metrics=test_metrics,
        feature_importance=feature_importance,
        train_rows=len(X_train),
        test_rows=len(X_test),
    )
    METADATA_PATH.write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    for path in (MODEL_PATH, SCALER_PATH, METADATA_PATH):
        print(f"  {path.name:<14}{path.stat().st_size / (1024 * 1024):>8.2f} MB  {path}")
    print(f"\nTotal elapsed time: {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
