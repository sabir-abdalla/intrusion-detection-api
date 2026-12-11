"""Feature contract and preprocessing pipeline for the NSL-KDD dataset.

The constants in this module are the single source of truth shared with the
FastAPI backend.  :class:`Preprocessor` wraps a one-hot encoder for the
categorical columns and a standard scaler for the numeric columns, producing a
single dense ``float64`` matrix that can be fed directly to scikit-learn models.

Typical usage::

    from src.preprocess import Preprocessor, load_nsl_kdd

    frame = load_nsl_kdd("data/KDDTrain+.txt")
    pipeline = Preprocessor().fit(frame[FEATURES])
    matrix = pipeline.transform(frame[FEATURES])
    pipeline.save("scaler.pkl")

    restored = Preprocessor.load("scaler.pkl")
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Final, Sequence

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import OneHotEncoder, StandardScaler

#: Ordered model features.  The order is part of the API contract and must not
#: change without updating the backend.
FEATURES: Final[list[str]] = [
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "count",
    "srv_count",
    "serror_rate",
    "dst_host_srv_count",
]

#: Features that are one-hot encoded.
CATEGORICAL_FEATURES: Final[list[str]] = ["protocol_type", "service", "flag"]

#: Features that are standardised.  Derived from ``FEATURES`` so the contract
#: stays consistent automatically.
NUMERIC_FEATURES: Final[list[str]] = [
    feature for feature in FEATURES if feature not in CATEGORICAL_FEATURES
]

#: Target labels in reporting order.
LABELS: Final[list[str]] = ["Normal", "DoS", "Probe", "R2L", "U2R"]

#: Human-readable metadata for every feature, also exposed through ``/metadata``.
FEATURE_SPEC: Final[dict[str, dict[str, Any]]] = {
    "duration": {
        "kind": "numeric",
        "description": "Length of the connection in seconds.",
        "example": 0,
    },
    "protocol_type": {
        "kind": "categorical",
        "description": "Transport protocol of the connection, e.g. tcp, udp, icmp.",
        "example": "tcp",
    },
    "service": {
        "kind": "categorical",
        "description": "Destination service (port) of the connection, e.g. http, private, domain_u.",
        "example": "http",
    },
    "flag": {
        "kind": "categorical",
        "description": "TCP connection status flag summarising the handshake, e.g. SF, S0, REJ.",
        "example": "SF",
    },
    "src_bytes": {
        "kind": "numeric",
        "description": "Number of bytes sent from the source (client) to the destination.",
        "example": 181,
    },
    "dst_bytes": {
        "kind": "numeric",
        "description": "Number of bytes sent from the destination (server) back to the source.",
        "example": 5450,
    },
    "count": {
        "kind": "numeric",
        "description": "Number of connections to the same destination host in the past two seconds.",
        "example": 8,
    },
    "srv_count": {
        "kind": "numeric",
        "description": "Number of connections to the same service in the past two seconds.",
        "example": 8,
    },
    "serror_rate": {
        "kind": "numeric",
        "description": "Fraction of connections to the same host that have SYN errors (0.0-1.0).",
        "example": 0.0,
    },
    "dst_host_srv_count": {
        "kind": "numeric",
        "description": "Number of connections to the same destination host and service in the past 100 connections.",
        "example": 255,
    },
}

#: Standard headerless NSL-KDD column layout: 41 features, class, difficulty.
NSL_KDD_COLUMNS: Final[tuple[str, ...]] = (
    "duration",
    "protocol_type",
    "service",
    "flag",
    "src_bytes",
    "dst_bytes",
    "land",
    "wrong_fragment",
    "urgent",
    "hot",
    "num_failed_logins",
    "logged_in",
    "num_compromised",
    "root_shell",
    "su_attempted",
    "num_root",
    "num_file_creations",
    "num_shells",
    "num_access_files",
    "num_outbound_cmds",
    "is_host_login",
    "is_guest_login",
    "count",
    "srv_count",
    "serror_rate",
    "srv_serror_rate",
    "rerror_rate",
    "srv_rerror_rate",
    "same_srv_rate",
    "diff_srv_rate",
    "srv_diff_host_rate",
    "dst_host_count",
    "dst_host_srv_count",
    "dst_host_same_srv_rate",
    "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate",
    "dst_host_srv_serror_rate",
    "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate",
    "class",
    "difficulty",
)

#: Mapping from raw NSL-KDD attack names to the five coarse-grained labels.
LABEL_MAP: Final[dict[str, str]] = {
    # Normal traffic.
    "normal": "Normal",
    # Denial of service.
    "back": "DoS",
    "land": "DoS",
    "neptune": "DoS",
    "pod": "DoS",
    "smurf": "DoS",
    "teardrop": "DoS",
    "mailbomb": "DoS",
    "apache2": "DoS",
    "processtable": "DoS",
    "udpstorm": "DoS",
    "worm": "DoS",
    # Surveillance / probing.
    "ipsweep": "Probe",
    "nmap": "Probe",
    "portsweep": "Probe",
    "satan": "Probe",
    "mscan": "Probe",
    "saint": "Probe",
    # Remote-to-local.
    "ftp_write": "R2L",
    "guess_passwd": "R2L",
    "imap": "R2L",
    "multihop": "R2L",
    "phf": "R2L",
    "spy": "R2L",
    "warezclient": "R2L",
    "warezmaster": "R2L",
    "sendmail": "R2L",
    "named": "R2L",
    "snmpgetattack": "R2L",
    "snmpguess": "R2L",
    "xlock": "R2L",
    "xsnoop": "R2L",
    "httptunnel": "R2L",
    # User-to-root.
    "buffer_overflow": "U2R",
    "loadmodule": "U2R",
    "perl": "U2R",
    "rootkit": "U2R",
    "ps": "U2R",
    "sqlattack": "U2R",
    "xterm": "U2R",
}


def load_nsl_kdd(path: str | Path) -> pd.DataFrame:
    """Load a headerless NSL-KDD ``.txt`` split into a labelled DataFrame.

    Blank lines are skipped.  The frame keeps all 43 standard columns, so the
    41 raw features plus ``class`` and ``difficulty`` are available.

    Args:
        path: Path to ``KDDTrain+.txt`` or ``KDDTest+.txt``.

    Returns:
        DataFrame with :data:`NSL_KDD_COLUMNS` as columns.

    Raises:
        FileNotFoundError: If ``path`` does not exist.
        ValueError: If the file contains no data rows.
    """
    file_path = Path(path)
    frame = pd.read_csv(
        file_path,
        header=None,
        names=list(NSL_KDD_COLUMNS),
        skip_blank_lines=True,
    )
    if frame.empty:
        raise ValueError(f"No data rows found in NSL-KDD file: {file_path}")
    return frame


def map_label(raw: str) -> str:
    """Map an NSL-KDD attack name to one of :data:`LABELS`.

    Matching is case-insensitive and ignores surrounding whitespace.

    Args:
        raw: Raw class value from the ``class`` column, e.g. ``"neptune"``.

    Returns:
        One of ``"Normal"``, ``"DoS"``, ``"Probe"``, ``"R2L"`` or ``"U2R"``.

    Raises:
        ValueError: If ``raw`` is not a known NSL-KDD class name.
    """
    if not isinstance(raw, str):
        raise ValueError(f"Unknown NSL-KDD class label: {raw!r} (expected a string)")
    label = LABEL_MAP.get(raw.strip().lower())
    if label is None:
        raise ValueError(f"Unknown NSL-KDD class label: {raw!r}")
    return label


class Preprocessor:
    """One-hot encode categorical columns and standardise numeric columns.

    The transformer is deliberately small and picklable with joblib, because the
    backend loads the fitted instance from ``scaler.pkl``.

    Args:
        categorical_features: Column names to one-hot encode.
        numeric_features: Column names to standardise.

    Attributes:
        categorical_features: Categorical feature names in matrix order.
        numeric_features: Numeric feature names in matrix order.
    """

    def __init__(
        self,
        categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
        numeric_features: Sequence[str] = NUMERIC_FEATURES,
    ) -> None:
        self.categorical_features = list(categorical_features)
        self.numeric_features = list(numeric_features)

        if not self.categorical_features and not self.numeric_features:
            raise ValueError("Preprocessor requires at least one feature.")
        overlap = set(self.categorical_features) & set(self.numeric_features)
        if overlap:
            raise ValueError(
                "Features cannot be both categorical and numeric: "
                + ", ".join(sorted(overlap))
            )

        self._encoder = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
        )
        self._scaler = StandardScaler()
        self._is_fitted = False

    @property
    def feature_names(self) -> list[str]:
        """Input feature names, in the order the encoder expects."""
        return [*self.categorical_features, *self.numeric_features]

    def _select_features(self, X: pd.DataFrame) -> pd.DataFrame:
        """Validate ``X`` and return only the configured feature columns."""
        if not isinstance(X, pd.DataFrame):
            raise TypeError(
                "Preprocessor expects a pandas.DataFrame, "
                f"got {type(X).__name__}."
            )
        missing = [name for name in self.feature_names if name not in X.columns]
        if missing:
            raise ValueError(
                "Missing required feature column(s): " + ", ".join(missing)
            )
        return X.loc[:, self.feature_names]

    def fit(self, X: pd.DataFrame) -> "Preprocessor":
        """Fit the encoder and scaler on ``X``.

        Args:
            X: DataFrame containing all configured feature columns.

        Returns:
            ``self``, to allow chaining.

        Raises:
            TypeError: If ``X`` is not a DataFrame.
            ValueError: If any configured feature column is missing.
        """
        frame = self._select_features(X)
        if self.categorical_features:
            self._encoder.fit(frame.loc[:, self.categorical_features])
        if self.numeric_features:
            self._scaler.fit(frame.loc[:, self.numeric_features])
        self._is_fitted = True
        return self

    def transform(self, X: pd.DataFrame) -> np.ndarray:
        """Transform ``X`` into a dense ``float64`` feature matrix.

        Unknown categorical values are ignored (encoded as all zeros for that
        feature), so unseen services or flags never raise at inference time.

        Args:
            X: DataFrame containing all configured feature columns.

        Returns:
            Dense ``numpy.ndarray`` of shape ``(n_samples, n_encoded_features)``.

        Raises:
            RuntimeError: If called before :meth:`fit`.
            TypeError: If ``X`` is not a DataFrame.
            ValueError: If any configured feature column is missing.
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor is not fitted; call fit() first.")
        frame = self._select_features(X)

        blocks: list[np.ndarray] = []
        if self.categorical_features:
            blocks.append(
                np.asarray(
                    self._encoder.transform(frame.loc[:, self.categorical_features]),
                    dtype=np.float64,
                )
            )
        if self.numeric_features:
            blocks.append(
                np.asarray(
                    self._scaler.transform(frame.loc[:, self.numeric_features]),
                    dtype=np.float64,
                )
            )
        if len(blocks) == 1:
            return np.ascontiguousarray(blocks[0], dtype=np.float64)
        return np.hstack(blocks).astype(np.float64, copy=False)

    def fit_transform(self, X: pd.DataFrame) -> np.ndarray:
        """Fit on ``X`` and return the transformed matrix."""
        return self.fit(X).transform(X)

    def get_feature_names_out(self) -> list[str]:
        """Return output column names in matrix order.

        Returns:
            One-hot column names (e.g. ``"service_http"``) followed by the
            numeric feature names.

        Raises:
            RuntimeError: If called before :meth:`fit`.
        """
        if not self._is_fitted:
            raise RuntimeError("Preprocessor is not fitted; call fit() first.")
        names: list[str] = []
        if self.categorical_features:
            names.extend(
                str(name)
                for name in self._encoder.get_feature_names_out(
                    self.categorical_features
                )
            )
        names.extend(self.numeric_features)
        return names

    def save(self, path: str | Path) -> None:
        """Persist the fitted preprocessor to ``path`` with joblib.

        Args:
            path: Destination file, conventionally ``scaler.pkl``.

        Raises:
            RuntimeError: If the preprocessor has not been fitted.
        """
        if not self._is_fitted:
            raise RuntimeError("Cannot save an unfitted Preprocessor.")
        destination = Path(path)
        if destination.parent != Path("."):
            destination.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, destination)

    @classmethod
    def load(cls, path: str | Path) -> "Preprocessor":
        """Load a fitted preprocessor previously written by :meth:`save`."""
        loaded = joblib.load(Path(path))
        if not isinstance(loaded, cls):
            raise TypeError(
                f"Expected a {cls.__name__} in {path}, got {type(loaded).__name__}."
            )
        return loaded
