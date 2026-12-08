"""Shared data loading, feature engineering and model code for the AI SDN Dashboard.

Used by ``train_rf_model.py``, ``dashboard.py`` and ``visualize_predictions.py`` so
all three read the same files, build the same features and agree on which rows
are held out for evaluation.
"""

from __future__ import annotations

import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score

REPO_DIR = Path(__file__).resolve().parent
DEFAULT_DATA_DIR = REPO_DIR / "Analysis" / "CSV"
DEFAULT_MODEL_PATH = REPO_DIR / "models" / "rf_model.joblib"

# File names tried, in order, for each class of capture.
BENIGN_FILES = ("benign_sample.csv", "benign.csv")
MALICIOUS_FILES = ("malicious_sample.csv", "malicious.csv")

# Wireshark/tshark CSV export headers -> names used throughout the project.
COLUMN_MAP = {
    "Timestamp": "timestamp",
    "Epoch": "epoch",
    "Src": "src_ip",
    "Dst": "dst_ip",
    "SrcPort": "src_port",
    "DstPort": "dst_port",
    "Proto": "protocol",
    "Length": "packet_size",
    "Info": "info",
}
REQUIRED_COLUMNS = ("timestamp", "src_ip", "dst_ip", "protocol", "packet_size")

LABELS = ("Benign", "Malicious")

# Features deliberately exclude absolute time and IP addresses. In the lab
# captures, benign and attack traffic were recorded at different times between
# the same hosts, so those fields identify the capture file rather than the
# behaviour and let a model score ~100% without learning anything useful.
# Raw source/destination ports are left out too: in a SYN flood the ephemeral
# port increments with every packet, so it acts as a clock. ``service_port`` (the
# lower of the two ports, e.g. 80 for HTTP in either direction) keeps the
# useful part.
FEATURES = ("protocol_code", "packet_size", "service_port", "iat", "pkts_last_1s")

TEST_FRACTION = 0.3
ALERT_THRESHOLD = 0.5


# ----------------------------------------------------------------------------
# Loading
# ----------------------------------------------------------------------------
def resolve_data_dir(data_dir: str | os.PathLike | None = None) -> Path:
    """Return the data directory from the argument, $SDN_DATA_DIR or the repo default.

    Folder names are matched case-insensitively so ``analysis/csv`` and
    ``Analysis/CSV`` both work on case-sensitive file systems.
    """
    raw = data_dir or os.environ.get("SDN_DATA_DIR") or DEFAULT_DATA_DIR
    path = Path(raw).expanduser()
    if path.is_dir():
        return path
    # Walk the path segment by segment, matching each one case-insensitively.
    current = Path(path.anchor) if path.is_absolute() else Path.cwd()
    for part in path.parts[1:] if path.is_absolute() else path.parts:
        match = current / part
        if not match.exists() and current.is_dir():
            match = next((c for c in current.iterdir() if c.name.lower() == part.lower()), match)
        current = match
    if current.is_dir():
        return current
    raise FileNotFoundError(f"Data directory not found: {path}")


def _find_file(data_dir: Path, candidates: tuple[str, ...]) -> Path:
    lower = {p.name.lower(): p for p in data_dir.iterdir() if p.is_file()}
    for name in candidates:
        if name.lower() in lower:
            return lower[name.lower()]
    raise FileNotFoundError(f"None of {', '.join(candidates)} found in {data_dir}")


def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename capture columns to the project's names and coerce their types."""
    df = df.rename(columns={k: v for k, v in COLUMN_MAP.items() if k in df.columns})
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"CSV is missing required column(s): {', '.join(missing)}")
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    df["packet_size"] = pd.to_numeric(df["packet_size"], errors="coerce").fillna(0)
    for col in ("src_port", "dst_port"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else np.nan
    for col in ("src_ip", "dst_ip", "protocol"):
        df[col] = df[col].astype(str)
    return df


def load_dataset(data_dir=None, nrows: int | None = None) -> pd.DataFrame:
    """Load the benign and malicious captures into one labelled DataFrame."""
    data_dir = resolve_data_dir(data_dir)
    frames = []
    for label, candidates in zip(LABELS, (BENIGN_FILES, MALICIOUS_FILES)):
        path = _find_file(data_dir, candidates)
        part = normalize_columns(pd.read_csv(path, nrows=nrows, low_memory=False))
        part["label"] = label
        part["source_file"] = path.name
        frames.append(part)
    df = pd.concat(frames, ignore_index=True)
    return add_features(df)


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------
def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add per-packet traffic-rate features.

    ``iat`` is the gap in seconds since the previous packet from the same source
    (capped at 1 s) and ``pkts_last_1s`` counts packets from that source in the
    preceding second. Both are computed within each capture file so separate
    recordings never bleed into each other.
    """
    df = df.sort_values(["source_file", "timestamp"], kind="stable").reset_index(drop=True)
    keys = [df["source_file"], df["src_ip"]]
    df["iat"] = df.groupby(keys)["timestamp"].diff().dt.total_seconds().clip(0, 1).fillna(1.0)

    ones = pd.Series(1.0, index=pd.DatetimeIndex(df["timestamp"]))
    counts = np.empty(len(df))
    for _, idx in df.groupby(keys).indices.items():
        counts[idx] = ones.iloc[idx].rolling("1s").sum().to_numpy()
    df["pkts_last_1s"] = counts
    return df


def feature_matrix(df: pd.DataFrame, protocols: list[str]) -> pd.DataFrame:
    """Build the model input; protocols unseen in training map to -1."""
    codes = {p: i for i, p in enumerate(protocols)}
    X = pd.DataFrame(
        {
            "protocol_code": df["protocol"].map(codes).fillna(-1),
            "packet_size": df["packet_size"],
            "service_port": df[["src_port", "dst_port"]].min(axis=1).fillna(-1),
            "iat": df["iat"],
            "pkts_last_1s": df["pkts_last_1s"],
        },
        index=df.index,
    )
    return X[list(FEATURES)].astype(float)


def is_test_row(df: pd.DataFrame, fraction: float = TEST_FRACTION) -> np.ndarray:
    """Hold out the last ``fraction`` of each capture, in time order.

    A random row split would put neighbouring packets of the same burst in both
    train and test and overstate accuracy. Holding out the end of each capture
    asks the model to score traffic it has not seen yet, and it is
    deterministic, so the training script and the dashboard agree on it.
    """
    position = df.groupby("source_file")["timestamp"].rank(method="first", pct=True)
    return (position > 1 - fraction).to_numpy()


FLOOD_PPS = 1000  # packets/s from one source above which traffic looks like a flood


def data_quality_warnings(df: pd.DataFrame, flood_pps: int = FLOOD_PPS, max_share: float = 0.05) -> list[str]:
    """Flag labelled data that is likely to mislead the model.

    The main check: benign rows sent at flood rates usually mean the attack was
    still running while the benign capture was recorded.
    """
    warnings = []
    benign = df[df["label"] == "Benign"]
    if len(benign):
        flood = benign[benign["pkts_last_1s"] > flood_pps]
        share = len(flood) / len(benign)
        if share > max_share:
            start = flood["timestamp"].min()
            warnings.append(
                f"{share:.0%} of 'Benign' packets ({len(flood):,} of {len(benign):,}) arrive at more than "
                f"{flood_pps:,} packets/s from one source, starting {start:%Y-%m-%d %H:%M:%S}. "
                "The benign capture probably overlaps the attack; recapture benign traffic with the attack "
                "stopped, or trim it before that time."
            )
    for label in LABELS:
        if not (df["label"] == label).any():
            warnings.append(f"No '{label}' rows were loaded.")
    return warnings


# ----------------------------------------------------------------------------
# Model
# ----------------------------------------------------------------------------
def train_model(df: pd.DataFrame, n_estimators: int = 100, random_state: int = 42) -> dict:
    """Train on the non-test rows and return a bundle with held-out metrics."""
    test = is_test_row(df)
    protocols = sorted(df.loc[~test, "protocol"].unique())
    X = feature_matrix(df, protocols)
    y = (df["label"] == "Malicious").astype(int)

    model = RandomForestClassifier(
        n_estimators=n_estimators, n_jobs=-1, random_state=random_state, class_weight="balanced"
    )
    model.fit(X[~test], y[~test])

    y_pred = model.predict(X[test])
    metrics = {
        "n_train": int((~test).sum()),
        "n_test": int(test.sum()),
        "accuracy": accuracy_score(y[test], y_pred),
        "precision": precision_score(y[test], y_pred, zero_division=0),
        "recall": recall_score(y[test], y_pred, zero_division=0),
        "f1": f1_score(y[test], y_pred, zero_division=0),
        "confusion_matrix": confusion_matrix(y[test], y_pred, labels=[0, 1]).tolist(),
        "feature_importance": dict(zip(FEATURES, model.feature_importances_.round(4).tolist())),
    }
    return {"model": model, "protocols": protocols, "features": list(FEATURES), "metrics": metrics}


def predict(bundle: dict, df: pd.DataFrame, threshold: float = ALERT_THRESHOLD) -> pd.DataFrame:
    """Return a copy of ``df`` with predictions, probabilities, alerts and split."""
    out = df.copy()
    X = feature_matrix(out, bundle["protocols"])
    proba = bundle["model"].predict_proba(X)
    classes = list(bundle["model"].classes_)
    out["prob_malicious"] = proba[:, classes.index(1)] if 1 in classes else 0.0
    out["predicted"] = np.where(out["prob_malicious"] > threshold, "Malicious", "Benign")
    out["alert"] = np.where(out["prob_malicious"] > threshold, "⚠️ Suspicious", "✅ Safe")
    out["split"] = np.where(is_test_row(out), "test", "train")
    return out


def save_bundle(bundle: dict, path=DEFAULT_MODEL_PATH) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_bundle(path=DEFAULT_MODEL_PATH) -> dict | None:
    """Load a saved bundle, or return None if it is missing or from an older format."""
    path = Path(path)
    if not path.exists():
        return None
    try:
        bundle = joblib.load(path)
    except Exception:
        return None
    if not isinstance(bundle, dict) or bundle.get("features") != list(FEATURES):
        return None
    return bundle
