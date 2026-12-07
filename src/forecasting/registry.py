"""
src/forecasting/registry.py

Step 2.2-S10: Local model registry storing versioned XGBoost / PriceLSTM
artifacts and scaler state under models/<name>/<version>/ alongside
metadata.json (feature list, train date range, seed, headline metrics).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any, Sequence

import torch
from xgboost import XGBClassifier, XGBRegressor

from config import settings
from src.forecasting.lstm_data import PerStockScaler
from src.forecasting.lstm_model import PriceLSTM
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_MODELS_DIR = settings.PROJECT_ROOT / "models"


def _normalize_date_range(train_date_range: tuple[Any, Any] | dict[str, Any]) -> dict[str, str]:
    if isinstance(train_date_range, dict):
        return {
            "start": str(train_date_range["start"]),
            "end": str(train_date_range["end"]),
        }
    start, end = train_date_range
    return {"start": str(start), "end": str(end)}


def save_model(
    name: str,
    version: str,
    artifact: Any,
    *,
    feature_cols: Sequence[str],
    train_date_range: tuple[Any, Any] | dict[str, Any],
    seed: int = settings.RANDOM_SEED,
    headline_metrics: dict[str, Any] | None = None,
    scaler: PerStockScaler | None = None,
    extra: dict[str, Any] | None = None,
    base_dir: Path = DEFAULT_MODELS_DIR,
) -> Path:
    """
    Save *artifact* and metadata.json under <base_dir>/<name>/<version>/.
    Supports XGBoost pairs {"clf": XGBClassifier, "reg": XGBRegressor},
    PriceLSTM (torch.nn.Module + optional PerStockScaler), and generic objects.
    """
    clean_name = str(name).strip()
    clean_version = str(version).strip()
    if not clean_name or not clean_version:
        raise ValueError("Model name and version must be non-empty strings")

    version_dir = Path(base_dir) / clean_name / clean_version
    version_dir.mkdir(parents=True, exist_ok=True)

    if isinstance(artifact, dict) and "clf" in artifact and "reg" in artifact:
        artifact_format = "xgb_pair"
        artifact["clf"].save_model(version_dir / "clf.json")
        artifact["reg"].save_model(version_dir / "reg.json")
    elif isinstance(artifact, torch.nn.Module):
        artifact_format = "pytorch_lstm"
        payload = {
            "state_dict": artifact.state_dict(),
            "init_kwargs": {
                "input_size": getattr(artifact, "input_size", len(feature_cols)),
                "hidden_size": getattr(artifact, "hidden_size", 64),
                "num_layers": getattr(artifact, "num_layers", 2),
                "dropout": getattr(artifact, "dropout_p", 0.2),
            },
        }
        torch.save(payload, version_dir / "model.pt")
    else:
        artifact_format = "pickle"
        with (version_dir / "artifact.pkl").open("wb") as fh:
            pickle.dump(artifact, fh)

    has_scaler = scaler is not None
    if scaler is not None:
        scaler.save(version_dir / "scaler.json")

    metadata = {
        "model_name": clean_name,
        "version": clean_version,
        "artifact_format": artifact_format,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": list(feature_cols),
        "train_date_range": _normalize_date_range(train_date_range),
        "seed": int(seed),
        "headline_metrics": headline_metrics or {},
        "has_scaler": has_scaler,
        "extra": extra or {},
    }
    (version_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str),
        encoding="utf-8",
    )

    logger.info(
        "Saved model %s version=%s (%s) to %s",
        clean_name,
        clean_version,
        artifact_format,
        version_dir,
    )
    return version_dir


def list_versions(
    name: str,
    *,
    base_dir: Path = DEFAULT_MODELS_DIR,
) -> list[str]:
    """Return all saved versions for *name* ordered chronologically by metadata."""
    model_root = Path(base_dir) / str(name).strip()
    if not model_root.exists():
        return []

    candidates: list[tuple[str, str, str]] = []
    for sub in model_root.iterdir():
        meta_path = sub / "metadata.json"
        if sub.is_dir() and meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            candidates.append(
                (
                    str(meta.get("saved_at_utc", "")),
                    str(meta.get("train_date_range", {}).get("end", "")),
                    sub.name,
                )
            )
    candidates.sort()
    return [c[2] for c in candidates]


def load_model(
    name: str,
    version: str,
    *,
    base_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Load saved artifact, optional PerStockScaler, and metadata for *name*/*version*."""
    version_dir = Path(base_dir) / str(name).strip() / str(version).strip()
    meta_path = version_dir / "metadata.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Model metadata not found at {meta_path}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    fmt = metadata["artifact_format"]

    if fmt == "xgb_pair":
        clf = XGBClassifier()
        clf.load_model(version_dir / "clf.json")
        reg = XGBRegressor()
        reg.load_model(version_dir / "reg.json")
        artifact: Any = {"clf": clf, "reg": reg}
    elif fmt == "pytorch_lstm":
        payload = torch.load(version_dir / "model.pt", map_location="cpu", weights_only=False)
        model = PriceLSTM(**payload["init_kwargs"])
        model.load_state_dict(payload["state_dict"])
        model.eval()
        artifact = model
    elif fmt == "pickle":
        with (version_dir / "artifact.pkl").open("rb") as fh:
            artifact = pickle.load(fh)
    else:
        raise ValueError(f"Unsupported artifact_format in {meta_path}: {fmt!r}")

    scaler: PerStockScaler | None = None
    scaler_path = version_dir / "scaler.json"
    if scaler_path.exists():
        scaler = PerStockScaler.load(scaler_path)

    return {
        "artifact": artifact,
        "scaler": scaler,
        "metadata": metadata,
        "path": version_dir,
    }


def load_latest(
    name: str,
    *,
    base_dir: Path = DEFAULT_MODELS_DIR,
) -> dict[str, Any]:
    """Load the most recently saved version of *name*."""
    versions = list_versions(name, base_dir=base_dir)
    if not versions:
        raise FileNotFoundError(
            f"No saved versions found for model {name!r} under {Path(base_dir) / name}"
        )
    latest_version = versions[-1]
    logger.info("Loading latest %s version=%s", name, latest_version)
    return load_model(name, latest_version, base_dir=base_dir)
