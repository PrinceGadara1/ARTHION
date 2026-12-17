"""
src/signals/model_store.py

Step 2.3-S9: Versioned persistence for Step 2.3 signal models under
models/signals/<version>/: LightGBM booster (`save_model`), isotonic
calibrators (`calibrators.pkl`), and `metadata.json` (feature cols,
train range, calib range, params, seed).
"""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import pickle
from typing import Any, Mapping, Sequence

import lightgbm as lgb

from config import settings
from src.utils.logger import get_logger

logger = get_logger(__name__)

DEFAULT_SIGNALS_MODELS_DIR = settings.PROJECT_ROOT / "models" / "signals"


def _normalize_date_range(date_range: tuple[Any, Any] | Mapping[str, Any]) -> dict[str, str]:
    if isinstance(date_range, Mapping):
        return {
            "start": str(date_range["start"]),
            "end": str(date_range["end"]),
        }
    start, end = date_range
    return {"start": str(start), "end": str(end)}


def save_signal_bundle(
    version: str,
    model: lgb.LGBMClassifier | lgb.Booster,
    calibrators: Mapping[int, Any],
    *,
    feature_cols: Sequence[str],
    train_date_range: tuple[Any, Any] | Mapping[str, Any],
    calib_date_range: tuple[Any, Any] | Mapping[str, Any],
    params: Mapping[str, Any],
    seed: int = settings.RANDOM_SEED,
    base_dir: Path | str = DEFAULT_SIGNALS_MODELS_DIR,
    calibration_method: str = settings.SIGNAL_CALIBRATION,
    train_priors: Sequence[float] | None = None,
    temperature: float | None = None,
) -> Path:
    """
    Save LightGBM booster (`booster.txt`), `calibrators.pkl`, and `metadata.json`
    under `<base_dir>/<version>/`.
    """
    clean_version = str(version).strip()
    if not clean_version:
        raise ValueError("version must be a non-empty string")

    version_dir = Path(base_dir) / clean_version
    version_dir.mkdir(parents=True, exist_ok=True)

    booster = model.booster_ if hasattr(model, "booster_") else model
    if not isinstance(booster, lgb.Booster):
        raise TypeError(f"Expected LightGBM Booster or LGBMClassifier, got {type(model).__name__}")

    booster.save_model(str(version_dir / "booster.txt"))
    with (version_dir / "calibrators.pkl").open("wb") as fh:
        pickle.dump(dict(calibrators), fh)

    metadata: dict[str, Any] = {
        "version": clean_version,
        "model_name": settings.SIGNAL_MODEL_NAME,
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "feature_cols": list(feature_cols),
        "train_date_range": _normalize_date_range(train_date_range),
        "calib_date_range": _normalize_date_range(calib_date_range),
        "params": dict(params),
        "seed": int(seed),
        "calibration_method": str(calibration_method),
    }
    if train_priors is not None:
        metadata["train_priors"] = [float(p) for p in train_priors]
    if temperature is not None:
        metadata["temperature"] = float(temperature)
    (version_dir / "metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    logger.info("save_signal_bundle: saved version=%s to %s", clean_version, version_dir)
    return version_dir


def list_signal_versions(base_dir: Path | str = DEFAULT_SIGNALS_MODELS_DIR) -> list[str]:
    """Return saved signal model versions sorted chronologically by metadata."""
    root = Path(base_dir)
    if not root.exists():
        return []

    candidates: list[tuple[str, str, str, str]] = []
    for sub in root.iterdir():
        meta_path = sub / "metadata.json"
        booster_path = sub / "booster.txt"
        cal_path = sub / "calibrators.pkl"
        if sub.is_dir() and meta_path.is_file() and booster_path.is_file() and cal_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            candidates.append(
                (
                    str(meta.get("calib_date_range", {}).get("end", "")),
                    str(meta.get("train_date_range", {}).get("end", "")),
                    str(meta.get("saved_at_utc", "")),
                    sub.name,
                )
            )
    candidates.sort()
    return [c[3] for c in candidates]


def load_signal_bundle(
    version: str,
    *,
    base_dir: Path | str = DEFAULT_SIGNALS_MODELS_DIR,
) -> dict[str, Any]:
    """Load LightGBM booster, isotonic calibrators, and metadata for `version`."""
    version_dir = Path(base_dir) / str(version).strip()
    meta_path = version_dir / "metadata.json"
    booster_path = version_dir / "booster.txt"
    cal_path = version_dir / "calibrators.pkl"

    if not meta_path.is_file():
        raise FileNotFoundError(f"Signal model metadata not found: {meta_path}")
    if not booster_path.is_file():
        raise FileNotFoundError(f"LightGBM booster not found: {booster_path}")
    if not cal_path.is_file():
        raise FileNotFoundError(f"Calibrators not found: {cal_path}")

    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    booster = lgb.Booster(model_file=str(booster_path))
    with cal_path.open("rb") as fh:
        calibrators = pickle.load(fh)

    return {
        "booster": booster,
        "calibrators": calibrators,
        "metadata": metadata,
        "path": version_dir,
    }


def load_latest_signal_bundle(
    *,
    base_dir: Path | str = DEFAULT_SIGNALS_MODELS_DIR,
) -> dict[str, Any] | None:
    """Load the latest saved signal model bundle, or return None if none exist."""
    versions = list_signal_versions(base_dir=base_dir)
    if not versions:
        return None
    latest = versions[-1]
    logger.info("load_latest_signal_bundle: loading version=%s", latest)
    return load_signal_bundle(latest, base_dir=base_dir)
