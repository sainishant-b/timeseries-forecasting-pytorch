"""Inference: rebuild a model from a checkpoint bundle and forecast forward."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from forecast.config import ModelConfig, get_settings
from forecast.models import build_model


class CheckpointNotFoundError(FileNotFoundError):
    """Raised when no trained checkpoint exists."""


def checkpoint_path(settings=None, path: str | None = None) -> Path:
    settings = settings or get_settings()
    rel = path or f"{settings.train.checkpoint_dir}/{settings.train.checkpoint_name}"
    return settings.path(rel)


def load_bundle(path: str | None = None) -> dict:
    """Load a checkpoint bundle (weights + architecture + scaler params)."""
    import torch

    p = checkpoint_path(get_settings(), path)
    if not Path(p).exists():
        raise CheckpointNotFoundError(
            f"No checkpoint at {p}. Train one first: `python -m forecast.train`."
        )
    return torch.load(p, map_location="cpu", weights_only=False)


def build_model_from_bundle(bundle: dict):
    """Reconstruct a model matching the checkpoint's architecture, with weights."""
    # model_copy avoids mutating the cached Settings singleton.
    spec = get_settings().model_copy(update={"model": ModelConfig(**bundle["model_config"])})
    model = build_model(spec, horizon=bundle["horizon"])
    model.load_state_dict(bundle["state_dict"])
    model.eval()
    return model


def forecast(
    history: list[float], bundle: dict | None = None, path: str | None = None
) -> list[float]:
    """Forecast the next ``horizon`` steps from a list of recent observations."""
    import torch

    bundle = bundle or load_bundle(path)
    input_len = bundle["input_len"]
    mean, std = bundle["scaler_mean"], bundle["scaler_std"]

    hist = np.asarray(history, dtype=np.float32)
    if hist.ndim != 1:
        raise ValueError("history must be a 1-D sequence of numbers")
    if len(hist) < input_len:
        raise ValueError(f"history needs at least {input_len} points, got {len(hist)}")

    window = hist[-input_len:]
    scaled = (window - mean) / std
    x = torch.from_numpy(scaled[None, :, None].astype(np.float32))

    model = build_model_from_bundle(bundle)
    with torch.no_grad():
        pred_scaled = model(x).numpy().ravel()
    return (pred_scaled * std + mean).astype(float).tolist()
