"""Training smoke tests and inference round-trip."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from forecast.forecast import forecast
from forecast.train import train


def test_training_produces_checkpoint(tiny_settings):
    _model, history, bundle = train(tiny_settings, epochs=2, use_tensorboard=False, verbose=False)
    assert len(history["train_loss"]) >= 1
    assert all(np.isfinite(history["train_loss"]))
    assert all(np.isfinite(history["val_loss"]))

    ckpt = tiny_settings.path(
        f"{tiny_settings.train.checkpoint_dir}/{tiny_settings.train.checkpoint_name}"
    )
    assert Path(ckpt).exists()
    for key in ("state_dict", "model_type", "input_len", "horizon", "scaler_mean", "scaler_std"):
        assert key in bundle


def test_training_reduces_loss(tiny_settings):
    _model, history, _bundle = train(tiny_settings, epochs=6, use_tensorboard=False, verbose=False)
    assert history["train_loss"][-1] < history["train_loss"][0]


def test_forecast_from_bundle(tiny_settings, trained_bundle):
    history = list(np.linspace(0.0, 1.0, tiny_settings.window.input_len))
    preds = forecast(history, bundle=trained_bundle)
    assert len(preds) == tiny_settings.window.horizon
    assert all(isinstance(p, float) for p in preds)


def test_forecast_requires_enough_history(trained_bundle):
    with pytest.raises(ValueError, match="at least"):
        forecast([0.1, 0.2], bundle=trained_bundle)
