"""Shared fixtures. A tiny config keeps the whole suite fast on CPU."""

from __future__ import annotations

import pytest

from forecast.config import (
    DataConfig,
    EvalConfig,
    ModelConfig,
    Settings,
    SplitConfig,
    TrainConfig,
    WindowConfig,
)


@pytest.fixture(scope="session")
def tiny_settings(tmp_path_factory) -> Settings:
    """A small, isolated configuration (absolute tmp paths => no repo writes)."""
    tmp = tmp_path_factory.mktemp("tsf")
    return Settings(
        seed=0,
        device="cpu",
        data=DataConfig(n_points=600, noise_std=0.3, series_path=str(tmp / "series.npy")),
        window=WindowConfig(input_len=48, horizon=12),
        split=SplitConfig(train=0.7, val=0.15),
        model=ModelConfig(type="lstm", hidden_size=16, num_layers=1, dropout=0.0),
        train=TrainConfig(
            epochs=2,
            batch_size=32,
            patience=5,
            num_workers=0,
            checkpoint_dir=str(tmp / "checkpoints"),
            tensorboard_dir=str(tmp / "runs"),
        ),
        eval=EvalConfig(report_dir=str(tmp / "reports")),
    )


@pytest.fixture(scope="session")
def trained_bundle(tiny_settings) -> dict:
    """Train a tiny model once and return its checkpoint bundle."""
    from forecast.train import train

    _model, _history, bundle = train(tiny_settings, epochs=2, use_tensorboard=False, verbose=False)
    return bundle
