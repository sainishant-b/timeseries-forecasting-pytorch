"""Tests for model forward shapes and the factory."""

from __future__ import annotations

import pytest
import torch

from forecast.config import ModelConfig, Settings, WindowConfig
from forecast.models import LSTMForecaster, TransformerForecaster, build_model


def test_lstm_forward_shape():
    model = LSTMForecaster(input_size=1, hidden_size=16, num_layers=1, horizon=12)
    x = torch.randn(8, 48, 1)
    assert tuple(model(x).shape) == (8, 12)


def test_transformer_forward_shape():
    model = TransformerForecaster(input_size=1, d_model=16, nhead=2, num_layers=1, horizon=12)
    x = torch.randn(8, 48, 1)
    assert tuple(model(x).shape) == (8, 12)


def test_build_model_factory_lstm_and_transformer():
    base = Settings(window=WindowConfig(input_len=48, horizon=12))
    lstm = build_model(base.model_copy(update={"model": ModelConfig(type="lstm")}))
    tr = build_model(base.model_copy(update={"model": ModelConfig(type="transformer")}))
    assert isinstance(lstm, LSTMForecaster)
    assert isinstance(tr, TransformerForecaster)


def test_build_model_rejects_unknown_type():
    base = Settings(model=ModelConfig(type="banana"))
    with pytest.raises(ValueError, match="Unknown model type"):
        build_model(base)
