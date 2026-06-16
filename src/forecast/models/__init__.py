"""Model factory."""

from __future__ import annotations

from forecast.config import Settings
from forecast.models.lstm import LSTMForecaster
from forecast.models.transformer import TransformerForecaster


def build_model(settings: Settings, horizon: int | None = None):
    """Construct a forecasting model from config (``lstm`` or ``transformer``)."""
    horizon = horizon or settings.window.horizon
    mc = settings.model
    if mc.type == "lstm":
        return LSTMForecaster(
            input_size=1,
            hidden_size=mc.hidden_size,
            num_layers=mc.num_layers,
            dropout=mc.dropout,
            horizon=horizon,
        )
    if mc.type == "transformer":
        return TransformerForecaster(
            input_size=1,
            d_model=mc.d_model,
            nhead=mc.nhead,
            num_layers=mc.num_layers,
            dim_feedforward=mc.dim_feedforward,
            dropout=mc.dropout,
            horizon=horizon,
        )
    raise ValueError(f"Unknown model type: {mc.type!r} (expected 'lstm' or 'transformer')")


__all__ = ["build_model", "LSTMForecaster", "TransformerForecaster"]
