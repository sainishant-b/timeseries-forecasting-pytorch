"""Pydantic request/response models for the forecast API."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field


class ForecastRequest(BaseModel):
    history: list[float] = Field(
        min_length=1,
        description="Recent observations; must contain at least `input_len` points.",
    )


class ForecastResponse(BaseModel):
    forecast: list[float]
    horizon: int


class HealthResponse(BaseModel):
    status: str
    model_loaded: bool
    version: str


class ModelInfo(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_type: str
    input_len: int
    horizon: int
    best_val_loss: float | None = None
