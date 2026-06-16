"""FastAPI application serving multi-step forecasts.

Endpoints:
    GET  /            service metadata
    GET  /health      liveness + model-loaded flag
    GET  /model/info  architecture + window sizes
    POST /forecast    forecast the next `horizon` steps from a history window
"""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from forecast import __version__
from forecast.api.schemas import ForecastRequest, ForecastResponse, HealthResponse, ModelInfo
from forecast.forecast import CheckpointNotFoundError, forecast, load_bundle

_state: dict = {"bundle": None}


def _try_load() -> None:
    try:
        _state["bundle"] = load_bundle()
    except CheckpointNotFoundError:
        _state["bundle"] = None


@asynccontextmanager
async def lifespan(app: FastAPI):
    _try_load()
    yield
    _state["bundle"] = None


app = FastAPI(title="Time-Series Forecast API", version=__version__, lifespan=lifespan)


def _require_bundle() -> dict:
    if _state["bundle"] is None:
        _try_load()
    if _state["bundle"] is None:
        raise HTTPException(
            status_code=503,
            detail="Model not trained. Run `python -m forecast.train` first.",
        )
    return _state["bundle"]


@app.get("/")
def root() -> dict:
    return {"service": "Time-Series Forecast API", "version": __version__, "docs": "/docs"}


@app.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok", model_loaded=_state["bundle"] is not None, version=__version__
    )


@app.get("/model/info", response_model=ModelInfo)
def model_info() -> ModelInfo:
    bundle = _require_bundle()
    return ModelInfo(
        model_type=bundle["model_type"],
        input_len=bundle["input_len"],
        horizon=bundle["horizon"],
        best_val_loss=bundle.get("best_val_loss"),
    )


@app.post("/forecast", response_model=ForecastResponse)
def do_forecast(request: ForecastRequest) -> ForecastResponse:
    bundle = _require_bundle()
    try:
        preds = forecast(request.history, bundle=bundle)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return ForecastResponse(forecast=preds, horizon=bundle["horizon"])
