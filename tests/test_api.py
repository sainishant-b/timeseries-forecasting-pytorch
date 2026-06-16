"""Integration tests for the forecast API (model injected via monkeypatch)."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def client(trained_bundle, monkeypatch):
    from forecast.api import main as api_main

    # Serve the tiny in-memory bundle instead of reading a checkpoint from disk.
    monkeypatch.setattr(api_main, "load_bundle", lambda *a, **k: trained_bundle)
    with TestClient(api_main.app) as test_client:
        yield test_client


def test_root(client):
    assert client.get("/").status_code == 200


def test_health_reports_model_loaded(client):
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["model_loaded"] is True


def test_model_info(client):
    body = client.get("/model/info").json()
    assert body["model_type"] == "lstm"
    assert body["input_len"] == 48
    assert body["horizon"] == 12


def test_forecast_returns_horizon(client):
    history = list(np.linspace(0.0, 1.0, 48))
    resp = client.post("/forecast", json={"history": history})
    assert resp.status_code == 200
    body = resp.json()
    assert len(body["forecast"]) == 12
    assert body["horizon"] == 12


def test_forecast_short_history_rejected(client):
    resp = client.post("/forecast", json={"history": [0.1, 0.2]})
    assert resp.status_code == 422


def test_forecast_empty_history_rejected(client):
    resp = client.post("/forecast", json={"history": []})
    assert resp.status_code == 422
