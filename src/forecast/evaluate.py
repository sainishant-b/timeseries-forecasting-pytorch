"""Evaluate the trained model against naive and seasonal-naive baselines.

Metrics are computed in real (inverse-scaled) units so they're interpretable.
A forecast-vs-actual plot for the first test window is written to ``reports/``.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from forecast.config import Settings, get_settings
from forecast.data.dataset import build_dataloaders
from forecast.forecast import build_model_from_bundle, load_bundle
from forecast.metrics import all_metrics


def naive_forecast(window: np.ndarray, horizon: int) -> np.ndarray:
    """Persistence baseline: repeat the last observed value."""
    return np.repeat(window[-1], horizon).astype(np.float32)


def seasonal_naive_forecast(window: np.ndarray, horizon: int, season: int) -> np.ndarray:
    """Seasonal-naive baseline: repeat the last full season, tiled to the horizon."""
    if season <= 0 or len(window) < season:
        return naive_forecast(window, horizon)
    last_season = window[-season:]
    reps = int(np.ceil(horizon / season))
    return np.tile(last_season, reps)[:horizon].astype(np.float32)


def evaluate(
    settings: Settings | None = None, bundle: dict | None = None
) -> tuple[dict, Path | None]:
    settings = settings or get_settings()
    bundle = bundle or load_bundle()
    model = build_model_from_bundle(bundle)

    _, _, test_loader, splits = build_dataloaders(settings)
    scaler = splits.scaler
    season = settings.data.freq_daily
    horizon = settings.window.horizon

    model_p, actual_p, naive_p, seasonal_p = [], [], [], []
    first_example = None

    for x, y in test_loader:
        with torch.no_grad():
            pred_scaled = model(x).numpy()
        y_scaled = y.numpy()
        windows_scaled = x.numpy()[:, :, 0]
        for i in range(windows_scaled.shape[0]):
            window_real = scaler.inverse_transform(windows_scaled[i])
            pred_real = scaler.inverse_transform(pred_scaled[i])
            actual_real = scaler.inverse_transform(y_scaled[i])
            model_p.append(pred_real)
            actual_p.append(actual_real)
            naive_p.append(naive_forecast(window_real, horizon))
            seasonal_p.append(seasonal_naive_forecast(window_real, horizon, season))
            if first_example is None:
                first_example = (window_real, actual_real, pred_real)

    actual_arr = np.asarray(actual_p)
    results = {
        "model": all_metrics(actual_arr, np.asarray(model_p)),
        "naive": all_metrics(actual_arr, np.asarray(naive_p)),
        "seasonal_naive": all_metrics(actual_arr, np.asarray(seasonal_p)),
        "n_test_windows": int(actual_arr.shape[0]),
    }
    plot_path = _plot_example(first_example, settings)
    return results, plot_path


def _plot_example(example, settings: Settings) -> Path | None:
    if example is None:
        return None
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    window, actual, pred = example
    L, H = len(window), len(actual)
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.plot(range(L), window, label="history", color="#555555", lw=1)
    ax.plot(range(L, L + H), actual, label="actual", color="#1f77b4", marker="o", ms=3)
    ax.plot(range(L, L + H), pred, label="forecast", color="#d62728", marker="x", ms=4)
    ax.axvline(L - 0.5, color="gray", ls="--", lw=0.8)
    ax.set_title("Forecast vs actual (first test window)")
    ax.set_xlabel("time step")
    ax.set_ylabel("value")
    ax.legend()
    fig.tight_layout()

    report_dir = settings.path(settings.eval.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / settings.eval.plot_name
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate model vs baselines.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    settings = get_settings(args.config)

    results, plot_path = evaluate(settings)
    print(json.dumps(results, indent=2))
    print(f"Forecast plot -> {plot_path}")

    model_mae = results["model"]["mae"]
    best_baseline = min(results["naive"]["mae"], results["seasonal_naive"]["mae"])
    verdict = (
        "model beats baselines"
        if model_mae < best_baseline
        else "baseline competitive - train longer"
    )
    print(f"MAE: model={model_mae}  best_baseline={best_baseline}  => {verdict}")


if __name__ == "__main__":
    main()
