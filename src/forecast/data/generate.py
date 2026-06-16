"""Synthetic multi-seasonal time series generator (no download / no key).

The series combines a linear trend, a daily cycle, a weekly cycle, and Gaussian
noise — a compact stand-in for hourly demand/energy data that is non-trivial to
forecast yet fully reproducible.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from forecast.config import Settings, get_settings


def generate_series(
    n_points: int,
    freq_daily: int = 24,
    freq_weekly: int = 168,
    trend_slope: float = 0.0015,
    noise_std: float = 0.6,
    seed: int = 42,
) -> np.ndarray:
    """Generate a 1-D float32 series of length ``n_points``."""
    rng = np.random.default_rng(seed)
    t = np.arange(n_points, dtype=np.float64)

    trend = trend_slope * t
    daily = 2.0 * np.sin(2 * np.pi * t / freq_daily) + 0.5 * np.cos(4 * np.pi * t / freq_daily)
    weekly = 3.0 * np.sin(2 * np.pi * t / freq_weekly)
    noise = rng.normal(0.0, noise_std, size=n_points)

    series = 10.0 + trend + daily + weekly + noise
    return series.astype(np.float32)


def write_series(settings: Settings | None = None) -> Path:
    settings = settings or get_settings()
    series = generate_series(
        n_points=settings.data.n_points,
        freq_daily=settings.data.freq_daily,
        freq_weekly=settings.data.freq_weekly,
        trend_slope=settings.data.trend_slope,
        noise_std=settings.data.noise_std,
        seed=settings.seed,
    )
    out = settings.path(settings.data.series_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, series)
    return out


def load_series(settings: Settings | None = None) -> np.ndarray:
    """Load the series, generating it first if missing."""
    settings = settings or get_settings()
    path = settings.path(settings.data.series_path)
    if not path.exists():
        write_series(settings)
    return np.load(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate the synthetic time series.")
    parser.add_argument("--config", default=None)
    args = parser.parse_args()
    settings = get_settings(args.config)
    path = write_series(settings)
    series = np.load(path)
    print(
        f"Wrote series of length {len(series):,} -> {path} "
        f"(mean={series.mean():.2f}, std={series.std():.2f})"
    )


if __name__ == "__main__":
    main()
