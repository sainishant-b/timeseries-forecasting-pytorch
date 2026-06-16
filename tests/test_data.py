"""Tests for series generation, splitting, and windowing."""

from __future__ import annotations

import numpy as np

from forecast.data.dataset import WindowDataset, split_series
from forecast.data.generate import generate_series


def test_generate_is_reproducible():
    a = generate_series(500, seed=1)
    b = generate_series(500, seed=1)
    np.testing.assert_array_equal(a, b)


def test_generate_length_and_dtype():
    s = generate_series(300, seed=2)
    assert s.shape == (300,)
    assert s.dtype == np.float32


def test_split_uses_train_scaler_without_leakage(tiny_settings):
    series = generate_series(600, seed=0)
    splits = split_series(series, tiny_settings)
    # scaled train segment has ~zero mean / unit std by construction
    assert abs(float(splits.train.mean())) < 1e-5
    assert abs(float(splits.train.std()) - 1.0) < 1e-3
    # sizes follow the configured fractions
    assert len(splits.train) == int(600 * tiny_settings.split.train)
    assert len(splits.val) == int(600 * tiny_settings.split.val)


def test_window_dataset_shapes_and_values():
    series = np.arange(100, dtype=np.float32)
    ds = WindowDataset(series, input_len=10, horizon=4)
    assert len(ds) == 100 - 10 - 4 + 1
    x, y = ds[0]
    assert tuple(x.shape) == (10, 1)
    assert tuple(y.shape) == (4,)
    # window 0 = series[0:10], target = series[10:14]
    np.testing.assert_array_equal(x.numpy().ravel(), series[0:10])
    np.testing.assert_array_equal(y.numpy(), series[10:14])


def test_window_dataset_empty_when_series_too_short():
    ds = WindowDataset(np.arange(5, dtype=np.float32), input_len=10, horizon=4)
    assert len(ds) == 0
