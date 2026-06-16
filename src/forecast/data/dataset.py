"""Windowed datasets, temporal split, and scaling.

The series is split *temporally* (no shuffling) into train/val/test. The scaler
is fit on the training segment only and applied to all segments, so there is no
information leakage from the future into the past. Windows are built within each
segment independently.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from forecast.config import Settings, get_settings
from forecast.data.generate import load_series


class StandardScaler1D:
    """Minimal 1-D standard scaler whose params are easy to serialize."""

    def __init__(self, mean: float = 0.0, std: float = 1.0):
        self.mean = float(mean)
        self.std = float(std)

    def fit(self, x: np.ndarray) -> StandardScaler1D:
        self.mean = float(np.mean(x))
        self.std = float(np.std(x)) or 1.0
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        return (np.asarray(x, dtype=np.float32) - self.mean) / self.std

    def inverse_transform(self, x: np.ndarray) -> np.ndarray:
        return np.asarray(x, dtype=np.float32) * self.std + self.mean


@dataclass
class SeriesSplits:
    train: np.ndarray  # scaled
    val: np.ndarray  # scaled
    test: np.ndarray  # scaled
    scaler: StandardScaler1D


def split_series(series: np.ndarray, settings: Settings | None = None) -> SeriesSplits:
    settings = settings or get_settings()
    n = len(series)
    n_train = int(n * settings.split.train)
    n_val = int(n * settings.split.val)

    train_raw = series[:n_train]
    val_raw = series[n_train : n_train + n_val]
    test_raw = series[n_train + n_val :]

    scaler = StandardScaler1D().fit(train_raw)
    return SeriesSplits(
        train=scaler.transform(train_raw),
        val=scaler.transform(val_raw),
        test=scaler.transform(test_raw),
        scaler=scaler,
    )


class WindowDataset(Dataset):
    """Sliding-window dataset producing (x=[input_len, 1], y=[horizon])."""

    def __init__(self, series: np.ndarray, input_len: int, horizon: int):
        self.series = np.asarray(series, dtype=np.float32)
        self.input_len = int(input_len)
        self.horizon = int(horizon)
        self.n = max(0, len(self.series) - self.input_len - self.horizon + 1)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, idx: int):
        if idx < 0 or idx >= self.n:
            raise IndexError(idx)
        L, H = self.input_len, self.horizon
        x = self.series[idx : idx + L][:, None]
        y = self.series[idx + L : idx + L + H]
        return torch.from_numpy(x.copy()), torch.from_numpy(y.copy())


def build_datasets(settings: Settings | None = None):
    settings = settings or get_settings()
    series = load_series(settings)
    splits = split_series(series, settings)
    L, H = settings.window.input_len, settings.window.horizon
    return (
        WindowDataset(splits.train, L, H),
        WindowDataset(splits.val, L, H),
        WindowDataset(splits.test, L, H),
        splits,
    )


def build_dataloaders(settings: Settings | None = None):
    settings = settings or get_settings()
    train_ds, val_ds, test_ds, splits = build_datasets(settings)
    tc = settings.train
    common = {"num_workers": tc.num_workers}
    train_loader = DataLoader(train_ds, batch_size=tc.batch_size, shuffle=True, **common)
    val_loader = DataLoader(val_ds, batch_size=tc.batch_size, shuffle=False, **common)
    test_loader = DataLoader(test_ds, batch_size=tc.batch_size, shuffle=False, **common)
    return train_loader, val_loader, test_loader, splits
