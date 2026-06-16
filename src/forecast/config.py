"""Typed configuration models and YAML loader.

Config lives in ``config/config.yaml``; override the active file with the
``TSF_CONFIG`` environment variable.
"""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

_SRC_CONFIG_PATH = Path(__file__).resolve().parents[2] / "config" / "config.yaml"


class DataConfig(BaseModel):
    n_points: int = 6000
    freq_daily: int = 24
    freq_weekly: int = 168
    trend_slope: float = 0.0015
    noise_std: float = 0.6
    series_path: str = "data/series.npy"


class WindowConfig(BaseModel):
    input_len: int = 168
    horizon: int = 24


class SplitConfig(BaseModel):
    train: float = 0.7
    val: float = 0.15


class ModelConfig(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    type: str = "lstm"
    hidden_size: int = 64
    num_layers: int = 2
    dropout: float = 0.1
    d_model: int = 64
    nhead: int = 4
    dim_feedforward: int = 128


class TrainConfig(BaseModel):
    epochs: int = 30
    batch_size: int = 64
    lr: float = 1e-3
    weight_decay: float = 1e-4
    patience: int = 6
    grad_clip: float = 1.0
    num_workers: int = 0
    checkpoint_dir: str = "checkpoints"
    checkpoint_name: str = "best.pt"
    tensorboard_dir: str = "runs"


class EvalConfig(BaseModel):
    report_dir: str = "reports"
    plot_name: str = "forecast.png"


class Settings(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    seed: int = 42
    device: str = "auto"
    data: DataConfig = DataConfig()
    window: WindowConfig = WindowConfig()
    split: SplitConfig = SplitConfig()
    model: ModelConfig = ModelConfig()
    train: TrainConfig = TrainConfig()
    eval: EvalConfig = EvalConfig()

    def path(self, relative: str) -> Path:
        """Resolve a config-relative path against the current working directory."""
        p = Path(relative)
        return p if p.is_absolute() else Path.cwd() / p


def _config_path() -> Path:
    env = os.getenv("TSF_CONFIG")
    if env:
        return Path(env)
    cwd_config = Path.cwd() / "config" / "config.yaml"
    if cwd_config.exists():
        return cwd_config
    return _SRC_CONFIG_PATH


@lru_cache(maxsize=4)
def get_settings(config_path: str | None = None) -> Settings:
    path = Path(config_path) if config_path else _config_path()
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    return Settings(**data)
