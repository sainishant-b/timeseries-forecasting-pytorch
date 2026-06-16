"""Training loop with early stopping, LR scheduling, and TensorBoard logging.

Saves a self-contained checkpoint *bundle* (model weights + architecture spec +
scaler params + window sizes) so evaluation and serving can rebuild the model
without re-reading the config.
"""

from __future__ import annotations

import argparse
import copy

import torch
from torch import nn

from forecast.config import Settings, get_settings
from forecast.data.dataset import SeriesSplits, build_dataloaders
from forecast.models import build_model
from forecast.utils import get_device, set_seed


def _run_epoch(model, loader, criterion, device, optimizer=None, grad_clip=None) -> float:
    is_train = optimizer is not None
    model.train(is_train)
    total, count = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        with torch.set_grad_enabled(is_train):
            pred = model(x)
            loss = criterion(pred, y)
        if is_train:
            optimizer.zero_grad()
            loss.backward()
            if grad_clip:
                nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        total += loss.item() * x.size(0)
        count += x.size(0)
    return total / max(count, 1)


def save_checkpoint(
    model: nn.Module, splits: SeriesSplits, settings: Settings, best_val: float, history: dict
) -> dict:
    bundle = {
        "state_dict": model.state_dict(),
        "model_type": settings.model.type,
        "model_config": settings.model.model_dump(),
        "input_len": settings.window.input_len,
        "horizon": settings.window.horizon,
        "scaler_mean": splits.scaler.mean,
        "scaler_std": splits.scaler.std,
        "best_val_loss": best_val,
        "history": history,
    }
    ckpt_dir = settings.path(settings.train.checkpoint_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    path = ckpt_dir / settings.train.checkpoint_name
    torch.save(bundle, path)
    return bundle


def train(
    settings: Settings | None = None,
    *,
    epochs: int | None = None,
    use_tensorboard: bool = True,
    verbose: bool = True,
) -> tuple[nn.Module, dict, dict]:
    """Train a forecaster. Returns (model, history, checkpoint_bundle)."""
    settings = settings or get_settings()
    set_seed(settings.seed)
    device = get_device(settings.device)

    train_loader, val_loader, _test_loader, splits = build_dataloaders(settings)
    model = build_model(settings).to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=settings.train.lr, weight_decay=settings.train.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )

    writer = None
    if use_tensorboard:
        from torch.utils.tensorboard import SummaryWriter

        writer = SummaryWriter(str(settings.path(settings.train.tensorboard_dir)))

    n_epochs = epochs or settings.train.epochs
    best_val, best_state, bad = float("inf"), None, 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(1, n_epochs + 1):
        tr = _run_epoch(model, train_loader, criterion, device, optimizer, settings.train.grad_clip)
        va = _run_epoch(model, val_loader, criterion, device)
        scheduler.step(va)
        history["train_loss"].append(tr)
        history["val_loss"].append(va)
        if writer:
            writer.add_scalars("loss", {"train": tr, "val": va}, epoch)
        if verbose:
            print(f"epoch {epoch:3d}/{n_epochs}  train={tr:.4f}  val={va:.4f}")

        if va < best_val - 1e-6:
            best_val, best_state, bad = va, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= settings.train.patience:
                if verbose:
                    print(f"early stopping at epoch {epoch} (best val={best_val:.4f})")
                break

    if writer:
        writer.close()
    if best_state is not None:
        model.load_state_dict(best_state)

    bundle = save_checkpoint(model, splits, settings, best_val, history)
    if verbose:
        print(
            f"best val loss={best_val:.4f}  ->  saved {settings.path(settings.train.checkpoint_dir)}/{settings.train.checkpoint_name}"
        )
    return model, history, bundle


def main() -> None:
    parser = argparse.ArgumentParser(description="Train the forecasting model.")
    parser.add_argument("--config", default=None)
    parser.add_argument("--epochs", type=int, default=None, help="Override epoch count")
    parser.add_argument("--no-tensorboard", action="store_true")
    args = parser.parse_args()

    settings = get_settings(args.config)
    train(settings, epochs=args.epochs, use_tensorboard=not args.no_tensorboard)


if __name__ == "__main__":
    main()
