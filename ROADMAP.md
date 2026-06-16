# Roadmap

## ✅ Done (v0.1)

- [x] Seeded synthetic multi-seasonal series generator (no download / no key)
- [x] Temporal train/val/test split with train-only scaling (no leakage)
- [x] Sliding-window `Dataset` + `DataLoader`s
- [x] LSTM forecaster + Transformer baseline behind a config-driven factory
- [x] Training loop: Adam, MSE, `ReduceLROnPlateau`, gradient clipping,
      early stopping, checkpointing
- [x] TensorBoard loss logging
- [x] Self-contained checkpoint bundle (weights + arch + scaler + window sizes)
- [x] Evaluation vs naive + seasonal-naive baselines (MAE/RMSE/MAPE)
- [x] Forecast-vs-actual plot
- [x] FastAPI `/forecast` serving
- [x] `pytest` suite (windowing, shapes, training smoke, metrics, API)
- [x] `ruff` + `black` + `pre-commit` + GitHub Actions CI

## 🔜 Next

- [ ] Real dataset (e.g. electricity / traffic) — see `docs/SECRETS.md`
- [ ] Multivariate inputs + exogenous time features (hour-of-day, day-of-week)
- [ ] Probabilistic forecasting (quantile loss / prediction intervals)
- [ ] Direct vs recursive multi-step strategies comparison
- [ ] Hyperparameter sweep (Optuna) logged to TensorBoard/W&B
- [ ] More architectures: TCN, N-BEATS, Temporal Fusion Transformer
- [ ] ONNX export + Dockerized serving image

## 💡 Stretch

- [ ] Rolling-origin backtesting / walk-forward validation
- [ ] Global model across many related series
- [ ] Attention-weight visualization for the Transformer
