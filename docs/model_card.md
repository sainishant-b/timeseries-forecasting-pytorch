# Model Card — Time-Series Forecaster

## Model details
- **Type:** PyTorch sequence model — LSTM (default) or Transformer encoder,
  selectable in `config/config.yaml`.
- **Task:** multi-step univariate forecasting — given `input_len` past steps,
  predict the next `horizon` steps in a single forward pass (direct multi-step).
- **Input/Output:** `x = [batch, input_len, 1]` → `y = [batch, horizon]`.
- **Training:** Adam + MSE on standardized targets, `ReduceLROnPlateau`,
  gradient clipping, early stopping on validation loss.

## Intended use
- **Primary:** demonstrate a complete deep-learning forecasting workflow —
  data handling, two architectures, honest baseline comparison, serving.
- **Out of scope:** real operational forecasting. The data is **synthetic**.

## Training data
Synthetic hourly-style series = linear trend + daily cycle + weekly cycle +
Gaussian noise, produced by `forecast.data.generate`. Fully reproducible from a
seed. Swap in a real dataset (see [`SECRETS.md`](SECRETS.md)) for meaningful
results.

## Evaluation
Reported on a held-out **temporal** test segment in real (inverse-scaled) units:
- **Metrics:** MAE, RMSE, MAPE.
- **Baselines:** naive (persistence) and seasonal-naive. A model is only
  interesting if it beats both — `forecast.evaluate` prints the comparison and
  writes a forecast-vs-actual plot.

## Limitations & considerations
- Single synthetic series → results don't transfer to real domains; re-tune on
  real data and validate with rolling-origin backtesting before trusting it.
- Direct multi-step output: longer horizons need a larger head / different
  decoding strategy.
- No uncertainty estimates yet (point forecasts only) — see the roadmap for
  quantile/interval forecasting.

## Reproducibility
- Seeds set for Python, NumPy, and PyTorch (`forecast.utils.set_seed`).
- The checkpoint bundle stores the architecture spec, scaler params, and window
  sizes, so evaluation and serving reconstruct the exact model.
