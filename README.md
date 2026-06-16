# Time-Series Forecasting — PyTorch (LSTM + Transformer)

[![CI](https://github.com/sainishant-b/timeseries-forecasting-pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/sainishant-b/timeseries-forecasting-pytorch/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11-blue)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![License](https://img.shields.io/badge/license-MIT-green)

Multi-step **time-series forecasting** in PyTorch. Trains an **LSTM** (and a
**Transformer** baseline) to forecast the next `horizon` steps from a look-back
window, evaluates against **naive** and **seasonal-naive** baselines, and serves
forecasts over a FastAPI endpoint.

> **Runs with zero API keys.** The series is generated synthetically, training
> logs to local TensorBoard, and everything is CPU-friendly. Optional keyed
> integrations (W&B, real datasets, cloud deploy) are in
> [`docs/SECRETS.md`](docs/SECRETS.md).

---

## Pipeline

```
 synthetic series (trend + daily + weekly + noise)
        │
        ▼
 temporal split  ──►  scale (fit on TRAIN only)  ──►  sliding windows
        │                                               (x=[L,1], y=[H])
        ▼
 PyTorch model (LSTM | Transformer)
        │  train: Adam + MSE + ReduceLROnPlateau + early stopping
        │  log:   TensorBoard (loss curves)
        ▼
 checkpoint bundle (weights + arch spec + scaler + window sizes)
        │
        ├──►  evaluate: MAE / RMSE / MAPE  vs  naive & seasonal-naive  +  forecast plot
        └──►  serve:    POST /forecast  (FastAPI)
```

## Why it's a real DL project (not a notebook)

| Concern                | How it's handled                                            |
|------------------------|-------------------------------------------------------------|
| No data leakage        | Temporal split; scaler fit on **train only**                |
| Reproducibility        | Seeded NumPy + PyTorch; seeded synthetic generator          |
| Two architectures      | LSTM and Transformer behind one factory + config            |
| Honest evaluation      | Compared against naive **and** seasonal-naive baselines     |
| Training hygiene       | Early stopping, LR scheduling, gradient clipping, checkpoint |
| Experiment tracking    | TensorBoard loss curves                                     |
| Serving                | FastAPI `/forecast` rebuilds the model from the checkpoint  |
| Tests                  | windowing, model shapes, training smoke, metrics, API        |
| Quality + CI           | ruff + black + pre-commit; GitHub Actions lint→test          |

## Project structure

```
timeseries-forecasting-pytorch/
├── config/config.yaml          # single source of configuration
├── src/forecast/
│   ├── config.py               # typed config loader (pydantic)
│   ├── utils.py                # seeding + device selection
│   ├── metrics.py              # MAE / RMSE / MAPE
│   ├── data/                   # generate, dataset (windows + scaling + split)
│   ├── models/                 # lstm.py, transformer.py, factory
│   ├── train.py                # training loop (early stop, TensorBoard)
│   ├── evaluate.py             # baselines + metrics + forecast plot
│   ├── forecast.py             # load checkpoint -> forecast
│   └── api/                    # FastAPI app + schemas
├── tests/                      # pytest: data, models, train, metrics, api
├── .github/workflows/ci.yml
└── docs/                       # model card, SECRETS
```

## Quickstart

Requires Python 3.11. [`uv`](https://github.com/astral-sh/uv) recommended.

```bash
# 1. env + install
uv venv --python 3.11
uv pip install -e ".[dev]"

# 2. generate data + train (CPU-friendly; no keys)
python -m forecast.data.generate
python -m forecast.train               # writes checkpoints/best.pt + TensorBoard logs

# 3. evaluate vs baselines (writes reports/forecast.png)
python -m forecast.evaluate

# 4. serve + query
uvicorn forecast.api.main:app --port 8001     # http://localhost:8001/docs
python scripts/smoke_request.py
```

Watch training curves:
```bash
tensorboard --logdir runs
```

## Configuration

All knobs live in [`config/config.yaml`](config/config.yaml) — window sizes,
model type (`lstm`/`transformer`), architecture, and training hyperparameters.
Switch architecture without touching code:

```yaml
model:
  type: transformer   # was: lstm
```

Override the active config file with `TSF_CONFIG=/path/to/config.yaml`.

## API

| Method | Path           | Purpose                                   |
|--------|----------------|-------------------------------------------|
| GET    | `/health`      | liveness + `model_loaded`                 |
| GET    | `/model/info`  | architecture + window sizes               |
| POST   | `/forecast`    | forecast next `horizon` steps from history |

```bash
curl -X POST http://localhost:8001/forecast \
  -H "Content-Type: application/json" \
  -d "{\"history\": [/* >= input_len recent values */]}"
# -> {"forecast": [...], "horizon": 24}
```

## Testing

```bash
pytest                 # data, model shapes, training smoke, metrics, API
ruff check src tests
black --check src tests
```

## Roadmap & deferred keys

- [`ROADMAP.md`](ROADMAP.md) — what's built and what's next.
- [`docs/SECRETS.md`](docs/SECRETS.md) — optional keys (W&B, real datasets,
  cloud deploy) to add later.

## License

MIT — see [`LICENSE`](LICENSE).
