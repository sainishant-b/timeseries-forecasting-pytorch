.PHONY: help install data train evaluate serve test lint format clean

help:
	@echo "install   Create venv and install package + dev deps (uv)"
	@echo "data      Generate the synthetic series"
	@echo "train     Train the forecasting model"
	@echo "evaluate  Evaluate vs baselines + write forecast plot"
	@echo "serve     Run the forecast API"
	@echo "test      Run pytest with coverage"
	@echo "lint      ruff + black --check"
	@echo "format    ruff --fix + black"

install:
	uv venv --python 3.11
	uv pip install -e ".[dev]"

data:
	python -m forecast.data.generate

train:
	python -m forecast.train

evaluate:
	python -m forecast.evaluate

serve:
	uvicorn forecast.api.main:app --host 0.0.0.0 --port 8001 --reload

test:
	pytest

lint:
	ruff check src tests
	black --check src tests

format:
	ruff check --fix src tests
	black src tests

clean:
	rm -rf .pytest_cache .coverage htmlcov runs checkpoints reports data/*.npy
