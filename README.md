# Tesla Stock Price Prediction

End-to-end TSLA closing price regression workflow that ingests Yahoo Finance data, engineers technical indicators, trains/evaluates ML models, runs inference, and visualizes performance results. The project follows a modular pipeline with centralized configuration and SQLite storage.

## Tech Stack

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) for dependency management
- yfinance for price ingestion
- pandas / numpy for data manipulation
- SQLite for persistent storage (`data/tesla.db`)
- scikit-learn for modeling
- joblib + JSON for artifact management
- Matplotlib for visualization

## Repository Layout

```
config/config.yaml      # Central configuration
src/                    # All pipeline modules
  data_producer.py      # Fetch TSLA OHLCV data from yfinance
  feature_engineering.py# Build indicators + targets and persist features
  training_pipeline.py  # Train/evaluate models, save artifacts & metrics
  inference_pipeline.py # Batch inference + prediction logging
  visualization_app.py  # Read-only dashboard for charts/metrics
models/                 # Serialized pipelines (.pkl) + metadata (.json)
data/tesla.db           # SQLite database (created automatically)
README.md               # This file
```

## Setup

1. Install dependencies:
   ```bash
   uv sync
   ```
   or simply use `uv run` when executing commands (uv will automatically create/maintain the environment).

2. Ensure directories exist (`data/`, `models/`, `config/` already included). The SQLite database will be created on first run.

## Configuration

Adjust `config/config.yaml` for:
- Data source (ticker, interval, start date)
- Database table names/paths
- Feature engineering options (moving averages, lag days, target horizon)
- Training settings (split strategy, candidate models, scaling, selection metric)
- Inference behavior (rows to score, labels)
- Paths for models/metrics and visualization preferences

## Pipelines

All scripts can be run directly via `python -m ...` (or `uv run python -m ...`). Order of execution:

1. **Data ingestion** – `python -m src.data_producer`
2. **Feature engineering** – `python -m src.feature_engineering`
3. **Training & evaluation** – `python -m src.training_pipeline`
4. **Inference** (optional, after training) – `python -m src.inference_pipeline`
5. **Visualization app** – `python -m src.visualization_app`

You can also orchestrate the entire chain (or any subset) through `main.py`:

```bash
python main.py                      # run all stages sequentially
python main.py --steps ingest train # run only specified stages in order
python main.py --skip-visualization # run everything except the UI app
```

Each stage reads from the central config, logs progress, and writes to SQLite and/or the models directory. Training automatically stores predictions for train/test splits so the visualization app can overlay actual vs predicted curves.

## Outputs

- `data/tesla.db`
  - `raw_staging`: cleaned TSLA OHLCV data
  - `features`: engineered indicators, targets, and split flags
  - `model_performance`: metrics/metadata per trained model
  - `predictions`: predictions for train/test/inference runs
- `models/`
  - `model_<timestamp>.pkl`: serialized scikit-learn pipeline (estimator + scaler)
  - `model_<timestamp>.json`: metadata (feature list, metrics, config snapshot)

## Running the Visualization App

After generating data, run `python -m src.visualization_app` to open Matplotlib windows showing:
- Price history with moving averages
- Actual vs predicted curves for train/test targets
- Metrics summary for the best-ranked model

## Notes

- All scripts are idempotent and safe to re-run; SQLite operations use upserts/replacements when needed.
- Logging output describes each stage, making it easy to integrate into cron/batch workflows.
- Extend `config/config.yaml` to add more models, indicators, or alternative split strategies without editing code.
