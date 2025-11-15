from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd

from src.config_loader import get_path, load_config
from src.utils.db import (
    ensure_features_table,
    ensure_model_performance_table,
    ensure_predictions_table,
    ensure_raw_table,
    get_connection,
    quote_identifier,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def _load_table(conn, table: str, parse_dates: bool = True) -> pd.DataFrame:
    query = f"SELECT * FROM {quote_identifier(table)} ORDER BY date"
    df = pd.read_sql_query(query, conn)
    if parse_dates and "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


def _load_predictions(conn, table: str) -> pd.DataFrame:
    ensure_predictions_table(conn, table)
    query = f"SELECT * FROM {quote_identifier(table)} ORDER BY date"
    df = pd.read_sql_query(query, conn)
    if not df.empty:
        df["date"] = pd.to_datetime(df["date"])
        df["feature_date"] = pd.to_datetime(df["feature_date"])
    return df


def _load_best_metadata(conn, config: Dict[str, Any], selection_metric: str) -> Optional[Dict[str, Any]]:
    perf_table = config["database"]["tables"]["performance"]
    ensure_model_performance_table(conn, perf_table)
    perf_df = pd.read_sql_query(
        f"SELECT * FROM {quote_identifier(perf_table)} ORDER BY training_timestamp DESC",
        conn,
    )
    if perf_df.empty:
        return None
    metric = selection_metric if selection_metric in perf_df.columns else "test_rmse"
    if metric not in perf_df.columns:
        metric = "train_rmse"
    usable = perf_df.dropna(subset=[metric])
    if usable.empty:
        usable = perf_df
    maximize = metric.endswith("r2")
    best = usable.sort_values(metric, ascending=not maximize).iloc[0]
    metrics_path = Path(best["metrics_path"])
    if not metrics_path.exists():
        return None
    with metrics_path.open("r", encoding="utf-8") as handle:
        metadata = json.load(handle)
    metadata["model_id"] = best["model_id"]
    metadata["train_metrics"] = metadata.get("train_metrics") or {
        "mape": best.get("train_mape"),
        "rmse": best.get("train_rmse"),
        "r2": best.get("train_r2"),
    }
    if metadata.get("test_metrics") is None:
        metadata["test_metrics"] = {
            "mape": best.get("test_mape"),
            "rmse": best.get("test_rmse"),
            "r2": best.get("test_r2"),
        }
    return metadata


def render() -> None:
    config = load_config().raw
    db_cfg = config["database"]
    feature_cfg = config["feature_engineering"]
    training_cfg = config["training"]
    viz_cfg = config.get("visualization", {})

    conn = get_connection(db_cfg["path"])
    ensure_raw_table(conn, db_cfg["tables"]["raw"])
    ensure_features_table(conn, db_cfg["tables"]["features"])

    raw_df = _load_table(conn, db_cfg["tables"]["raw"])
    features_df = _load_table(conn, db_cfg["tables"]["features"])
    predictions_df = _load_predictions(conn, db_cfg["tables"]["predictions"])
    metadata = _load_best_metadata(conn, config, training_cfg.get("model_selection_metric", "test_rmse"))

    if raw_df.empty or features_df.empty:
        logging.warning("Insufficient data available for visualization.")
        return

    history_window = viz_cfg.get("history_window_days")
    if history_window:
        latest_date = raw_df["date"].max()
        cutoff = latest_date - pd.Timedelta(days=int(history_window))
        raw_df = raw_df[raw_df["date"] >= cutoff]
        features_df = features_df[features_df["date"] >= cutoff]
        if not predictions_df.empty:
            predictions_df = predictions_df[predictions_df["date"] >= cutoff]

    ma_windows = feature_cfg.get("moving_average_windows", [])

    fig, axes = plt.subplots(3, 1, figsize=(12, 16))

    axes[0].plot(raw_df["date"], raw_df["close"], label="Close")
    for window in ma_windows:
        col = f"ma_{window}"
        if col in features_df.columns:
            axes[0].plot(features_df["date"], features_df[col], label=f"MA {window}")
    axes[0].set_title("TSLA Close Price with Moving Averages")
    axes[0].set_xlabel("Date")
    axes[0].set_ylabel("Price")
    axes[0].legend()

    if not predictions_df.empty:
        train_preds = predictions_df[predictions_df["split_type"] == "train"]
        test_preds = predictions_df[predictions_df["split_type"] == "test"]
        if not train_preds.empty:
            axes[1].plot(train_preds["date"], train_preds["actual"], label="Train Actual", color="tab:blue")
            axes[1].plot(train_preds["date"], train_preds["predicted"], label="Train Predicted", color="tab:orange")
        if not test_preds.empty:
            axes[1].plot(test_preds["date"], test_preds["actual"], label="Test Actual", color="tab:green")
            axes[1].plot(test_preds["date"], test_preds["predicted"], label="Test Predicted", color="tab:red")
        axes[1].set_title("Model Performance: Actual vs Predicted")
        axes[1].set_xlabel("Target Date")
        axes[1].set_ylabel("Price")
        axes[1].legend()
    else:
        axes[1].set_visible(False)

    axes[2].axis("off")
    if metadata:
        lines = [
            f"Model ID: {metadata['model_id']}",
            f"Model Type: {metadata.get('model_type', 'n/a')}",
        ]
        train_metrics = metadata.get("train_metrics", {})
        test_metrics = metadata.get("test_metrics", {})
        lines.extend(
            [
                "Train Metrics:",
                f"  MAPE: {train_metrics.get('mape', 'n/a')}",
                f"  RMSE: {train_metrics.get('rmse', 'n/a')}",
                f"  R²: {train_metrics.get('r2', 'n/a')}",
                "Test Metrics:",
                f"  MAPE: {test_metrics.get('mape', 'n/a')}",
                f"  RMSE: {test_metrics.get('rmse', 'n/a')}",
                f"  R²: {test_metrics.get('r2', 'n/a')}",
            ]
        )
        axes[2].text(0, 0.9, "\n".join(lines), fontsize=12, va="top")
    else:
        axes[2].text(0, 0.9, "No trained models available.", fontsize=12, va="top")

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    render()
