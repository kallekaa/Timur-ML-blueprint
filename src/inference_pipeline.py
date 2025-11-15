from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, Optional

import joblib
import pandas as pd

from src.config_loader import get_path, load_config
from src.utils.db import (
    ensure_features_table,
    ensure_model_performance_table,
    ensure_predictions_table,
    get_connection,
    insert_rows,
    quote_identifier,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def _load_features(conn, table: str) -> pd.DataFrame:
    ensure_features_table(conn, table)
    df = pd.read_sql_query(f"SELECT * FROM {quote_identifier(table)} ORDER BY date", conn)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df


def _load_performance_table(conn, table: str) -> pd.DataFrame:
    ensure_model_performance_table(conn, table)
    df = pd.read_sql_query(f"SELECT * FROM {quote_identifier(table)} ORDER BY training_timestamp DESC", conn)
    return df


def _select_best_model(perf_df: pd.DataFrame, selection_metric: str) -> Optional[pd.Series]:
    if perf_df.empty:
        return None
    metric = selection_metric if selection_metric in perf_df.columns else "test_rmse"
    if metric not in perf_df.columns:
        metric = "train_rmse"
    usable = perf_df.dropna(subset=[metric])
    if usable.empty:
        usable = perf_df
    maximize = metric.endswith("r2")
    return usable.sort_values(metric, ascending=not maximize, na_position="last").iloc[0]


def _coerce_artifact_path(path_value: str | Path, models_dir: Path) -> Path:
    if not path_value:
        raise FileNotFoundError("Missing artifact path for stored model entry.")
    base = Path(path_value)
    candidate = base if base.is_absolute() else get_path(base)
    if candidate.exists():
        return candidate
    fallback = models_dir / base.name
    if fallback.exists():
        return fallback
    return candidate


def _load_metadata(metadata_path: Path) -> Dict[str, Any]:
    with metadata_path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _resolve_model_artifacts(
    config: Dict[str, Any],
    perf_df: pd.DataFrame,
    selection_metric: str,
) -> tuple[str, Path, Dict[str, Any]]:
    models_dir = get_path(config["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    record = _select_best_model(perf_df, selection_metric)
    if record is not None:
        model_id = record["model_id"]
        model_path = _coerce_artifact_path(record["model_path"], models_dir)
        metadata_path = _coerce_artifact_path(record["metrics_path"], models_dir)
        metadata = _load_metadata(metadata_path)
        return model_id, model_path, metadata

    # fallback to latest pickle/json pair
    pkls = sorted(models_dir.glob("model_*.pkl"))
    if not pkls:
        raise FileNotFoundError("No trained models found. Train a model first.")
    latest_model = max(pkls, key=lambda p: p.stat().st_mtime)
    guess_id = latest_model.stem.split("model_")[-1]
    metadata_path = models_dir / f"model_{guess_id}.json"
    if not metadata_path.exists():
        raise FileNotFoundError(f"Metadata file missing for model {guess_id}: {metadata_path}")
    metadata = _load_metadata(metadata_path)
    return guess_id, latest_model, metadata


def _prepare_inference_set(
    df: pd.DataFrame,
    target_col: str,
    rows_for_prediction: int,
    include_test_data: bool,
) -> pd.DataFrame:
    inference_df = df[df[target_col].isna()].copy()
    if inference_df.empty and include_test_data:
        inference_df = df[df["is_train"] == 0].copy()
    if inference_df.empty:
        inference_df = df.tail(rows_for_prediction).copy()
    inference_df.sort_values("date", inplace=True)
    if rows_for_prediction:
        inference_df = inference_df.tail(rows_for_prediction)
    return inference_df


def _prepare_prediction_rows(
    df: pd.DataFrame,
    preds,
    model_id: str,
    split_label: str,
    target_col: str,
    horizon: int,
) -> list[tuple]:
    created_at = datetime.utcnow().isoformat()
    rows = []
    for feature_date, actual, prediction in zip(df["date"], df[target_col], preds):
        feature_date = pd.to_datetime(feature_date)
        target_date = (feature_date + pd.Timedelta(days=horizon)).strftime("%Y-%m-%d")
        rows.append(
            (
                target_date,
                feature_date.strftime("%Y-%m-%d"),
                model_id,
                split_label,
                None if pd.isna(actual) else float(actual),
                float(prediction),
                created_at,
            )
        )
    return rows


def run() -> None:
    config = load_config().raw
    db_cfg = config["database"]
    inference_cfg = config["inference"]
    feature_cfg = config["feature_engineering"]
    training_cfg = config["training"]

    conn = get_connection(db_cfg["path"])
    features = _load_features(conn, db_cfg["tables"]["features"])
    if features.empty:
        logging.warning("Features table empty; run feature engineering first.")
        return

    target_col = f"target_close_t_plus_{feature_cfg['target_horizon']}"
    perf_df = _load_performance_table(conn, db_cfg["tables"]["performance"])
    model_id, model_path, metadata = _resolve_model_artifacts(config, perf_df, training_cfg.get("model_selection_metric", "test_rmse"))
    feature_columns = metadata.get("feature_columns")
    if not feature_columns:
        excluded = {"date", "is_train", target_col}
        feature_columns = sorted([c for c in features.columns if c not in excluded])

    pipeline = joblib.load(model_path)
    inference_rows = _prepare_inference_set(
        features,
        target_col,
        inference_cfg.get("rows_for_prediction", 5),
        inference_cfg.get("include_test_data", True),
    )
    inference_rows = inference_rows.dropna(subset=feature_columns)
    if inference_rows.empty:
        logging.warning("No inference rows available with complete features.")
        return
    X_pred = inference_rows[feature_columns]
    preds = pipeline.predict(X_pred)

    ensure_predictions_table(conn, db_cfg["tables"]["predictions"])
    rows = _prepare_prediction_rows(
        inference_rows,
        preds,
        model_id,
        inference_cfg.get("prediction_split_label", "inference"),
        target_col,
        int(feature_cfg["target_horizon"]),
    )
    insert_rows(
        conn,
        db_cfg["tables"]["predictions"],
        ["date", "feature_date", "model_id", "split_type", "actual", "predicted", "created_at"],
        rows,
    )
    logging.info("Stored %d prediction rows using model %s", len(rows), model_id)


if __name__ == "__main__":
    run()
