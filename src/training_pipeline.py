from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config_loader import get_path, load_config
from src.utils.db import (
    ensure_features_table,
    ensure_model_performance_table,
    ensure_predictions_table,
    get_connection,
    insert_rows,
    quote_identifier,
)
from src.utils.metrics import mape, r2, rmse


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def _load_feature_table(conn, table: str) -> pd.DataFrame:
    ensure_features_table(conn, table)
    df = pd.read_sql_query(f"SELECT * FROM {quote_identifier(table)} ORDER BY date", conn)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    return df


def _select_feature_columns(df: pd.DataFrame, target_col: str) -> List[str]:
    excluded = {"date", "is_train", target_col}
    cols = [col for col in df.columns if col not in excluded]
    cols.sort()
    return cols


def _build_estimator(model_cfg: Dict[str, Any], random_seed: int) -> Any:
    model_type = model_cfg["type"].lower()
    params = model_cfg.get("params", {})
    if model_type == "linear_regression":
        return LinearRegression(**params)
    if model_type == "random_forest":
        return RandomForestRegressor(random_state=random_seed, **params)
    if model_type == "gradient_boosting":
        return GradientBoostingRegressor(random_state=random_seed, **params)
    raise ValueError(f"Unsupported model type: {model_type}")


def _build_pipeline(estimator: Any, scaling: str | None) -> Pipeline:
    steps = []
    if scaling == "standardize":
        steps.append(("scaler", StandardScaler()))
    steps.append(("regressor", estimator))
    return Pipeline(steps)


def _evaluate(pipeline: Pipeline, X: pd.DataFrame, y: pd.Series) -> tuple[Dict[str, float], List[float]]:
    predictions = pipeline.predict(X)
    metrics = {
        "mape": mape(y, predictions),
        "rmse": rmse(y, predictions),
        "r2": r2(y, predictions),
    }
    return metrics, predictions.tolist()


def _determine_best(results: List[Dict[str, Any]], selection_metric: str) -> Dict[str, Any]:
    dataset = "test" if selection_metric.startswith("test_") else "train"
    metric_name = selection_metric.split("_", 1)[1] if "_" in selection_metric else selection_metric
    maximize = metric_name == "r2"

    def metric_value(result: Dict[str, Any]) -> float:
        metrics = result.get(f"{dataset}_metrics") or result.get("train_metrics") or {}
        value = metrics.get(metric_name)
        if value is None:
            return float("-inf") if maximize else float("inf")
        return value

    best = sorted(results, key=metric_value, reverse=maximize)[0]
    return best


def _prepare_prediction_rows(
    df: pd.DataFrame,
    preds: List[float],
    split_type: str,
    model_id: str,
    target_col: str,
    horizon: int,
) -> List[tuple]:
    created_at = datetime.utcnow().isoformat()
    rows: List[tuple] = []
    for feature_date, actual, prediction in zip(df["date"], df[target_col], preds):
        if pd.isna(prediction):
            continue
        feature_date_ts = pd.to_datetime(feature_date)
        target_date = (feature_date_ts + pd.Timedelta(days=horizon)).strftime("%Y-%m-%d")
        rows.append(
            (
                target_date,
                feature_date_ts.strftime("%Y-%m-%d"),
                model_id,
                split_type,
                None if pd.isna(actual) else float(actual),
                float(prediction),
                created_at,
            )
        )
    return rows


def train() -> None:
    config = load_config().raw
    db_cfg = config["database"]
    feature_cfg = config["feature_engineering"]
    training_cfg = config["training"]

    conn = get_connection(db_cfg["path"])
    features_table = db_cfg["tables"]["features"]
    df = _load_feature_table(conn, features_table)
    if df.empty:
        logging.warning("Features table empty; run feature engineering first.")
        return

    target_col = f"target_close_t_plus_{feature_cfg['target_horizon']}"
    feature_columns = _select_feature_columns(df, target_col)
    usable = df.dropna(subset=feature_columns + [target_col])
    if usable.empty:
        logging.warning("No rows available with target/feature coverage")
        return

    train_df = usable[usable["is_train"] == 1]
    test_df = usable[usable["is_train"] == 0]
    if train_df.empty:
        logging.warning("Training split empty; adjust feature engineering configuration.")
        return

    X_train = train_df[feature_columns]
    y_train = train_df[target_col]
    if test_df.empty:
        X_test = None
        y_test = None
    else:
        X_test = test_df[feature_columns]
        y_test = test_df[target_col]

    random_seed = int(training_cfg.get("random_seed", 42))
    scaling = training_cfg.get("scaling")

    candidates: List[Dict[str, Any]] = []
    for model_cfg in training_cfg["models"]:
        estimator = _build_estimator(model_cfg, random_seed)
        pipeline = _build_pipeline(estimator, scaling)
        pipeline.fit(X_train, y_train)
        train_metrics, train_preds = _evaluate(pipeline, X_train, y_train)
        test_metrics = None
        test_preds: Optional[List[float]] = None
        if X_test is not None and y_test is not None and not X_test.empty:
            test_metrics, test_preds = _evaluate(pipeline, X_test, y_test)
        candidates.append(
            {
                "model_name": model_cfg["name"],
                "model_type": model_cfg["type"],
                "pipeline": pipeline,
                "train_metrics": train_metrics,
                "test_metrics": test_metrics,
                "train_preds": train_preds,
                "test_preds": test_preds,
                "hyperparameters": model_cfg.get("params", {}),
            }
        )

    selection_metric = training_cfg.get("model_selection_metric", "test_rmse")
    best = _determine_best(candidates, selection_metric)
    model_id = datetime.utcnow().strftime("%Y%m%d%H%M%S")

    models_dir = get_path(config["paths"]["models_dir"])
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / f"model_{model_id}.pkl"
    joblib.dump(best["pipeline"], model_path)

    metrics_filename_pattern = config["paths"].get("metrics_filename_pattern", "model_{model_id}.json")
    metrics_path = models_dir / metrics_filename_pattern.format(model_id=model_id)
    metadata = {
        "model_id": model_id,
        "model_name": best["model_name"],
        "model_type": best["model_type"],
        "train_metrics": best["train_metrics"],
        "test_metrics": best["test_metrics"],
        "feature_columns": feature_columns,
        "target_column": target_col,
        "selection_metric": selection_metric,
        "hyperparameters": best.get("hyperparameters", {}),
    }
    with metrics_path.open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)

    ensure_model_performance_table(conn, db_cfg["tables"]["performance"])
    performance_row = (
        model_id,
        best["model_type"],
        str(model_path),
        str(metrics_path),
        train_df["date"].min().strftime("%Y-%m-%d"),
        train_df["date"].max().strftime("%Y-%m-%d"),
        test_df["date"].min().strftime("%Y-%m-%d") if not test_df.empty else None,
        test_df["date"].max().strftime("%Y-%m-%d") if not test_df.empty else None,
        best["train_metrics"]["mape"],
        best["train_metrics"]["rmse"],
        best["train_metrics"]["r2"],
        best["test_metrics"]["mape"] if best["test_metrics"] else None,
        best["test_metrics"]["rmse"] if best["test_metrics"] else None,
        best["test_metrics"]["r2"] if best["test_metrics"] else None,
        datetime.utcnow().isoformat(),
        json.dumps(best.get("hyperparameters", {}), ensure_ascii=False),
    )
    insert_rows(
        conn,
        db_cfg["tables"]["performance"],
        [
            "model_id",
            "model_type",
            "model_path",
            "metrics_path",
            "training_start_date",
            "training_end_date",
            "test_start_date",
            "test_end_date",
            "train_mape",
            "train_rmse",
            "train_r2",
            "test_mape",
            "test_rmse",
            "test_r2",
            "training_timestamp",
            "hyperparameters",
        ],
        [performance_row],
    )

    ensure_predictions_table(conn, db_cfg["tables"]["predictions"])
    horizon = int(feature_cfg["target_horizon"])
    prediction_rows: List[tuple] = []
    prediction_rows.extend(
        _prepare_prediction_rows(train_df, best["train_preds"], "train", model_id, target_col, horizon)
    )
    if best["test_preds"] and not test_df.empty:
        prediction_rows.extend(
            _prepare_prediction_rows(test_df, best["test_preds"], "test", model_id, target_col, horizon)
        )
    insert_rows(
        conn,
        db_cfg["tables"]["predictions"],
        ["date", "feature_date", "model_id", "split_type", "actual", "predicted", "created_at"],
        prediction_rows,
    )

    logging.info("Saved model %s to %s", model_id, model_path)
    logging.info(
        "Train RMSE %.4f | Test RMSE %s",
        best["train_metrics"]["rmse"],
        f"{best['test_metrics']['rmse']:.4f}" if best["test_metrics"] else "N/A",
    )


if __name__ == "__main__":
    train()
