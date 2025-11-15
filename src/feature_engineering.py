from __future__ import annotations

import logging
from datetime import datetime

import pandas as pd

from src.config_loader import load_config
from src.utils.db import (
    ensure_features_table,
    ensure_raw_table,
    get_connection,
    quote_identifier,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def _load_raw_data(conn, table: str) -> pd.DataFrame:
    ensure_raw_table(conn, table)
    query = f"SELECT date, open, high, low, close, adj_close, volume FROM {quote_identifier(table)} ORDER BY date"
    df = pd.read_sql_query(query, conn)
    if df.empty:
        return df
    df["date"] = pd.to_datetime(df["date"])
    df.sort_values("date", inplace=True)
    df = df.drop_duplicates(subset="date", keep="last")
    df.set_index("date", inplace=True)
    full_index = pd.date_range(df.index.min(), df.index.max(), freq="B")
    df = df.reindex(full_index)
    df.ffill(inplace=True)
    df.reset_index(inplace=True)
    df.rename(columns={"index": "date"}, inplace=True)
    return df


def _build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    work = df.copy()
    for window in cfg["moving_average_windows"]:
        work[f"ma_{window}"] = work["close"].rolling(window=window).mean()
    lag_days = int(cfg["lag_days"])
    for lag in range(1, lag_days + 1):
        work[f"lag_close_{lag}"] = work["close"].shift(lag)
    if cfg.get("daily_return", False):
        work["daily_return"] = work["close"].pct_change()
    target_horizon = int(cfg["target_horizon"])
    work[f"target_close_t_plus_{target_horizon}"] = work["close"].shift(-target_horizon)
    return work


def _apply_split_flags(features: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    target_col = f"target_close_t_plus_{cfg['target_horizon']}"
    feature_cols = [
        col
        for col in features.columns
        if col not in {"date", target_col}
    ]
    complete_mask = features[feature_cols + [target_col]].notna().all(axis=1)
    complete_df = features[complete_mask].copy()
    if complete_df.empty:
        raise ValueError("Not enough rows with complete features/target to build splits.")

    test_days = cfg.get("test_days")
    test_ratio = cfg.get("test_ratio", 0.2)

    test_count = 0
    if isinstance(test_days, int) and test_days > 0:
        test_count = min(test_days, len(complete_df) - 1)
    elif isinstance(test_ratio, (float, int)) and 0 < test_ratio < 1:
        test_count = max(1, int(len(complete_df) * float(test_ratio)))
    test_count = min(test_count, len(complete_df) - 1)

    split_boundary = len(complete_df) - test_count
    complete_df = complete_df.assign(is_train=1)
    if test_count > 0:
        complete_df.loc[complete_df.index[split_boundary:], "is_train"] = 0

    features = features.merge(
        complete_df[["date", "is_train"]], on="date", how="left", suffixes=("", "")
    )
    features["is_train"].fillna(0, inplace=True)
    features["is_train"] = features["is_train"].astype(int)
    return features


def run() -> None:
    config = load_config().raw
    db_cfg = config["database"]
    feature_cfg = config["feature_engineering"]
    training_cfg = config["training"]

    conn = get_connection(db_cfg["path"])
    raw_df = _load_raw_data(conn, db_cfg["tables"]["raw"])
    if raw_df.empty:
        logging.warning("Raw table empty; run data producer first.")
        return

    features = _build_features(raw_df, feature_cfg)
    features = _apply_split_flags(features, {**feature_cfg, **training_cfg})

    if feature_cfg.get("drop_incomplete_rows", False):
        drop_cols = [col for col in features.columns if col not in {"date", "is_train"}]
        features.dropna(subset=drop_cols, how="any", inplace=True)

    features["date"] = pd.to_datetime(features["date"]).dt.strftime("%Y-%m-%d")

    table = db_cfg["tables"]["features"]
    ensure_features_table(conn, table)
    conn.execute(f"DROP TABLE IF EXISTS {quote_identifier(table)}")
    features.to_sql(table, conn, index=False)
    logging.info("Persisted %d engineered rows into %s", len(features), table)


if __name__ == "__main__":
    run()
