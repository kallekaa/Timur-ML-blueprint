from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path
from typing import Optional

import pandas as pd
import yfinance as yf

from src.config_loader import get_path, load_config
from src.utils.db import ensure_raw_table, get_connection, insert_rows, quote_identifier


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")


def determine_fetch_window(
    conn, table_name: str, configured_start: datetime
) -> tuple[datetime, datetime]:
    cursor = conn.execute(
        f"SELECT MAX(date) as max_date FROM {quote_identifier(table_name)}"
    )
    row = cursor.fetchone()
    last_stored: Optional[str] = row["max_date"] if row else None

    start = configured_start
    if last_stored:
        start = datetime.fromisoformat(last_stored) + timedelta(days=1)

    end = datetime.utcnow()
    return start, end


def download_history(
    ticker: str, interval: str, start: datetime, end: datetime
) -> pd.DataFrame:
    history = yf.download(
        tickers=ticker,
        interval=interval,
        start=start.strftime("%Y-%m-%d"),
        end=(end + timedelta(days=1)).strftime("%Y-%m-%d"),
        progress=False,
        auto_adjust=False,
    )
    if history.empty:
        return history

    history.reset_index(inplace=True)
    history.rename(
        columns={
            "Date": "date",
            "Open": "open",
            "High": "high",
            "Low": "low",
            "Close": "close",
            "Adj Close": "adj_close",
            "Volume": "volume",
        },
        inplace=True,
    )
    history["date"] = pd.to_datetime(history["date"]).dt.tz_localize(None)
    history["date"] = history["date"].dt.strftime("%Y-%m-%d")
    history["source"] = "yfinance"
    history["load_timestamp"] = datetime.utcnow().isoformat()
    return history[
        ["date", "open", "high", "low", "close", "adj_close", "volume", "source", "load_timestamp"]
    ]


def ingest() -> None:
    config = load_config().raw
    data_cfg = config["data_source"]
    db_cfg = config["database"]

    db_path = get_path(db_cfg["path"])
    tables = db_cfg["tables"]

    conn = get_connection(db_path)
    ensure_raw_table(conn, tables["raw"])

    start_date = datetime.fromisoformat(data_cfg["start_date"])
    start, end = determine_fetch_window(conn, tables["raw"], start_date)

    if start >= end:
        logging.info("Raw table already up to date; nothing to ingest.")
        return

    logging.info("Downloading %s data from %s to %s", data_cfg["ticker"], start.date(), end.date())
    df = download_history(data_cfg["ticker"], data_cfg["interval"], start, end)
    if df.empty:
        logging.info("Yahoo Finance returned no new rows; stopping.")
        return

    insert_rows(
        conn,
        tables["raw"],
        ["date", "open", "high", "low", "close", "adj_close", "volume", "source", "load_timestamp"],
        df.itertuples(index=False, name=None),
    )
    logging.info("Inserted %d rows into %s", len(df), tables["raw"])


if __name__ == "__main__":
    ingest()
