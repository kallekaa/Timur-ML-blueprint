from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable, Sequence

Connection = sqlite3.Connection


def quote_identifier(identifier: str) -> str:
    escaped = identifier.replace('"', '""')
    return f'"{escaped}"'


def get_connection(db_path: str | Path) -> Connection:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def ensure_raw_table(conn: Connection, table_name: str) -> None:
    table = quote_identifier(table_name)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            date TEXT PRIMARY KEY,
            open REAL,
            high REAL,
            low REAL,
            close REAL,
            adj_close REAL,
            volume REAL,
            source TEXT,
            load_timestamp TEXT
        )
        """
    )
    conn.commit()


def ensure_features_table(conn: Connection, table_name: str) -> None:
    table = quote_identifier(table_name)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            date TEXT PRIMARY KEY
        )
        """
    )
    conn.commit()


def ensure_model_performance_table(conn: Connection, table_name: str) -> None:
    table = quote_identifier(table_name)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            model_id TEXT PRIMARY KEY,
            model_type TEXT,
            model_path TEXT,
            metrics_path TEXT,
            training_start_date TEXT,
            training_end_date TEXT,
            test_start_date TEXT,
            test_end_date TEXT,
            train_mape REAL,
            train_rmse REAL,
            train_r2 REAL,
            test_mape REAL,
            test_rmse REAL,
            test_r2 REAL,
            training_timestamp TEXT,
            hyperparameters TEXT
        )
        """
    )
    conn.commit()


def ensure_predictions_table(conn: Connection, table_name: str) -> None:
    table = quote_identifier(table_name)
    conn.execute(
        f"""
        CREATE TABLE IF NOT EXISTS {table} (
            date TEXT,
            feature_date TEXT,
            model_id TEXT,
            split_type TEXT,
            actual REAL,
            predicted REAL,
            created_at TEXT,
            PRIMARY KEY (date, model_id, split_type)
        )
        """
    )
    conn.commit()


def insert_rows(
    conn: Connection,
    table_name: str,
    columns: Sequence[str],
    rows: Iterable[Sequence]
) -> None:
    if not rows:
        return
    table = quote_identifier(table_name)
    cols = ", ".join(quote_identifier(col) for col in columns)
    placeholders = ", ".join(["?"] * len(columns))
    conn.executemany(
        f"INSERT OR REPLACE INTO {table} ({cols}) VALUES ({placeholders})",
        list(rows),
    )
    conn.commit()
