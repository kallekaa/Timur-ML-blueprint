from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.graph_objects as go
from dash import Dash, dcc, html

from src.config_loader import load_config
from src.utils.db import (
    ensure_features_table,
    ensure_model_performance_table,
    ensure_predictions_table,
    ensure_raw_table,
    get_connection,
    quote_identifier,
)


logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")

PAGE_STYLE = {
    "fontFamily": "Segoe UI, sans-serif",
    "padding": "32px",
    "backgroundColor": "#0f172a",
    "color": "#f8fafc",
    "minHeight": "100vh",
}

SECTION_STYLE = {"marginTop": "24px"}
CARD_STYLE = {
    "padding": "16px",
    "borderRadius": "10px",
    "backgroundColor": "#1e293b",
    "boxShadow": "0 6px 25px rgba(0,0,0,0.25)",
    "flex": "1",
    "minWidth": "200px",
}
CHART_CARD_STYLE = {
    **CARD_STYLE,
    "padding": "8px 16px 16px 16px",
}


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


def _format_currency(value: float | None) -> str:
    if value is None or pd.isna(value):
        return "n/a"
    return f"${value:,.2f}"


def _build_price_figure(raw_df: pd.DataFrame, features_df: pd.DataFrame, ma_windows: List[int]) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=raw_df["date"],
            y=raw_df["close"],
            mode="lines",
            name="Close",
            line=dict(color="#38bdf8", width=2),
        )
    )
    for window in ma_windows:
        col = f"ma_{window}"
        if col in features_df.columns:
            fig.add_trace(
                go.Scatter(
                    x=features_df["date"],
                    y=features_df[col],
                    mode="lines",
                    name=f"MA {window}",
                    line=dict(width=1.5),
                )
            )
    fig.update_layout(
        title="TSLA Close Price & Moving Averages",
        xaxis_title="Date",
        yaxis_title="Price",
        template="plotly_dark",
        legend=dict(orientation="h", y=-0.2),
        margin=dict(l=40, r=20, t=60, b=40),
    )
    return fig


def _build_predictions_figure(predictions_df: pd.DataFrame) -> Optional[go.Figure]:
    if predictions_df.empty:
        return None

    fig = go.Figure()
    for split, colors in {
        "train": {"actual": "#10b981", "predicted": "#fbbf24"},
        "test": {"actual": "#f97316", "predicted": "#c084fc"},
        "inference": {"actual": "#475569", "predicted": "#6366f1"},
    }.items():
        subset = predictions_df[predictions_df["split_type"] == split]
        if subset.empty:
            continue
        fig.add_trace(
            go.Scatter(
                x=subset["date"],
                y=subset["actual"],
                mode="lines",
                name=f"{split.title()} Actual",
                line=dict(color=colors["actual"], width=2, dash="solid"),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=subset["date"],
                y=subset["predicted"],
                mode="lines",
                name=f"{split.title()} Predicted",
                line=dict(color=colors["predicted"], width=2, dash="dot"),
            )
        )

    fig.update_layout(
        title="Model Performance: Actual vs Predicted",
        xaxis_title="Target Date",
        yaxis_title="Price",
        template="plotly_dark",
        legend=dict(orientation="h", y=-0.25),
        margin=dict(l=40, r=20, t=60, b=60),
    )
    return fig


def _build_summary_cards(raw_df: pd.DataFrame, metadata: Optional[Dict[str, Any]]) -> html.Div:
    ordered = raw_df.sort_values("date")
    latest = ordered.iloc[-1]
    previous = ordered.iloc[-2] if len(ordered) > 1 else None
    change = latest["close"] - previous["close"] if previous is not None else None
    pct_change = (change / previous["close"] * 100) if previous is not None and previous["close"] else None

    cards = [
        html.Div(
            [
                html.Div("Latest Close", style={"opacity": 0.7, "fontSize": "14px"}),
                html.Div(_format_currency(latest["close"]), style={"fontSize": "32px", "fontWeight": "600"}),
                html.Div(
                    latest["date"].strftime("%Y-%m-%d"),
                    style={"opacity": 0.6, "marginTop": "4px"},
                ),
            ],
            style=CARD_STYLE,
        )
    ]

    if change is not None:
        change_symbol = "▲" if change >= 0 else "▼"
        cards.append(
            html.Div(
                [
                    html.Div("Daily Change", style={"opacity": 0.7, "fontSize": "14px"}),
                    html.Div(
                        f"{change_symbol} {_format_currency(abs(change))}",
                        style={
                            "fontSize": "32px",
                            "fontWeight": "600",
                            "color": "#10b981" if change >= 0 else "#f43f5e",
                        },
                    ),
                    html.Div(
                        f"{pct_change:+.2f}%" if pct_change is not None else "",
                        style={"opacity": 0.6, "marginTop": "4px"},
                    ),
                ],
                style=CARD_STYLE,
            )
        )

    if metadata:
        model_name = metadata.get("model_type", "n/a")
        cards.append(
            html.Div(
                [
                    html.Div("Best Model", style={"opacity": 0.7, "fontSize": "14px"}),
                    html.Div(model_name.title(), style={"fontSize": "26px", "fontWeight": "600"}),
                    html.Div(
                        f"Model ID: {metadata.get('model_id', 'n/a')}",
                        style={"opacity": 0.6, "marginTop": "4px"},
                    ),
                ],
                style=CARD_STYLE,
            )
        )

    return html.Div(cards, style={"display": "flex", "gap": "16px", "flexWrap": "wrap"})


def _build_metrics_table(metadata: Optional[Dict[str, Any]]) -> html.Div:
    if not metadata:
        return html.Div("No trained models available yet.", style={"opacity": 0.7})

    def _metric_row(label: str, value: float | None) -> html.Tr:
        display = "n/a" if value is None or pd.isna(value) else f"{value:.4f}"
        return html.Tr([html.Td(label), html.Td(display, style={"textAlign": "right"})])

    train = metadata.get("train_metrics", {})
    test = metadata.get("test_metrics", {})
    body = [
        html.Tr([html.Th("Metric"), html.Th("Value", style={"textAlign": "right"})]),
        _metric_row("Train RMSE", train.get("rmse")),
        _metric_row("Train MAPE", train.get("mape")),
        _metric_row("Train R2", train.get("r2")),
        html.Tr([html.Th(colSpan=2, children="")]),
        _metric_row("Test RMSE", test.get("rmse")),
        _metric_row("Test MAPE", test.get("mape")),
        _metric_row("Test R2", test.get("r2")),
    ]

    return html.Table(body, style={"width": "100%", "borderSpacing": "0 6px"})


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

    price_fig = _build_price_figure(raw_df, features_df, ma_windows)
    predictions_fig = _build_predictions_figure(predictions_df)

    app = Dash(__name__)
    app.title = "Tesla ML Forecast Dashboard"
    latest_refresh = raw_df["date"].max().strftime("%Y-%m-%d")

    app.layout = html.Div(
        [
            html.H1("Tesla ML Blueprint Dashboard", style={"margin": "0 0 8px 0"}),
            html.Div(f"Last data refresh: {latest_refresh}", style={"opacity": 0.7}),
            html.Div(style={"height": "1px", "backgroundColor": "#1e293b", "marginTop": "16px"}),
            _build_summary_cards(raw_df, metadata),
            html.Div(
                [
                    html.Div(
                        [
                            html.H2("Price Action", style={"marginBottom": "8px"}),
                            dcc.Graph(figure=price_fig, config={"displaylogo": False}),
                        ],
                        style=CHART_CARD_STYLE,
                    )
                ],
                style={**SECTION_STYLE},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.H2("Model Predictions", style={"marginBottom": "8px"}),
                            dcc.Graph(
                                figure=predictions_fig,
                                config={"displaylogo": False},
                            )
                            if predictions_fig
                            else html.Div(
                                "Model predictions will show up here once training + inference have been run.",
                                style={"opacity": 0.7, "padding": "32px"},
                            ),
                        ],
                        style=CHART_CARD_STYLE,
                    )
                ],
                style={**SECTION_STYLE},
            ),
            html.Div(
                [
                    html.Div(
                        [
                            html.H2("Best Model Metrics", style={"marginBottom": "8px"}),
                            _build_metrics_table(metadata),
                        ],
                        style=CARD_STYLE,
                    )
                ],
                style={**SECTION_STYLE},
            ),
        ],
        style=PAGE_STYLE,
    )

    logging.info("Starting Dash server at http://127.0.0.1:8050")
    app.run(debug=True)


if __name__ == "__main__":
    render()
