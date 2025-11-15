from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict

import yaml


@dataclass(slots=True)
class AppConfig:
    """Structured access to project configuration."""

    raw: Dict[str, Any]

    def __getattr__(self, item: str) -> Any:  # pragma: no cover - convenience method
        try:
            return self.raw[item]
        except KeyError as exc:  # noqa: B904
            raise AttributeError(item) from exc


def load_config(config_path: str | Path = "config/config.yaml") -> AppConfig:
    path = Path(config_path)
    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open("r", encoding="utf-8") as handle:
        raw_cfg = yaml.safe_load(handle) or {}

    return AppConfig(raw=raw_cfg)


def get_path(path_str: str | Path) -> Path:
    path = Path(path_str)
    if not path.is_absolute():
        path = Path.cwd() / path
    return path
