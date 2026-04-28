"""I/O utilities — 文件读写和目录工具。

- YAML 用于配置加载
- JSON 用于结构化输出（ensure_ascii=False 保证中文可读）
- CSV 使用 utf-8-sig 编码，方便 Excel 打开中文
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import yaml


def load_yaml(path: str | Path) -> dict[str, Any]:
    """Load a YAML file and return its contents as a dict."""
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def save_json(data: Any, path: str | Path) -> None:
    """Write a Python object as JSON (indented, UTF-8, ensure_ascii=False for Chinese)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False, default=str)


def read_dataframe(path: str | Path) -> pd.DataFrame:
    """Read a CSV into a pandas DataFrame."""
    return pd.read_csv(path, encoding="utf-8-sig")


def save_dataframe(df: pd.DataFrame, path: str | Path) -> None:
    """Save a DataFrame as CSV (UTF-8 BOM for Excel compatibility)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, encoding="utf-8-sig")


def ensure_dir(path: str | Path) -> Path:
    """Create directory (and parents) if it does not exist."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def read_text(path: str | Path) -> str:
    """Read a text file (e.g., raw policy document)."""
    return Path(path).read_text(encoding="utf-8")
