"""配置加载模块 — 对 io.load_yaml 的薄封装。

settings.yaml: 项目路径、运行参数、日志配置
rules.yaml: 业务规则（评分权重、分层阈值、策略参数）
"""

from __future__ import annotations

from typing import Any

from policy_poc.io import load_yaml


def load_settings(path: str = "configs/settings.yaml") -> dict[str, Any]:
    """Load project settings from a YAML file."""
    return load_yaml(path)


def load_rules(path: str = "configs/rules.yaml") -> dict[str, Any]:
    """Load business rules from a YAML file."""
    return load_yaml(path)
