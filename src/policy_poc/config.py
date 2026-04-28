"""Configuration loader (YAML-based placeholder)."""

from pathlib import Path
from typing import Any, Dict

import yaml


def load_yaml(path: Path) -> Dict[str, Any]:
    """Load a YAML file and return its contents as a dict."""
    # TODO: add validation
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_settings(config_dir: str = "configs") -> Dict[str, Any]:
    """Load project settings from configs/settings.yaml."""
    # TODO: merge with .env overrides
    settings_path = Path(config_dir) / "settings.yaml"
    return load_yaml(settings_path)


def load_rules(config_dir: str = "configs") -> Dict[str, Any]:
    """Load business rules from configs/rules.yaml."""
    rules_path = Path(config_dir) / "rules.yaml"
    return load_yaml(rules_path)
