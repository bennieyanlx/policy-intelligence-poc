"""Configuration loader — thin wrappers over io.load_yaml."""

from __future__ import annotations

from typing import Any

from policy_poc.io import load_yaml


def load_settings(path: str = "configs/settings.yaml") -> dict[str, Any]:
    """Load project settings from a YAML file."""
    return load_yaml(path)


def load_rules(path: str = "configs/rules.yaml") -> dict[str, Any]:
    """Load business rules from a YAML file."""
    return load_yaml(path)
