"""Smoke tests — verify imports and basic config loading."""


def test_package_imports():
    """Ensure all core modules import without errors."""
    from policy_poc import __version__

    assert __version__ == "0.1.0"


def test_cli_app_exists():
    """Ensure the Typer CLI app is defined."""
    from policy_poc.cli import app

    assert app is not None


def test_config_loading():
    """Ensure settings and rules YAML files load correctly."""
    from policy_poc.config import load_rules, load_settings

    settings = load_settings("configs/settings.yaml")
    assert settings["project"]["name"] == "policy-intelligence-poc"
    assert "random_seed" in settings["runtime"]

    rules = load_rules("configs/rules.yaml")
    assert "policy_scoring" in rules
    assert "macro_prediction" in rules
    assert "customer_segmentation" in rules
    assert "strategy_generation" in rules
