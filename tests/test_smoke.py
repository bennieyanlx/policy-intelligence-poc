"""Minimal smoke test — verifies the package can be imported."""


def test_package_imports():
    """Ensure all core modules can be imported without errors."""
    from policy_poc import __version__

    assert __version__ == "0.1.0"


def test_cli_app_exists():
    """Ensure the Typer CLI app is defined."""
    from policy_poc.cli import app

    assert app is not None
