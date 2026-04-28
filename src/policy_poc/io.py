"""I/O utilities (stub).

Read/write helpers for policy text, structured data, and reports.
"""

from pathlib import Path


def read_text(path: Path) -> str:
    """Read a text file (e.g., raw policy document)."""
    # TODO: encoding detection, error handling
    return path.read_text(encoding="utf-8")


def write_json(data: dict, path: Path) -> None:
    """Write a dict as JSON to the given path."""
    # TODO: implement
    raise NotImplementedError


def write_report(content: str, path: Path) -> None:
    """Write a textual report to the given path."""
    # TODO: implement
    raise NotImplementedError
