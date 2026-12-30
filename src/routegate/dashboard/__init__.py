"""Static HTML dashboard loader for RouteGate."""

from pathlib import Path

_INDEX_PATH = Path(__file__).with_name("index.html")


def load_dashboard_html() -> str:
    """Read and return the self-contained dashboard HTML."""
    return _INDEX_PATH.read_text(encoding="utf-8")
