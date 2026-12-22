"""Exercise the framework's actual lazy loader with source-tree entry point metadata."""

import tomllib
from importlib import metadata
from pathlib import Path

import pytest


@pytest.fixture(autouse=True)
def declare_agent_cli(monkeypatch):
    root = Path(__file__).resolve().parents[4]
    groups = tomllib.loads((root / "pyproject.toml").read_text())["project"]["entry-points"]
    group = "mobilerun.cli"
    entry = metadata.EntryPoint("agent", groups[group]["agent"], group)
    original = metadata.entry_points

    def entries(**kwargs):
        if kwargs.get("group") == group:
            return [
                item for item in original(**kwargs) if item.name not in {"agent", "operator"}
            ] + [entry]
        return original(**kwargs)

    monkeypatch.setattr(metadata, "entry_points", entries)
