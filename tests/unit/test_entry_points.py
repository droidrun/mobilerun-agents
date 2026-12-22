"""The add-on advertises importable plugins for the base package."""

import tomllib
from importlib.metadata import EntryPoint
from pathlib import Path

import click

from mobilerun_agents.config import OPERATOR_ENTRY_POINT_GROUP
from mobilerun_agents.utils.operators.plugins import load_operator_entry


def test_declared_entry_points_are_importable():
    config = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    groups = config["project"]["entry-points"]
    assert set(groups["mobilerun.cli"]) == {"agent"}
    assert "mobilerun.agents" not in groups
    for group, entries in groups.items():
        for name, target in entries.items():
            entry = EntryPoint(name=name, value=target, group=group)
            if group == OPERATOR_ENTRY_POINT_GROUP:
                load_operator_entry(entry)
                continue
            plugin = entry.load()
            assert (
                isinstance(plugin, click.Command) if group == "mobilerun.cli" else callable(plugin)
            )


def test_agent_group_commands():
    from mobilerun_agents.cli.agent.group import agent

    with click.Context(agent) as ctx:
        assert agent.list_commands(ctx) == [
            "auth",
            "configure",
            "list",
            "plugins",
            "profiles",
            "providers",
            "run",
            "status",
            "stop",
            "trajectory",
        ]
        assert agent.get_command(ctx, "task") is None
        assert agent.get_command(ctx, "replay") is None
