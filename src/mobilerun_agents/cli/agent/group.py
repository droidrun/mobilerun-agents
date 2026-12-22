"""Agent commands."""

from importlib import import_module

import click
from mobilerun.cli.base.menu import MenuGroup
from mobilerun.cli.base.prompts import SelectChoice

from mobilerun_agents.config.settings import AGENT_COMMANDS

# The plugin loader requires this name on the module named by the entry point.
from mobilerun_agents.config.settings import PLUGIN_API_VERSION as PLUGIN_API_VERSION


class AgentGroup(MenuGroup):
    def list_commands(self, ctx: click.Context) -> list[str]:
        return sorted(AGENT_COMMANDS)

    def format_commands(self, ctx: click.Context, formatter: click.HelpFormatter) -> None:
        with formatter.section("Commands"):
            formatter.write_dl(list(AGENT_COMMANDS.items()))

    def menu_choices(self, ctx: click.Context) -> list[SelectChoice]:
        return [SelectChoice(name, name, hint) for name, hint in AGENT_COMMANDS.items()]

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name not in AGENT_COMMANDS:
            return None
        command: click.Command = getattr(import_module(f".{cmd_name}", __package__), cmd_name)
        return command


@click.group(cls=AgentGroup)
def agent() -> None:
    """Run agents in the cloud or locally. Inspect hosted tasks."""
