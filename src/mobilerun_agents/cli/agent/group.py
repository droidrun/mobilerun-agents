"""Agent commands."""

import click
from mobilerun.cli.base.menu import MenuGroup

# Mobilerun's loader checks this plugin API version.
PLUGIN_API_VERSION = 1


class AgentGroup(MenuGroup):
    def list_commands(self, ctx: click.Context) -> list[str]:
        return ["configure", "profiles", "providers"]

    def get_command(self, ctx: click.Context, cmd_name: str) -> click.Command | None:
        if cmd_name == "configure":
            from .configure import configure

            return configure
        if cmd_name == "profiles":
            from .profiles import profiles

            return profiles
        if cmd_name == "providers":
            from .providers import providers

            return providers
        return None


@click.group(cls=AgentGroup)
def agent() -> None:
    """Configure models and setups for the agent."""
