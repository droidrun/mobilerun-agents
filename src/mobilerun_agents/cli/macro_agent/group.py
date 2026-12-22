import click
from mobilerun.cli.base import menu

from .replay import replay

# Mobilerun's loader checks this plugin API version.
PLUGIN_API_VERSION = 1


@click.group(name="macro-agent", cls=menu.MenuGroup, commands={"replay": replay})
def macro_agent() -> None:
    """Replay a macro with agent recovery."""
