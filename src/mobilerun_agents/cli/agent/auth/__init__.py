"""Local agent authentication commands."""

import click
from mobilerun.cli.base.menu import MenuGroup

from .logout import logout
from .set_key import set_key
from .status import status


@click.group(cls=MenuGroup)
def auth() -> None:
    """Manage API keys for the local agent."""


auth.add_command(set_key)
auth.add_command(status)
auth.add_command(logout)
