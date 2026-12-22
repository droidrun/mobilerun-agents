"""List and validate installed operator plugins."""

import click
from mobilerun.addons.plugins import discover
from mobilerun.cli.base import render
from mobilerun.errors import PluginAPIVersionError

from mobilerun_agents.config import OPERATOR_ENTRY_POINT_GROUP
from mobilerun_agents.errors import OperatorPluginError
from mobilerun_agents.utils.operators.plugins import load_operator_entry


@click.command()
@click.option("--check", is_flag=True, help="Validate installed operator entry points.")
def plugins(check: bool) -> None:
    """List installed operator plugins."""
    failed = False
    entries = discover(OPERATOR_ENTRY_POINT_GROUP)
    if not entries:
        render.empty("operator plugins")
    for name, entry in sorted(entries.items()):
        if not check:
            click.echo(name)
            continue
        try:
            load_operator_entry(entry)
        except (OperatorPluginError, PluginAPIVersionError) as error:
            click.echo(str(error), err=True)
            failed = True
        else:
            click.echo(f"{name}: OK")
    if failed:
        raise click.exceptions.Exit(1)
