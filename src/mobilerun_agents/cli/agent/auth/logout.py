"""Remove a local model provider key."""

import click

from mobilerun_agents.agent.auth import store


@click.command()
@click.argument("provider")
def logout(provider: str) -> None:
    """Remove a saved local key without changing the environment."""
    try:
        provider = store.provider_name(provider)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="provider") from None
    store.delete(provider)
    click.echo(f"No saved credential for {provider}.")
