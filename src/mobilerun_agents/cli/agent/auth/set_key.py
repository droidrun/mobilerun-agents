"""Save a local model provider key."""

import click

from mobilerun_agents.agent.auth import store


@click.command()
@click.argument("provider")
def set_key(provider: str) -> None:
    """Save a local API key for PROVIDER without echoing it."""
    try:
        provider = store.provider_name(provider)
    except ValueError as exc:
        raise click.BadParameter(str(exc), param_hint="provider") from None
    key = click.prompt("API key", hide_input=True).strip()
    if not key:
        raise click.UsageError("API key cannot be blank.")
    store.save_key(provider, key)
    click.echo(f"Saved API key for {provider}.")
