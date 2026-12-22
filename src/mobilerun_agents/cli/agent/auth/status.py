"""Inspect local model provider authentication."""

import click
from mobilerun.errors import CredentialFormatError

from mobilerun_agents.agent.auth import environment_key_variable, store
from mobilerun_agents.config.settings import PROVIDER_KINDS


@click.command()
def status() -> None:
    """List configured local providers without showing or testing keys."""
    rows = []
    for provider in sorted(set(PROVIDER_KINDS).union(store.list_providers())):
        if env := environment_key_variable(provider):
            rows.append(f"{provider}\t{env} set")
            continue
        try:
            if store.load(provider) is not None:
                rows.append(f"{provider}\tsaved API key")
        except CredentialFormatError:
            rows.append(f"{provider}\tinvalid saved credential")
    click.echo("\n".join(rows) if rows else "No agent credentials configured.")
