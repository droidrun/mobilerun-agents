"""Inspect a hosted agent task."""

import json

import click
from mobilerun.cli.base import render
from mobilerun.cli.base.menu import PromptingArgument
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.base.selection import open_client

from mobilerun_agents.agent.operators import CloudTasks


@click.command()
@click.argument("task_id", cls=PromptingArgument)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def status(task_id: str, as_json: bool) -> None:
    """Show a cloud task's state and available results."""
    async with open_client(cloud=True) as session:
        result = await CloudTasks(session).get(task_id)
    data = result.model_dump(mode="json", exclude_none=True)
    if as_json:
        data["state"] = data.pop("status")
        if "task" in data:
            data["instruction"] = data.pop("task")
        click.echo(json.dumps(data))
    else:
        render.kv(
            (
                key.replace("_", " ").capitalize(),
                (
                    render.status(value)
                    if key == "status"
                    else render.relative_time(value) if key.endswith("_at") else value
                ),
            )
            for key, value in data.items()
        )
