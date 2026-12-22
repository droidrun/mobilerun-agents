"""Stop a hosted agent task."""

import json

import click
from mobilerun.cli.base import render
from mobilerun.cli.base.menu import PromptingArgument
from mobilerun.cli.base.run import coro
from mobilerun.cli.base.safety import confirm_action_async
from mobilerun.cli.devices.base.selection import open_client

from mobilerun_agents.agent.operators import CloudTasks


@click.command()
@click.argument("task_id", cls=PromptingArgument)
@click.option("--yes", "-y", is_flag=True, help="Stop without prompting.")
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def stop(task_id: str, yes: bool, as_json: bool) -> None:
    """Stop a cloud task if it is still running."""
    await confirm_action_async("stop the task", "This stops the task.", yes=yes, err=as_json)
    async with open_client(cloud=True) as session:
        tasks = CloudTasks(session)
        state = await tasks.get(task_id)
        if state.terminal:
            if as_json:
                click.echo(json.dumps({"task_id": task_id, "state": state.status}))
            else:
                click.echo(f"Task {task_id} is already finished ({state.status}).")
            return
        result = await tasks.stop(task_id)
    if not result.cancelled:
        raise click.ClickException(f"Task {task_id} was not stopped; check its status.")
    if as_json:
        click.echo(json.dumps({"task_id": task_id, "cancelled": True}))
    else:
        render.success(f"Stop requested for task {task_id}")
