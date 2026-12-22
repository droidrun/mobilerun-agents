"""Inspect a hosted agent task's trajectory."""

import json
from pathlib import Path

import click
from mobilerun.cli.base.menu import PromptingArgument
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.base.selection import open_client
from mobilerun_sdk.types.task_get_trajectory_response import TrajectoryTrajectoryScreenshotEvent

from mobilerun_agents.agent.operators import CloudTasks
from mobilerun_agents.clients.cloud.presigned_transfer import SignedHTTP


@click.command()
@click.argument("task_id", cls=PromptingArgument)
@click.option(
    "--out", type=click.Path(path_type=Path, file_okay=False), help="Save screenshots to DIR."
)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def trajectory(task_id: str, out: Path | None, as_json: bool) -> None:
    """Show a cloud task's trajectory and optionally download screenshots."""
    async with open_client(cloud=True) as session:
        result = await CloudTasks(session).trajectory(task_id)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        for event in result.trajectory:
            if isinstance(event, TrajectoryTrajectoryScreenshotEvent):
                content = await SignedHTTP.download(event.data.url)
                with (out / f"screenshot-{event.data.index}.png").open("xb") as file:
                    file.write(content)
    data = result.model_dump(mode="json", exclude_none=True)
    click.echo(json.dumps(data, indent=None if as_json else 2))
