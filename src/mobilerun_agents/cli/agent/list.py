"""List hosted agent tasks."""

import json

import click
from mobilerun.cli.base import render
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.base.selection import open_client

from mobilerun_agents.agent.operators import CloudTasks


@click.command()
@click.option("--status", help="Filter by status.")
@click.option("--limit", type=click.IntRange(min=1), default=50, show_default=True)
@click.option("--json", "as_json", is_flag=True, help="Output JSON.")
@coro
async def list(status: str | None, limit: int, as_json: bool) -> None:
    """List cloud tasks. Local runs have no task history."""
    async with open_client(cloud=True) as session:
        items = [item async for item in CloudTasks(session).list(status=status, limit=limit)]
    if as_json:
        entries = [
            {
                **item.model_dump(
                    mode="json",
                    include={"id", "device_id", "created_at"},
                ),
                "state": item.status,
                "instruction": item.task,
                "source": "cloud",
            }
            for item in items
        ]
        click.echo(json.dumps(entries, ensure_ascii=False))
    elif not items:
        render.empty("tasks")
    else:
        render.heading(len(items), "task")
        rows = []
        for item in items:
            goal = item.task or ""
            rows.append(
                [
                    item.id,
                    render.status(item.status),
                    item.device_id,
                    goal[:60] + ("…" if len(goal) > 60 else ""),
                    render.relative_time(item.created_at),
                    render.secondary("cloud"),
                ]
            )
        render.table(rows)
