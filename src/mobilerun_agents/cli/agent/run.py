"""Run an agent locally or submit a hosted task."""

import asyncio
import json
import sys
from contextlib import nullcontext, redirect_stdout
from typing import Any

import click
from mobilerun.cli.base.billing import paid
from mobilerun.cli.base.run import coro
from mobilerun.cli.devices.base.selection import open_client
from mobilerun.cli.utils.connection.device import pick_device
from mobilerun.models.billing import Billing

from mobilerun_agents.agent.operators.cloud import CloudAgentOperator
from mobilerun_agents.models.cloud.tasks import OperatorTaskOptions
from mobilerun_agents.models.config import Vision

from .helpers.local_run import local_run
from .helpers.run_command import RunCommand


@paid(Billing("cloud runs: cloud task credits"), when=lambda ctx: not ctx.params["local"])
@click.command(cls=RunCommand, params=local_run.params.copy())
@click.option("--local", is_flag=True, help="Run on this machine with your model key.")
@click.option("--model", help="Cloud model. Defaults to the API's choice.")
@click.option("--reasoning/--no-reasoning", default=None, help="Override cloud reasoning.")
@click.option("--timeout", type=int, help="Cloud execution timeout in seconds.")
def run(
    local: bool,
    as_json: bool,
    goal: str | None,
    device_arg: str | None,
    device_option: str | None,
    base_url: str | None,
    steps: int | None,
    vision: Vision | None,
    model: str | None,
    reasoning: bool | None,
    timeout: int | None,
    **local_options: Any,
) -> None:
    """Run GOAL in the cloud by default, or use --local.

    In a terminal, pick a backend unless a flag selects it.
    Cloud runs return a task ID. Follow it with `mobilerun agent status TASK_ID`.
    """
    if local:
        ctx = click.get_current_context()
        output = sys.stdout if as_json else None
        with redirect_stdout(sys.stderr) if as_json else nullcontext():
            ctx.invoke(
                local_run,
                goal=goal,
                device_arg=device_arg,
                device_option=device_option,
                steps=steps,
                vision=vision,
                output=output,
                yes=ctx.params["yes"],
                **local_options,
            )
        return

    assert goal is not None  # RunCommand resolves missing cloud goals before billing.
    options: OperatorTaskOptions = {}
    if model is not None:
        options["llm_model"] = model
    if vision is not None:
        options["vision"] = vision != "off"
    if reasoning is not None:
        options["reasoning"] = reasoning
    if timeout is not None:
        options["execution_timeout"] = timeout
    if steps is not None:
        options["max_steps"] = steps
    task_id = _submit(goal, device_arg or device_option, base_url, as_json, options)
    if as_json:
        click.echo(json.dumps({"task_id": task_id}))
    else:
        click.echo(f"Task ID: {task_id}\nFollow it: mobilerun agent status {task_id}")


@coro
async def _submit(
    goal: str,
    device_id: str | None,
    base_url: str | None,
    as_json: bool,
    options: OperatorTaskOptions,
) -> str:
    async with open_client(base_url=base_url, cloud=True) as session:
        if device_id is None:
            with redirect_stdout(sys.stderr) if as_json else nullcontext():
                device_id = (await pick_device(session, "cloud")).id
        try:
            return await CloudAgentOperator(session).submit(device_id, goal, **options)
        except asyncio.CancelledError:
            raise click.Abort() from None
