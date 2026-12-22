"""Execute a local agent on a connected device."""

from typing import TextIO

import click
from mobilerun.cli.devices.base.device import device_command
from mobilerun.errors import PluginAPIVersionError
from mobilerun_core import AsyncDevice, Operator
from mobilerun_core.models.results import ExecutionResult
from pydantic import BaseModel

from mobilerun_agents.agent.action_selector.loader import build_setup
from mobilerun_agents.agent.logs import configure_cli_logging
from mobilerun_agents.agent.operators.external import ExternalOperator
from mobilerun_agents.agent.operators.local_agent import LocalAgentOperator
from mobilerun_agents.agent.operators.planning import PlanningOperator
from mobilerun_agents.config.settings import VISION_MODES
from mobilerun_agents.errors import OperatorPluginError, UnknownModel
from mobilerun_agents.errors.credential_missing import CredentialMissing
from mobilerun_agents.models.config import Vision
from mobilerun_agents.storage.config_file import ConfigLoader

from .configuration import load_config


@click.command()
@click.argument("goal", required=False)
@click.option("--agent-config", type=click.Path(), help="Local agent settings file.")
@click.option("--setup", help="Local setup name.")
@click.option("--operator", "operator_name", help="Local operator plugin name.")
@click.option("--steps", type=click.IntRange(min=1), help="Maximum execution steps.")
@click.option(
    "--mask",
    is_flag=True,
    help="Local: mask password fields and vault values in UI text and screenshots. "
    "Otherwise secrets may be sent to the LLM.",
)
@click.option(
    "--vision",
    type=click.Choice(VISION_MODES),
    help="Override vision. Cloud treats 'only' as 'on'.",
)
@device_command
async def local_run(
    goal: str,
    agent_config: str | None,
    setup: str | None,
    operator_name: str | None,
    steps: int | None,
    mask: bool,
    vision: Vision | None,
    device: AsyncDevice,
    output: TextIO | None,
) -> None:
    """Run GOAL on a mobile device."""
    configure_cli_logging(debug=bool(click.get_current_context().find_root().params.get("debug")))
    try:
        config = load_config(agent_config)
        if operator_name and config.agent.mask_screens:
            raise click.UsageError(
                "--operator cannot be combined with --mask (including configured masking)."
            )
        with ConfigLoader.override(config):
            try:
                if operator_name:
                    operator: Operator = ExternalOperator(operator_name)
                else:
                    spec = await build_setup(setup, vision)
                    mask_screens = mask or config.agent.mask_screens
                    operator = (
                        PlanningOperator(
                            planner=spec.planner,
                            executor=spec.executor,
                            mask_screens=mask_screens,
                        )
                        if spec.planner is not None
                        else LocalAgentOperator(
                            selector=spec.selector,
                            mask_screens=mask_screens,
                        )
                    )
            except (
                CredentialMissing,
                UnknownModel,
                ValueError,
            ) as exc:
                raise click.ClickException(str(exc)) from None
            result: ExecutionResult[BaseModel] = await operator.do(device, goal, max_steps=steps)
    except (OperatorPluginError, PluginAPIVersionError) as exc:
        raise click.ClickException(str(exc)) from None
    except KeyboardInterrupt:
        raise click.exceptions.Exit(130) from None
    if output is not None:
        click.echo(result.model_dump_json(exclude_none=True), file=output)
    if not result.success:
        raise click.exceptions.Exit(1)
