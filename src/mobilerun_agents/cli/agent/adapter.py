"""Configure the default operator for the Framework CLI."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import click

from mobilerun_agents.agent.action_selector.loader import build_setup
from mobilerun_agents.agent.auth import CredentialMissing
from mobilerun_agents.agent.logs import configure_cli_logging
from mobilerun_agents.agent.operators.agent import MobilerunAgent
from mobilerun_agents.agent.operators.planning import PlanningOperator
from mobilerun_agents.cli.agent.configuration import VISION_MODES, load_config
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import Vision
from mobilerun_agents.errors import UnknownModel

PLUGIN_API_VERSION = 1


class AgentCLI:
    options = (
        click.Option(
            ["--agent-config"],
            type=click.Path(exists=True, dir_okay=False),
            help="Agent settings file.",
        ),
        click.Option(["--setup"], help="Use this named setup instead of the default."),
        click.Option(
            ["--full-evidence"],
            is_flag=True,
            help="Also record before/after UI trees and screenshots.",
        ),
        click.Option(
            ["--mask"],
            is_flag=True,
            help="Replace password fields and vault values in agent UI tree text, descriptions and hints "
            'with "***" '
            "and black out their screenshot areas. Otherwise secrets may be sent to the LLM.",
        ),
        click.Option(
            ["--mask-recording"],
            is_flag=True,
            help="With --full-evidence, replace password fields and vault values in recorded UI tree text, descriptions and hints "
            'with "***" and black out their screenshot areas. Otherwise secrets may be stored.',
        ),
        click.Option(
            ["--vision"],
            type=click.Choice(VISION_MODES),
            help="Override selector vision for this run.",
        ),
    )

    @asynccontextmanager
    async def open(
        self,
        *,
        agent_config: str | None,
        setup: str | None,
        vision: Vision | None,
        mask: bool,
        mask_recording: bool,
        full_evidence: bool,
    ) -> AsyncIterator[MobilerunAgent | PlanningOperator]:
        configure_cli_logging(
            debug=bool(click.get_current_context().find_root().params.get("debug"))
        )
        config = load_config(agent_config)
        with ConfigLoader.override(config):
            try:
                spec = await build_setup(setup, vision)
            except (CredentialMissing, UnknownModel) as exc:
                click.ClickException(" ".join(str(exc).split())).show()
                raise click.exceptions.Exit(1) from None

            mask_screens = mask or config.agent.mask_screens
            mask_recordings = mask_recording or config.recording.mask_recordings
            if spec.planner is not None:
                yield PlanningOperator(
                    planner=spec.planner,
                    executor=spec.executor,
                    full_evidence=full_evidence,
                    mask_screens=mask_screens,
                    mask_recordings=mask_recordings,
                )
            else:
                yield MobilerunAgent(
                    selector=spec.selector,
                    full_evidence=full_evidence,
                    mask_screens=mask_screens,
                    mask_recordings=mask_recordings,
                )


adapter = AgentCLI()
