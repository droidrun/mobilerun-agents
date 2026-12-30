"""Configure agent operators for the Framework CLI."""

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager

import click
from mobilerun.cli.base import menu, prompts

from mobilerun_agents.agent.action_selector.loader import build_setup
from mobilerun_agents.agent.analytics.consumer import RunAnalytics
from mobilerun_agents.agent.auth import CredentialMissing
from mobilerun_agents.agent.logs import configure_cli_logging
from mobilerun_agents.agent.operators.agent import MobilerunAgent
from mobilerun_agents.agent.operators.planning import PlanningOperator
from mobilerun_agents.agent.tools.declarations.user_action import request_user_action
from mobilerun_agents.agent.tools.models.user_action import UserActionRequest
from mobilerun_agents.cli.agent.configuration import VISION_MODES, load_config
from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import Vision
from mobilerun_agents.errors import StopRun, UnknownModel

PLUGIN_API_VERSION = 1


class _ConfiguredCLI:
    options: tuple[click.Option, ...] = (
        click.Option(
            ["--agent-config"],
            type=click.Path(exists=True, dir_okay=False),
            help="Agent settings file.",
        ),
    )

    @staticmethod
    @contextmanager
    def _configured(agent_config: str | None) -> Iterator[None]:
        configure_cli_logging(
            debug=bool(click.get_current_context().find_root().params.get("debug"))
        )
        with ConfigLoader.override(load_config(agent_config)):
            yield


class PlanningCLI(_ConfiguredCLI):
    @asynccontextmanager
    async def open(self, *, agent_config: str | None) -> AsyncIterator[PlanningOperator]:
        with self._configured(agent_config):
            yield PlanningOperator()


class AgentCLI(_ConfiguredCLI):
    options = (
        *_ConfiguredCLI.options,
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

    @staticmethod
    async def _ask(_request: UserActionRequest) -> None:
        if not await prompts.confirm_prompt_async(
            "Solve the CAPTCHA on the phone. Continue?", default=True
        ):
            raise StopRun("Run stopped at the CAPTCHA.")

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
        with self._configured(agent_config):
            try:
                async with RunAnalytics.report_setup_failure():
                    spec = await build_setup(setup, vision)
            except (CredentialMissing, UnknownModel) as exc:
                # Show the error before exiting to avoid a traceback under --debug.
                click.ClickException(" ".join(str(exc).split())).show()
                raise click.exceptions.Exit(1) from None

            tools = [request_user_action(self._ask)] if menu.is_interactive() else None
            try:
                if spec.planner is not None:
                    yield PlanningOperator(
                        planner=spec.planner,
                        executor=spec.executor,
                        tools=tools,
                        full_evidence=full_evidence,
                        mask_screens=mask,
                        mask_recordings=mask_recording,
                    )
                else:
                    yield MobilerunAgent(
                        selector=spec.selector,
                        tools=tools,
                        full_evidence=full_evidence,
                        mask_screens=mask,
                        mask_recordings=mask_recording,
                    )
            except StopRun:
                raise click.exceptions.Exit(1) from None


adapter = AgentCLI()
planning_adapter = PlanningCLI()
