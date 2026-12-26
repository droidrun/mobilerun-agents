"""Configure the agent handoff for Framework macro replay."""

from collections.abc import Sequence
from typing import Unpack

import click
from mobilerun.macro.cli.replay import ReplayOptions, run_replay

from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import LLMProfile

from .operator import MacroAgentOperator

# Mobilerun's loader checks this plugin API version.
PLUGIN_API_VERSION = 1


def replay_handoff(
    provider: str | None,
    model: str | None,
    *,
    extensions: Sequence[object] | None = None,
    mask: bool = False,
    mask_recording: bool = False,
    **options: Unpack[ReplayOptions],
) -> None:
    """Replay with repair; forward explicit SMS consent (`yes`) to base replay."""
    if bool(provider) != bool(model):
        raise click.UsageError("Provide both --provider and --model, or neither")
    if options["dry_run"]:
        run_replay(MacroAgentOperator, extensions=extensions, **options)
        return
    try:
        config = ConfigLoader.load()
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from None
    if provider and model:
        config = config.model_copy(deep=True)
        config.default_setup = None
        config.setups = {}
        config.profiles = {"recovery": LLMProfile(provider=provider, model=model)}
    run_replay(
        MacroAgentOperator,
        config=config,
        extensions=extensions,
        mask_screens=mask or config.agent.mask_screens,
        mask_recordings=mask_recording or config.recording.mask_recordings,
        **options,
    )
