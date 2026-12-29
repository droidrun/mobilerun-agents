"""Shared presentation and persistence for agent configuration commands."""

from collections.abc import Callable
from typing import Never

import click
from mobilerun.cli.base import prompts
from mobilerun.cli.base.prompts import SelectChoice
from pydantic import ValidationError

from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import PROVIDER_KINDS, MobileConfig

PROVIDERS = sorted(PROVIDER_KINDS)
VISION_MODES = ["off", "on", "only"]


def validation_error(error: ValidationError, *, usage: bool = True, editing: bool = False) -> Never:
    item = error.errors(include_input=False, include_context=False, include_url=False)[0]
    message = item["msg"].removeprefix("Value error, ")
    location = item["loc"]
    if location[:1] == ("profiles",) and len(location) > 2:
        location = (*location[:2], *location[3:])
    if location:
        message = f"{'.'.join(map(str, location))}: {message}"
    elif message.startswith("Unknown profile "):
        message = message if editing else "Unknown profile in agents.yaml"
        message += "; see `mobilerun agent profiles list`"
    elif not editing and message.startswith(("Unknown setup ", "Setup ")):
        message = "Invalid setup reference in agents.yaml"
    failure = click.ClickException(message.rstrip(".") + ".")
    if usage and item["type"] != "profile_credentials":
        failure.show()
        raise click.exceptions.Exit(2) from None
    raise failure from None


def pick(title: str, labels: list[str], details: dict[str, str] | None = None) -> str:
    choices = [SelectChoice(label, label, (details or {}).get(label)) for label in labels]
    return pick_choice(title, choices)


def pick_choice(title: str, choices: list[SelectChoice]) -> str:
    selected = prompts.select_prompt(title, choices)
    if selected is None:
        raise click.Abort()
    return selected


def load_config(path: str | None = None) -> MobileConfig:
    try:
        return ConfigLoader.load(path)
    except ValidationError as exc:
        validation_error(exc, usage=False)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from None


def update_config(edit: Callable[[MobileConfig], None], *, setup: bool = False) -> None:
    try:
        ConfigLoader.update(edit)
    except ValidationError as exc:
        validation_error(exc, editing=setup)
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from None
