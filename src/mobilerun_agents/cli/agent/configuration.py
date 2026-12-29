"""Shared presentation and persistence for agent configuration commands."""

from collections.abc import Callable

import click
from mobilerun.cli.base import prompts
from mobilerun.cli.base.prompts import SelectChoice
from pydantic import ValidationError

from mobilerun_agents.config.loader import ConfigLoader
from mobilerun_agents.config.user_config import PROVIDER_KINDS, MobileConfig
from mobilerun_agents.config.utils.validation.profile import profile_validation_message

from .setup_usage_error import SetupUsageError

PROVIDERS = sorted(PROVIDER_KINDS)
VISION_MODES = ["off", "on", "only"]


def validation_error(
    error: ValidationError, *, from_file: bool = False, usage: bool = True
) -> click.ClickException:
    if message := profile_validation_message(error):
        return click.ClickException(message)

    items = error.errors(include_input=False, include_url=False)
    wrong_branches = {
        item["loc"][:3]
        for item in items
        if item["type"] == "profile_kind" and item["loc"][:1] == ("profiles",)
    }
    item = next((item for item in items if item["loc"][:3] not in wrong_branches), items[0])
    kind = item["type"]
    location = list(item["loc"])
    filename = " in agents.yaml" if from_file else ""
    profiles_hint = "see `mobilerun agent profiles list`."

    if kind == "setup_profile_reference":
        if from_file:
            role = item["ctx"]["role"]
            message = f"Set setups.*.{role} in agents.yaml to a saved profile; {profiles_hint}"
        else:
            message = f"{item['msg']}; {profiles_hint}"
    elif kind == "default_setup_reference" and from_file:
        message = "Set default_setup in agents.yaml to a saved setup."
    elif kind == "setup_profile_kind" and from_file:
        role = item["ctx"]["role"]
        message = f"Set setups.*.{role} in agents.yaml to an LLM profile."
    elif kind == "setup_delegate_kind" and from_file:
        message = "Use setups.*.delegate in agents.yaml only with a decision model profile."
    elif kind == "setup_roles" and from_file:
        message = "Set either selector or both planner and executor for each setup in agents.yaml."
    elif kind in {
        "default_setup_reference",
        "setup_profile_kind",
        "setup_delegate_kind",
        "setup_roles",
    }:
        message = f"{item['msg']}."
    elif not from_file and kind.startswith("url_"):
        message = "Set --base-url to a valid HTTP(S) endpoint."
    else:
        if kind == "extra_forbidden":
            location.pop()  # An unknown key can contain sensitive text.
        if len(location) > 1 and location[0] in {"profiles", "setups"}:
            location[1] = "*"
            if location[0] == "profiles" and len(location) > 2:
                del location[2]  # Pydantic's union branch label.
        for field in ("options", "option_ranks", "swipe_paths"):
            if field in location:
                del location[location.index(field) + 1 :]
        field_path = ".".join(map(str, location))
        if kind == "model_type" and not field_path and from_file:
            message = "Use a mapping at the top level of agents.yaml."
        elif kind == "extra_forbidden":
            section = f" under {field_path}" if field_path else ""
            message = f"Remove the unknown field{section}{filename}."
        else:
            field = f" for {field_path}" if field_path else ""
            message = f"Invalid value{field}{filename}."
    return SetupUsageError(message) if usage else click.ClickException(message)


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
        raise validation_error(exc, from_file=True, usage=False) from None
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from None


def update_config(edit: Callable[[MobileConfig], None]) -> None:
    editing = False

    def apply_edit(config: MobileConfig) -> None:
        nonlocal editing
        editing = True
        edit(config)

    try:
        ConfigLoader.update(apply_edit)
    except ValidationError as exc:
        raise validation_error(exc, from_file=not editing) from None
    except (OSError, ValueError) as exc:
        raise click.ClickException(str(exc)) from None
