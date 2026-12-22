"""Hosted task options and vault references."""

from collections.abc import Sequence
from typing import Annotated, NotRequired

from pydantic import ConfigDict, StringConstraints, with_config
from typing_extensions import TypedDict


@with_config(ConfigDict(extra="forbid"))
class VaultReference(TypedDict):
    """Reference names in a cloud vault, never credential values."""

    package_name: Annotated[str, StringConstraints(pattern=r"\S")]
    credential_names: Sequence[Annotated[str, StringConstraints(pattern=r"\S")]]


@with_config(ConfigDict(extra="forbid"))
class OperatorTaskOptions(TypedDict):
    """Optional settings for starting a cloud operator task."""

    accessibility: NotRequired[bool]
    apps: NotRequired[Sequence[str]]
    continue_on_failure: NotRequired[bool]
    credentials: NotRequired[Sequence[VaultReference]]
    display_id: NotRequired[int]
    execution_timeout: NotRequired[int]
    files: NotRequired[Sequence[str]]
    humanize: NotRequired[bool]
    llm_model: NotRequired[str]
    max_steps: NotRequired[int]
    output_schema: NotRequired[dict[str, object] | None]
    reasoning: NotRequired[bool]
    recording_enabled: NotRequired[bool]
    subagent_model: NotRequired[str]
    system_prompt: NotRequired[str | None]
    temperature: NotRequired[float]
    vision: NotRequired[bool]
    vpn_country: NotRequired[str | None]
