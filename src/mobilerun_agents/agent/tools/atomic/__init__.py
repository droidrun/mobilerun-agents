"""Expand the registry into fixed options for decision models."""

from collections.abc import Callable, Sequence
from functools import partial

from llama_index.core.tools import BaseTool
from mobilerun.models.context import JSONValue

from ..models.metadata import ActionMetadata, Source
from .exceptions import ATOMIC_EXCEPTIONS, _AtomicInput
from .schema import AtomicTool, from_schema

__all__ = ["expand_atomic_tools", "AtomicTool"]


def has_device_atomic_exception(member: BaseTool) -> bool:
    return is_native_tool(member) and member.metadata.get_name() in ATOMIC_EXCEPTIONS


def is_native_tool(member: BaseTool) -> bool:
    match member.metadata:
        case ActionMetadata(source=Source.DEVICE):
            return True
        case _:
            return False


async def expand_atomic_tools(
    members: Sequence[BaseTool],
    inputs: _AtomicInput,
    accepts: Callable[[str, dict[str, JSONValue]], bool],
) -> tuple[AtomicTool, ...]:
    options: list[AtomicTool] = []
    for member in sorted(
        members,
        key=lambda member: (member.metadata.get_name() == "complete", member.metadata.get_name()),
    ):
        name = member.metadata.get_name()
        if name == "complete" or has_device_atomic_exception(member):
            options.extend(await ATOMIC_EXCEPTIONS[name](inputs))
            continue
        match member.metadata:
            case ActionMetadata(source=source, is_domain_tool=False) if source not in {
                Source.AGENT,
                Source.DEVICE,
            }:
                # Classic extensions offer only parameterless methods and atomic aliases.
                zero_args_only = True
            case _:
                zero_args_only = False
        options.extend(
            from_schema(
                member,
                inputs.tools,
                inputs.decision,
                partial(accepts, name),
                zero_args_only=zero_args_only,
            )
        )
    return tuple(options)
