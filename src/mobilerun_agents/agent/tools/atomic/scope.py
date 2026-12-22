"""Translate exposed tool metadata into a core action scope."""

from typing import Literal

from llama_index.core.tools import BaseTool

from mobilerun_agents.models.tools.metadata import ActionMetadata, Source


def action_scope(member: BaseTool | None) -> Literal["device", "tool"]:
    """Distinguish native device verbs from model tools."""
    if member is not None and isinstance(member.metadata, ActionMetadata):
        if member.metadata.source is Source.DEVICE:
            return "device"
    return "tool"
