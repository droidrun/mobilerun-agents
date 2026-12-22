"""Compose resource tools and enforce the dispatch boundary."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
from functools import partial

from mobilerun_core import AsyncDevice
from mobilerun_core.resources import Resource

from mobilerun_agents.agent.tools.resources import (
    CredentialTools,
    MailboxTools,
    PhoneNumberTools,
    ProxyTools,
)
from mobilerun_agents.agent.tools.resources.base import ResourceTools
from mobilerun_agents.agent.tools.resources.tool import Tool
from mobilerun_agents.errors import ToolCompilationError
from mobilerun_agents.models.agent.context import ContextItem
from mobilerun_agents.models.tools.tool_call import ToolCallInfo
from mobilerun_agents.utils.tools.dispatch import authorize_tool


class Toolset:
    """An ordered collection of named adapters for borrowed resources."""

    def __init__(self, bindings: Iterable[ResourceTools[Resource]]) -> None:
        self._bindings = tuple(bindings)
        seen: set[str] = set()
        for binding in self._bindings:
            if binding.name in seen:
                raise ToolCompilationError(f"Duplicate resource tool binding '{binding.name}'")
            seen.add(binding.name)

    @property
    def bindings(self) -> tuple[ResourceTools[Resource], ...]:
        return self._bindings

    @property
    def resources(self) -> tuple[Resource, ...]:
        return tuple(binding.resource for binding in self._bindings)

    def tools(self, device: AsyncDevice | None) -> list[Tool]:
        """Build guarded tools for this device."""
        tools: dict[str, Tool] = {}
        for binding in self._bindings:
            for tool in binding.tools(device):
                if tool.name in tools:
                    raise ToolCompilationError(f"Duplicate tool '{tool.name}'")
                tools[tool.name] = replace(
                    tool,
                    _before_invoke=partial(authorize_tool, ToolCallInfo(tool.name)),
                )
        return list(tools.values())

    async def context(self) -> list[ContextItem]:
        """Collect value-free context in the supplied adapter order."""
        items: list[ContextItem] = []
        for binding in self._bindings:
            if type(binding) in (CredentialTools, MailboxTools, PhoneNumberTools, ProxyTools):
                items.extend(await binding.context())
                continue
            try:
                context = await binding.context()
            except Exception:
                pass
            else:
                if isinstance(context, list) and all(
                    isinstance(item, ContextItem) for item in context
                ):
                    items.extend(context)
                    continue
            raise ToolCompilationError(
                f"Resource toolset '{binding.name}' context() failed or returned invalid context"
            )
        return items
