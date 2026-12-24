from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import Any, get_origin, get_type_hints

from mobilerun.core.operator.bindings import Device, requires_device
from pydantic import BaseModel
from workflows import Context

from mobilerun_agents.agent.workflows.core.state import AgentState, PlanningState

from ..utils.schema.arguments import argument_model

RunContext = Context[AgentState] | Context[PlanningState]


@dataclass(frozen=True)
class Tool:
    function: Callable[..., Awaitable[Any]]
    arguments: type[BaseModel]
    injected: dict[str, str]
    internal: bool = False
    alone: bool = False

    async def invoke(self, ctx: RunContext, device: Device | None, arguments: BaseModel) -> object:
        if device is None and "device" in self.injected.values():
            raise TypeError("This tool requires a device")
        resources = {"context": ctx, "device": device}
        return await self.function(
            **dict(arguments), **{name: resources[kind] for name, kind in self.injected.items()}
        )

    @classmethod
    def from_callable(cls, function: object) -> Tool:
        if not inspect.iscoroutinefunction(function) or not inspect.getdoc(function):
            raise TypeError(
                "tools= takes async functions with a docstring, devices, "
                "mailboxes and other domain objects, or their methods."
            )
        hints = get_type_hints(function, include_extras=True)
        injected: dict[str, str] = {}
        fields: dict[str, Any] = {}
        for p in inspect.signature(function).parameters.values():
            if p.kind not in (p.POSITIONAL_OR_KEYWORD, p.KEYWORD_ONLY):
                raise TypeError("Tool parameters must accept named arguments")
            if p.name not in hints:
                raise TypeError(f"Tool parameter {p.name!r} needs a type hint")
            annotation = hints[p.name]
            if annotation is Context or get_origin(annotation) is Context:
                injected[p.name] = "context"
            elif requires_device(annotation):
                injected[p.name] = "device"
            else:
                fields[p.name] = (annotation, ... if p.default is p.empty else p.default)
        return cls(function, argument_model(function.__name__, fields), injected)
