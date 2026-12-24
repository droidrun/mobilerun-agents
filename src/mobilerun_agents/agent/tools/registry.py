"""Project and dispatch an explicit run-local tool set from supplied callables."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any

from llama_index.core.tools import BaseTool
from mobilerun.core.extensions import Tool as FrameworkTool
from mobilerun.core.extensions import (
    ToolArgumentsError,
    ToolCall,
    ToolCallInfo,
    ToolEvent,
    run_tool,
    tool_dispatch_guard,
    tool_hooks,
)
from mobilerun.core.operator.bindings import (
    BoundAction,
    InvalidOperation,
    RunFacts,
)
from mobilerun.models.context import JSONValue
from pydantic import BaseModel, ValidationError

from mobilerun_agents.agent.models.selection import SelectedCall
from mobilerun_agents.agent.workflows.core.snapshot import StepScreen, StepSnapshot
from mobilerun_agents.agent.workflows.core.utils.targets.action import ActionTarget
from mobilerun_agents.config.user_config import DecisionConfig, ToolsConfig
from mobilerun_agents.errors import StopRun

from .atomic import AtomicTool, expand_atomic_tools
from .atomic.exceptions import _AtomicInput
from .declarations.tool import RunContext, Tool
from .helpers.coordinates import CoordinateError, check_point, coordinate_pairs
from .helpers.elements import tap_eligible
from .helpers.errors import tool_error_summary
from .models.results import ActionResult
from .projections.entry import ToolEntry
from .utils.naming.alias import model_name


@dataclass(frozen=True)
class ToolRegistry:
    """Model projections and dispatch for one run."""

    facts: RunFacts
    config: ToolsConfig
    decision_config: DecisionConfig
    screen: StepScreen | None = field(repr=False, compare=False)
    _members: tuple[ToolEntry, ...] = field(repr=False)
    _blocked_sends: frozenset[str] = field(repr=False)
    by_name: Mapping[str, BaseTool] = field(init=False, repr=False)
    _entries: Mapping[str, ToolEntry] = field(init=False, repr=False)

    @classmethod
    def from_tools(
        cls,
        tools: Sequence[Tool],
        tool_config: ToolsConfig,
        output_model: type[BaseModel] | None = None,
        decision_config: DecisionConfig | None = None,
        *,
        facts: RunFacts,
        actions: Collection[BoundAction] = (),
        compiled: Sequence[FrameworkTool] = (),
        blocked_sends: frozenset[str] = frozenset(),
        screen: StepScreen | None = None,
    ) -> ToolRegistry:
        """Expose only the supplied tools. No discovery, defaults or device binding."""
        entries = list(ToolEntry.native(actions, screen))
        for member in compiled:
            canonical = member.canonical_name
            if canonical in blocked_sends:
                continue
            entries.append(ToolEntry.from_extension(member))
        entries.extend(ToolEntry.from_local(member, output_model) for member in tools)
        return cls(
            facts,
            tool_config,
            decision_config or DecisionConfig(),
            screen,
            tuple(entries),
            blocked_sends,
        )

    def __post_init__(self) -> None:
        names: dict[str, ToolEntry] = {}
        parents: dict[str, str] = {}
        disabled = frozenset(self.config.exclude or ())
        for entry in self._members:
            metadata = entry.tool.metadata
            name, canonical = metadata.get_name(), metadata.canonical_name
            for alias in (name, model_name(canonical)):
                if alias in parents and parents[alias] != canonical:
                    raise ValueError(f"Duplicate tool name: {alias}")
                parents[alias] = canonical
            if name in names:
                raise ValueError(f"Duplicate tool name: {name}")
            names[name] = entry
        offered = {
            name: entry
            for name, entry in names.items()
            if name in {"complete", "wait"} or not (disabled & entry.excluded_names)
        }
        object.__setattr__(self, "_entries", MappingProxyType(offered))
        object.__setattr__(
            self, "by_name", MappingProxyType({name: entry.tool for name, entry in offered.items()})
        )

    def with_tools(self, tools: Sequence[Tool]) -> ToolRegistry:
        """Expose additional tools on this run."""
        return (
            replace(self, _members=(*self._members, *map(ToolEntry.from_local, tools)))
            if tools
            else self
        )

    @property
    def requires_typed_completion(self) -> bool:
        complete = self.by_name.get("complete")
        return complete is not None and "output" in complete.metadata.get_parameters_dict().get(
            "properties", {}
        )

    def tools(
        self, exclude: Collection[str] = (), include: Sequence[BaseTool] = ()
    ) -> tuple[BaseTool, ...]:
        disabled = frozenset(exclude)
        for member in include:
            if member.metadata.get_name() in self.by_name:
                raise ValueError(f"Duplicate tool name: {member.metadata.get_name()}")
        return tuple(
            entry.tool for entry in self._entries.values() if not (entry.excluded_names & disabled)
        ) + tuple(member for member in include if member.metadata.get_name() not in disabled)

    async def atomic_tools(
        self,
        exclude: Collection[str] = (),
        snapshot: StepSnapshot | None = None,
        goal: str = "",
        include: Sequence[BaseTool] = (),
    ) -> tuple[AtomicTool, ...]:
        return await expand_atomic_tools(
            self.tools(exclude, include),
            _AtomicInput(
                self.facts.buttons,
                (
                    self._entries["list_apps"].action
                    if "list_apps" in self._entries and "list_apps" not in exclude
                    else None
                ),
                snapshot.ui if snapshot is not None else None,
                goal,
                self.config,
                self.decision_config,
            ),
            self._accepts_atomic_arguments,
        )

    def _accepts_atomic_arguments(self, name: str, arguments: dict[str, JSONValue]) -> bool:
        entry = self._entries.get(name)
        match entry:
            case ToolEntry(extension=FrameworkTool()) | ToolEntry(local=Tool(internal=False)):
                try:
                    entry.validate(arguments)
                except (ToolArgumentsError, ValidationError):
                    return False
        return True

    def requires_alone(self, name: str) -> bool:
        entry = self._entries.get(name)
        return entry is not None and entry.local is not None and entry.local.alone

    def validate(self, call: SelectedCall) -> str | None:
        """Check arguments without dispatching a tool or writing evidence."""
        name = call.tool_name
        entry = self._entries.get(name)
        if entry is None:
            return "Unavailable tool"
        if (
            call.tool_kwargs.keys()
            - entry.tool.metadata.get_parameters_dict().get("properties", {}).keys()
            and name != "complete"
        ):
            return f"Unexpected arguments for {name}."
        try:
            entry.validate(call.tool_kwargs)
        except (ValidationError, ValueError, TypeError, ToolArgumentsError) as error:
            detail = tool_error_summary(error, entry.arguments)
            return f"Invalid arguments for {name}: {detail}"
        return None

    def resolve(self, call: SelectedCall) -> SelectedCall:
        """Keep the call ID and resolve its model-facing alias for the action trace."""
        entry = self._entries.get(call.tool_name)
        if entry is None:
            return call
        name = entry.tool.metadata.canonical_name
        change: dict[str, Any] = {"tool_name": name}
        if name == "wait":
            change["tool_kwargs"] = {"seconds": self.config.wait_duration}
        return call.model_copy(update=change)

    async def execute(self, call: SelectedCall, ctx: RunContext) -> object:
        entry = self._entries.get(call.tool_name)
        if entry is None:
            raise ValueError("Unavailable tool")

        def guard(info: ToolCallInfo) -> None:
            if info.canonical_name in self._blocked_sends:
                raise ValueError("Sending messages requires host authorization")

        with tool_dispatch_guard(guard):
            if entry.extension is not None:
                return await self._invoke_extension(entry, call)
            parsed = entry.validate(call.tool_kwargs)
            local = entry.local
            if local is not None:
                if local.internal:
                    return await local.invoke(ctx, device=None, arguments=parsed)
                return await run_tool(
                    lambda: ToolCall(
                        call.tool_name, entry.tool.metadata.canonical_name, dict(parsed), "local"
                    ),
                    lambda: local.invoke(ctx, device=None, arguments=parsed),
                )
            assert entry.action is not None
            return await self._invoke_native(entry.action, ctx, dict(parsed))

    async def _invoke_extension(self, entry: ToolEntry, call: SelectedCall) -> ActionResult:
        member = entry.extension
        assert member is not None

        # The framework sanitizes tool exceptions after notifying hooks.
        stopped: StopRun | None = None

        async def observe(event: ToolEvent) -> None:
            nonlocal stopped
            if isinstance(event.exception, StopRun):
                stopped = event.exception

        try:
            async with tool_hooks(after=observe):
                result = await member.invoke(call.tool_kwargs)
            return self._summary(call.tool_name, result)
        except Exception as error:
            if stopped is not None:
                raise stopped from None
            return ActionResult(False, tool_error_summary(error))

    def _summary(self, title: str, result: object) -> ActionResult:
        suffix = "" if result is None or result is True else f" → {result!r}"
        return ActionResult(result is not False, title + suffix)

    async def _invoke_native(
        self, action: BoundAction, ctx: RunContext, args: dict[str, Any]
    ) -> ActionResult:
        try:
            name = action.name
            live = None
            title = name
            coordinates = coordinate_pairs(args)
            if coordinates or name == "tap_element":
                snapshot = (await ctx.store.get_state()).current
                if snapshot is None:
                    return ActionResult(False, "Current screen unavailable")
                for x, y in coordinates:
                    check_point(args[x], args[y], snapshot.ui.geometry)
                if target := ActionTarget.resolve(name, args, snapshot.ui):
                    label = target.label()
                    title = (
                        f"tapped [{target.index}] {label}"
                        if target.index is not None
                        else f"{name} {label}"
                    )
                if name == "tap_element":
                    assert self.screen is not None
                    live = self.screen.current(snapshot)
                    row = snapshot.ui.element(args["index"])
                    if live is None or row is None:
                        raise InvalidOperation("StaleElement: observe the screen and select again")
                    if not tap_eligible(row, snapshot.ui.geometry.input_size):
                        return ActionResult(False, "The displayed element is not a tap target")
            result = await action.invoke(args, live)
            return self._summary(title, result)
        except (InvalidOperation, CoordinateError) as error:
            return ActionResult(False, str(error))
        except Exception as error:
            return ActionResult(False, tool_error_summary(error))
