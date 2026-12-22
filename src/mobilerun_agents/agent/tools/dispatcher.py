"""Project and dispatch an explicit run-local tool set on one core handle."""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import asdict, dataclass, field, replace
from types import MappingProxyType
from typing import Any
from urllib.parse import urlsplit

from llama_index.core.tools import BaseTool
from mobilerun_core import AsyncDevice, StaleElement
from pydantic import BaseModel, ValidationError

from mobilerun_agents.agent.tools.atomic import expand_atomic_tools
from mobilerun_agents.agent.tools.declarations.tool import Tool
from mobilerun_agents.agent.tools.resources import Toolset
from mobilerun_agents.agent.workflows.core.snapshot.screen import StepScreen
from mobilerun_agents.errors import ToolArgumentsError
from mobilerun_agents.errors.coordinate import CoordinateError
from mobilerun_agents.models.agent.selection import SelectedCall
from mobilerun_agents.models.config import DecisionConfig, ToolsConfig
from mobilerun_agents.models.tools.atomic_input import _AtomicInput
from mobilerun_agents.models.tools.atomic_tool import AtomicTool
from mobilerun_agents.models.tools.entry import ToolEntry
from mobilerun_agents.models.tools.results import ActionResult
from mobilerun_agents.models.tools.run_context import RunContext
from mobilerun_agents.models.workflows.action_target import ActionTarget
from mobilerun_agents.models.workflows.step import StepSnapshot
from mobilerun_agents.utils.tools.alias import model_name

from .declarations.completion import complete
from .helpers.coordinates import check_point, coordinate_pairs
from .helpers.elements import tap_eligible
from .helpers.errors import tool_error_summary


@dataclass(frozen=True)
class RunToolDispatcher:
    """Model projections and dispatch on the current run's device and screen."""

    device: AsyncDevice = field(repr=False, compare=False)
    config: ToolsConfig
    decision_config: DecisionConfig
    screen: StepScreen | None = field(repr=False, compare=False)
    resource_tools: Toolset = field(repr=False)
    _members: tuple[ToolEntry, ...] = field(repr=False)
    by_name: Mapping[str, BaseTool] = field(init=False, repr=False)
    _entries: Mapping[str, ToolEntry] = field(init=False, repr=False)

    @classmethod
    def from_tools(
        cls,
        device: AsyncDevice,
        tools: Sequence[Tool],
        tool_config: ToolsConfig,
        output_model: type[BaseModel] | None = None,
        decision_config: DecisionConfig | None = None,
        *,
        resource_tools: Toolset | None = None,
        screen: StepScreen | None = None,
        native_names: Collection[str] | None = None,
    ) -> RunToolDispatcher:
        """Build the run's model-facing tool catalog."""
        if resource_tools is None:
            resource_tools = Toolset(())
        entries = list(ToolEntry.native(device, screen, native_names))
        entries.extend(ToolEntry.from_resource(member) for member in resource_tools.tools(device))
        entries.extend(ToolEntry.from_local(member, output_model) for member in tools)
        if not any(member.function.__name__ == "complete" for member in tools):
            entries.append(ToolEntry.from_local(complete, output_model))
        return cls(
            device,
            tool_config,
            decision_config or DecisionConfig(),
            screen,
            resource_tools,
            tuple(entries),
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

    def with_local_tools(self, tools: Sequence[Tool]) -> RunToolDispatcher:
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
                self.device,
                snapshot.ui if snapshot is not None else None,
                goal,
                self.config,
                self.decision_config,
            ),
        )

    def validate(self, call: SelectedCall) -> str | None:
        """Check arguments without dispatching a tool."""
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

        if entry.resource_tool is not None:
            try:
                result = await entry.resource_tool.invoke(call.tool_kwargs)
                return self._summary(call.tool_name, result)
            except Exception as error:
                return ActionResult(False, tool_error_summary(error))
        parsed = entry.validate(call.tool_kwargs)
        if entry.local is not None:
            return await entry.local.invoke(ctx, self.device, parsed)
        return await self._invoke_native(entry.tool.metadata.canonical_name, ctx, dict(parsed))

    def _summary(self, title: str, result: object) -> ActionResult:
        suffix = "" if result is None or result is True else f" → {result!r}"
        return ActionResult(result is not False, title + suffix)

    async def _invoke_native(
        self, name: str, ctx: RunContext, args: dict[str, Any]
    ) -> ActionResult:
        try:
            if not self.device.supports(name):
                return ActionResult(False, "Operation unavailable on the current device")
            if name == "wait":
                await self.device.wait(self.config.wait_duration)
                return ActionResult(True, name)
            if name == "list_apps":
                apps = await self.device.list_apps(include_system_apps=args["include_system"])
                return self._summary(name, [asdict(app) for app in apps])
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
                        raise StaleElement("The displayed element is no longer available")
                    if not tap_eligible(row, snapshot.ui.geometry.input_size):
                        return ActionResult(False, "The displayed element is not a tap target")
                    await self.device.tap_element(live.element(args["index"]))
                    return self._summary(title, None)
            if name == "open_deep_link":
                url = urlsplit(args["deep_link"])
                if (
                    url.scheme not in {"http", "https"}
                    or not url.hostname
                    or url.username is not None
                    or url.password is not None
                ):
                    return ActionResult(
                        False, "Expected an HTTP(S) URL without embedded credentials"
                    )
            if name == "swipe" and args["ms"] is not None and self.device.info().backend == "cloud":
                duration = args["ms"]
                if not duration.is_integer() or duration < 10:
                    return ActionResult(
                        False,
                        "Cloud swipe duration must be a whole number of milliseconds (minimum 10)",
                    )
                args["ms"] = int(duration)
            # Only the fixed allow-list can reach this branch.
            result = await getattr(self.device, name)(**args)
            return self._summary(title, result)
        except CoordinateError as error:
            return ActionResult(False, str(error))
        except Exception as error:
            return ActionResult(False, tool_error_summary(error))
