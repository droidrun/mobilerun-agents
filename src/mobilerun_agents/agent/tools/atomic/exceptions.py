"""Expand atomic choices for indexed taps, swipes and app launches."""

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from mobilerun.core.operator.bindings import BoundAction, InvalidOperation
from mobilerun.models.screen import ScreenView

from mobilerun_agents.agent.workflows.core.state import Action
from mobilerun_agents.config.prompts import render_prompt
from mobilerun_agents.config.user_config import DecisionConfig, ToolsConfig

from ..helpers import element_targets
from .schema import AtomicTool


@dataclass(frozen=True, repr=False)
class _AtomicInput:
    buttons: tuple[str, ...]
    list_apps: BoundAction | None
    ui: ScreenView | None
    goal: str
    tools: ToolsConfig
    decision: DecisionConfig


async def _elements(inputs: _AtomicInput) -> list[AtomicTool]:
    if inputs.ui is None:
        return []
    return [
        AtomicTool(Action("tap_element", {"index": index}, "device"), label)
        for index, label in element_targets(inputs.ui, inputs.decision)
    ]


async def _apps(inputs: _AtomicInput) -> list[AtomicTool]:
    goal = inputs.goal.casefold()
    if inputs.list_apps is None:
        return []
    try:
        records = await inputs.list_apps.invoke({"include_system": True}, None)
        assert isinstance(records, list)
    except InvalidOperation:
        return []
    apps: dict[str, str] = {}
    for record in records:
        if identifier := record["identity"]["app_id"]:
            apps.setdefault(identifier, record["name"] or identifier)
    return [
        AtomicTool(
            Action("start_app", {"app_id": identifier}, "device"),
            render_prompt(
                inputs.decision.candidate_prompt,
                kind="app",
                label=label,
                identifier=identifier,
            ),
        )
        for identifier, label in sorted(
            apps.items(),
            key=lambda app: not (len(app[1]) > 1 and app[1].casefold() in goal),
        )
    ]


async def _scrolls(inputs: _AtomicInput) -> list[AtomicTool]:
    if inputs.ui is None or (space := inputs.ui.geometry.input_size) is None or min(space) < 4:
        return []
    width, height = space
    return [
        AtomicTool(
            Action(
                "swipe",
                {
                    "x1": round((width - 1) * start[0]),
                    "y1": round((height - 1) * start[1]),
                    "x2": round((width - 1) * end[0]),
                    "y2": round((height - 1) * end[1]),
                    "ms": round(inputs.tools.swipe_duration * 1000),
                },
                "device",
            ),
            render_prompt(inputs.decision.candidate_prompt, kind="scroll", direction=direction),
        )
        for direction, (start, end) in inputs.tools.swipe_paths.items()
    ]


async def _completion(inputs: _AtomicInput) -> list[AtomicTool]:
    return [
        AtomicTool(
            Action("complete", {"success": success}, "tool"),
            render_prompt(inputs.decision.criteria_prompt, kind=kind),
        )
        for success, kind in ((True, "complete_success"), (False, "complete_failure"))
    ]


async def _keys(inputs: _AtomicInput) -> list[AtomicTool]:
    return [
        AtomicTool(
            Action("key", {"name_or_code": name}, "device"),
            render_prompt(
                inputs.decision.candidate_prompt, kind="schema", name="key", arguments=[name]
            ),
        )
        for name in inputs.buttons
    ]


ATOMIC_EXCEPTIONS: dict[str, Callable[[_AtomicInput], Awaitable[list[AtomicTool]]]] = {
    "complete": _completion,
    "tap_element": _elements,
    "start_app": _apps,
    "swipe": _scrolls,
    "key": _keys,
}
