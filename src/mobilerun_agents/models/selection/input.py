"""Decision model input and choice descriptions."""

from collections import Counter
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Any

from mobilerun.models.screen import ScreenView
from mobilerun_core import Action


@dataclass
class ActionCandidate:
    action: Action
    description: str
    point_space: tuple[float, float] | None = None
    context: str = ""


@dataclass
class DecisionInput:
    goal: str
    state: ScreenView | None = None
    memory: str = ""
    screenshot: bytes | None = None
    registry: Mapping[str, dict[str, Any]] = field(default_factory=dict)
    options: tuple[ActionCandidate, ...] = ()
    instructions: str = ""
    intent: str = field(default="", repr=False)
    detail: Callable[[str, str], None] | None = field(default=None, repr=False)
    previous_action: str | None = None

    def describe_choices(self) -> str:
        groups = Counter(option.action.name for option in self.options)
        grouped = ", ".join(f"{name} {count}" for name, count in groups.most_common())
        return f"{len(self.options)} · {grouped} · +abstain"

    def get_decision_prompt_variables(self) -> dict[str, Any]:
        available = {o.action.name for o in self.options}
        return {
            "goal": self.goal,
            "available_tools": available,
            "registered_tools": set(self.registry),
            "can_type": "type" in available,
            "can_scroll": "swipe" in available,
            "can_locate": any(o.point_space for o in self.options),
            "can_complete": "complete" in available,
            "vision": self.screenshot is not None,
        }
