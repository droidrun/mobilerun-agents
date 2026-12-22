"""Resolved agent setup and model roles."""

from dataclasses import dataclass
from typing import Literal

from mobilerun_agents.agent.action_selector.base import ActionSelector
from mobilerun_agents.agent.planner.base import Planner

Role = Literal["agent", "executor"]


LLMRole = Literal["agent", "planner", "executor"]


@dataclass(frozen=True)
class SetupSpec:
    selector: ActionSelector | None = None
    planner: Planner | None = None
    executor: ActionSelector | None = None
