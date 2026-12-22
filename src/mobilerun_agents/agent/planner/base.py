"""Planner contract and decisions applied by the planning workflow."""

from abc import ABC, abstractmethod
from collections.abc import Collection

from mobilerun.core.screen import ScreenSnapshot
from pydantic import JsonValue

from mobilerun_agents.agent.tools.dispatcher import RunToolDispatcher
from mobilerun_agents.models.agent.plan import Finish, Plan
from mobilerun_agents.models.agent.selection import SelectedCall
from mobilerun_agents.models.agent.turn import PromptMemory, TurnContext
from mobilerun_agents.models.workflows.state import PlanningState


def remaining_steps(state: PlanningState) -> int:
    return state.max_steps - state.planner_turns - state.executor_steps


def remaining_child_steps(state: PlanningState) -> int:
    return remaining_steps(state) - 1


class Planner(ABC):
    @property
    def wants_screenshot(self) -> bool:
        """Whether planning observations should request pixels; default to the usual capture."""
        return True

    def with_screen(self, screen: ScreenSnapshot | None) -> "Planner":
        """Bind optional live screen evidence for one turn, outside the context store."""
        return self

    def with_tools(
        self, registry: RunToolDispatcher, *, exclude: Collection[str], feedback: str | None
    ) -> "Planner":
        """Bind optional memory tools and the previous tool result for one turn."""
        return self

    def bind(
        self,
        output_schema: dict[str, JsonValue] | None,
        repair: str | None,
    ) -> "Planner":
        """Bind optional prompt inputs for a turn; custom planners can just read the context."""
        return self

    @abstractmethod
    async def plan(
        self, ctx: TurnContext[PlanningState], memory: PromptMemory[PlanningState]
    ) -> Plan | Finish | SelectedCall:
        """Return a plan, finish, or memory tool call without modifying state."""
